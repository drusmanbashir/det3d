import json
import math
import os
import shutil
import subprocess
from collections import Counter
from functools import cached_property, partial
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
from det3d.geometry.nndet_boxes import from_nndet, offset_nndet_xyxyzz_boxes, to_nndet
from det3d.inference.lbd_pt import full_volume_bounding_box
from det3d.inference.merge_plan import DUSTING_THRESHOLD_MM, merge_plan_identity, reference_records, validation_cases
from det3d.inference.mirror_tta import inference_tta, resolve_mirror_axes, tta_count
from det3d.inference.post import SaveDetOutputd
from det3d.inference.transforms import LoadInferImaged
from monai.data.box_utils import batched_nms
from det3d.managers.retinanet import RetinaNetManager
from det3d.managers.retinaunet import RetinaUNetManager
from det3d.utils.tensor import plain_tensor
from fran.inference.base import BaseInferer
from fran.inference.cascade import CascadeInferer, img_bbox_collated
from fran.inference.helpers import (
    TTA_VIEWS_KEY,
    channel_first,
    full_meta_from_image,
    load_params,
    mirror_view_combos,
    mirror_view_name,
    sha256,
)
from fran.transforms.inferencetransforms import SaveTTAViewsd, SqueezeListofListsd
from fran.transforms.intensitytransforms import NormaliseClipd
from monai.inferers import SlidingWindowInferer
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, Orientationd, Spacingd, SpatialPadd
from monai.transforms.post.dictionary import Invertd
from nndet.inference.detection import wbc_nms_no_label_ensemble
from tqdm import tqdm
from utilz.cprint import cprint
from utilz.helpers import chunks
from utilz.listify import listify
from utilz.stringz import ast_literal_eval


def full_scan_collated(batch):
    case, = batch
    case["image"] = case["image"].unsqueeze(0)
    return case


class _DetInferer(BaseInferer):
    """Detection on full scans, localiser crops or stored LBD crops."""

    sliding_window_class = SlidingWindowInferer  # detector box callbacks consume MONAI tile coordinates
    build_kwargs = ("run_name", "output", "devices", "safe_mode", "save")
    arch_name = "base"
    stored_input = False  # True: inputs come from the preprocessed store (LBD .pt)
    box_output = SaveDetOutputd
    write_seg = False
    default_mirror_axes = ()
    model_manager = None
    keys_preproc = "L,E,S,O,Norm,Dtype"

    def view_names(self):
        """Names of the kept mirror views in fran order; [] when views are not kept."""
        return [mirror_view_name(c) for c in mirror_view_combos(self.mirror_axes)] if self.keeps_views else []

    def box_keys(self):
        """The merged box key and every kept view's box key."""
        from det3d.inference.post import view_box_keys

        return ["pred_box", *[view_box_keys(name)[0] for name in self.view_names()]]

    def __init__(
        self,
        run_name,
        patch_overlap=None,
        devices=(0,),
        safe_mode=False,
        save=False,
        debug=False,
        mirror_axes=None,
        save_views=False,
        **kwargs,
    ):
        axes = self.default_mirror_axes if mirror_axes is None else mirror_axes
        axes = tuple(axes)
        self.validate_mirrors(axes, save_views)
        cprint(f"Setting up {self.arch_name} Det patch inference", color="red", bold=True)
        super().__init__(
            run_name=run_name,
            patch_overlap=patch_overlap,
            devices=devices,
            safe_mode=safe_mode,
            save=save,
            save_channels=False,
            debug=debug,
            keys_preproc=self.keys_preproc,
            keys_postproc=self.keys_postproc,
            model_manager=self.model_manager,
            mirror_axes=axes,
            save_views=save_views,
            **kwargs,
        )

    def validate_mirrors(self, axes, save_views):
        if axes:
            raise ValueError(f"{self.arch_name} inference runs no mirror TTA, got mirror_axes {axes}")

    def create_preprocess_transforms(self):
        plan = self.params["configs"]["plan_train"]
        self.preprocess_transforms_dict = {
            "L": LoadInferImaged(keys=["image"]),
            "E": EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
            "S": Spacingd(keys=["image"], pixdim=ast_literal_eval(plan["spacing"])),
            "O": Orientationd(keys=["image"], axcodes="RAS"),
            "Norm": NormaliseClipd.from_plan(
                keys=["image"], plan=plan, detection_params=self.dataset_params,
                stored_plan=plan if self.stored_input else None,
            ),
            "Dtype": EnsureTyped(keys=["image"], dtype=torch.float16),
        }
        self.bind_transforms(self.preprocess_transforms_dict)

    def set_postprocess_tfms_keys(self):
        parts = self.keys_postproc.split(",")
        if not self.save:
            parts.remove("Sav")
        if self.return_probabilities and self.write_seg:
            parts.remove("Lab")
        keys = ",".join(parts)
        if "K" in self.postprocess_transforms_dict:
            keys = keys.replace(",Sav", ",K,Sav")
        view_key = self.views_save_key()
        self.postprocess_tfms_keys = keys + view_key

    @cached_property
    def output_writer(self):
        names = self.view_names()
        full_scan = not self.stored_input
        writer = SaveDetOutputd(
            output_dir=self.output_folder,
            run_w="",
            run_p=self.run_name,
            write_seg=self.write_seg,
            view_names=names,
            full_scan=full_scan,
        )
        return writer

    def add_output_transforms(self):
        if self.save:
            self.postprocess_transforms_dict["Sav"] = self.output_writer
            keep_organ = self.organ_keep is not None
            if self.write_seg and keep_organ:
                self.postprocess_transforms_dict["K"] = self.organ_keep
            if self.keeps_views:
                names = self.view_names()
                self.postprocess_transforms_dict["SaV"] = SaveTTAViewsd(
                    keys=[TTA_VIEWS_KEY],
                    output_dir=self.output_folder,
                    view_names=names,
                    score_kind=self.view_score_kind,
                )

    def final_path(self, image):
        if self.write_seg:
            path = super().final_path(image)
        else:
            from det3d.inference.post import det_output_paths

            _, path, _ = det_output_paths(self.output_folder, image)
        return path

    def maybe_filter_images(self, imgs, overwrite=False):
        inputs = listify(imgs)
        paths = [Path(img) for img in inputs]
        if overwrite:
            return paths
        todo = []
        for img in paths:
            final = self.final_path(img)
            if not final.exists():
                todo.append(img)
        return todo

    def markup_paths(self, image):
        from det3d.inference.markups import markup_paths
        from det3d.inference.post import det_output_paths

        _, _, roi = det_output_paths(self.output_folder, image)
        paths = markup_paths(roi)
        return paths

    def segmentation_names(self):
        return ()

    def check_plan_compatibility(self):
        pass

    def prepare_data(self, data, collate_fn=img_bbox_collated):
        if collate_fn is None:
            full_scans = []
            for case in data:
                image = case["image"]
                meta = full_meta_from_image(image)
                bbox = full_volume_bounding_box(image)
                prepared = dict(case, source_image=meta["filename_or_obj"], full_meta=meta, bounding_box=bbox)
                full_scans.append(prepared)
            data = full_scans
            collate_fn = full_scan_collated
        super().prepare_data(data, collate_fn=collate_fn)

    def image_on_model_device(self, batch, device):
        return channel_first(plain_tensor(batch["image"]).float().to(device))


class RetinaUNetInferer(_DetInferer):
    tile_overrides = {}
    arch_name = "RetinaUNet"
    model_manager = RetinaUNetManager
    keys_postproc = "Pack,SqL,InvP,Lab,InvPreBox,Sav"
    write_seg = True

    def segmentation_names(self):
        name = self.params["configs"]["model_params"].get("class_name")
        return (name,)

    @classmethod
    def settings_lines(cls, stage, configs, ckpts, digests, mode="whole-scan"):
        axes = cls.default_mirror_axes
        views = 2 ** len(axes)
        lines = [f"{stage}.tta: {views} (default, mirror_axes {axes})"]
        tile = cls.model_manager.inference_tile_settings()
        for key, value in tile.items():
            lines.append(f"{stage}.tile_{key}: {value} (nnDetection default)")
        return lines, []

    def create_postprocess_transforms(self, preprocess_transform):
        from det3d.inference.post import InvPreprocessBoxd, PackRetinaUNetPredsd, SegToLabeld

        self.postprocess_transforms_dict = {
            "Pack": PackRetinaUNetPredsd(view_names=self.view_names()),
            "SqL": SqueezeListofListsd(keys=["bounding_box"]),
            "InvP": Invertd(
                keys=self.pred_keys,
                transform=preprocess_transform,
                orig_keys="image",
                nearest_interp=False,  # seg scores resample with the forward mode, labels after (nnU-Net order)
            ),
            "Lab": SegToLabeld(),
            "InvPreBox": InvPreprocessBoxd(box_key=self.box_keys()),
        }
        self.add_output_transforms()
        self.bind_transforms(self.postprocess_transforms_dict)

    def validate_mirrors(self, axes, save_views):
        if axes or save_views:
            raise ValueError("Mirror axes and save_views require RetinaUNetNNDetInferer")

    def prepare_model(self):
        super().prepare_model()
        self.inferer.with_coord = True
        settings = self.tile_settings
        for key, value in settings.items():
            setattr(self.model.net, key, value)

    @property
    def tile_settings(self):
        defaults = self.model_manager.inference_tile_settings()
        settings = defaults | self.tile_overrides
        return settings

    def prepare_for_cascade(self):
        self.uses_memory_plan = True

    def window_count(self, padded):
        patch = np.asarray(self.inferer.roi_size)
        overlap = np.asarray(self.inferer.overlap)
        stride_fraction = 1 - overlap
        stride = patch * stride_fraction
        stride = stride.astype(int)
        step = np.maximum(1, stride)
        remaining = padded - patch
        rounded = remaining + step
        rounded = rounded - 1
        extra_tiles = rounded // step
        tiles = 1 + extra_tiles
        count = np.prod(tiles)
        return int(count)

    def model_tile_terms(self, image, patch, voxels, window):
        """Retina U-Net bytes of one tile under native CUDA autocast (det3d calls inference_step outside Fabric):
        pyramid features and every mirror view's head outputs. Kept views stitch the mean and every view:
        (V+1)*C channels."""
        detector = self.model.net
        classes = detector.segmenter.seg_classes
        logit = voxels * classes * 4  # autocast softmax returns float32
        features = self.detector_network_memory(detector, patch, torch.get_autocast_dtype("cuda"))
        views = 2 ** len(self.mirror_axes)
        tile = window + max(features + (views - 1) * logit, (2 * views + 1) * logit)
        if self.keeps_views:
            logit *= views + 1
            classes *= views + 1
        return tile, logit, classes

    @staticmethod
    def detector_network_memory(net, patch, dtype):
        """Retina U-Net retains encoder, lateral, fused and output pyramid maps during decoding."""
        strides = np.asarray(net.encoder.get_strides())
        voxels = np.prod((patch + strides - 1) // strides, axis=1)
        encoder = int(voxels @ net.encoder.get_channels()) * dtype.itemsize
        pyramid = voxels * net.decoder.out_channels * dtype.itemsize
        return encoder + 3 * int(pyramid.sum()) + int(pyramid.max())

    def inference_params(self):
        """nnDetection's case merge defaults."""
        import nndet.compat  # noqa: F401
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        params = BoxEnsemblerSelective.get_default_parameters()
        return params

    @staticmethod
    def tile_origin(unravel_entry):
        spatial = unravel_entry[2:]
        return [int(spatial[0].start), int(spatial[1].start), int(spatial[2].start)]

    def box_tile_weight(self, boxes, tile_size):
        import nndet.compat  # noqa: F401
        from nndet.core.boxes.ops import box_center
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        centers = box_center(boxes) if boxes.numel() else boxes
        return BoxEnsemblerSelective._get_box_in_tile_weight(centers, tile_size)

    def filter_boxes(self, boxes, probs, labels, weights, spatial):
        import nndet.compat  # noqa: F401
        from nndet.core.boxes.clip import clip_boxes_to_image
        from nndet.core.boxes.ops import remove_small_boxes

        params = self.inference_params()
        p_sorted, idx_sorted = probs.sort(descending=True)
        idx_sorted = idx_sorted[: params["model_topk"]]
        idx_sorted = idx_sorted[p_sorted[: params["model_topk"]] > params["model_score_thresh"]]

        b = boxes[idx_sorted]
        p = probs[idx_sorted]
        l = labels[idx_sorted]
        w = weights[idx_sorted]

        b = clip_boxes_to_image(b, spatial)
        keep = remove_small_boxes(b, min_size=params["remove_small_boxes"])
        b, p, l, w = b[keep], p[keep], l[keep], w[keep]

        b, p, l, _w = params["model_nms_fn"](
            boxes=b,
            scores=p,
            labels=l,
            weights=w,
            iou_thresh=params["model_iou"],
        )
        cap = params["model_detections_per_image"]
        b = b[:cap]
        p = p[:cap]
        l = l[:cap]
        return from_nndet(b), p, l

    def merge_tile_boxes(self, acc, spatial):
        if not acc:
            device = next(self.model.net.parameters()).device
            empty = torch.zeros(0, 6, device=device)
            return (
                empty,
                torch.zeros(0, device=device),
                torch.zeros(0, dtype=torch.long, device=device),
            )
        boxes = torch.cat([item["boxes"] for item in acc])
        probs = torch.cat([item["scores"] for item in acc])
        labels = torch.cat([item["labels"] for item in acc])
        weights = torch.cat([item["weights"] for item in acc])
        return self.filter_boxes(boxes, probs, labels, weights, spatial)

    def needs_swi(self, img):
        """Folds fuse inside run_swi, so a fold ensemble always takes it."""
        patch_size = [int(v) for v in self.model.plan["patch_size"]]
        spatial = tuple(int(v) for v in img.shape[-3:])
        return len(self.states) > 1 or any(s > p for s, p in zip(spatial, patch_size))

    def forward_tile(self, img):
        x = img.unsqueeze(0)
        device_type = x.device.type
        with torch.autocast(device_type, enabled=device_type == "cuda"):
            pred = self.model.net.inference_step(x)
        return pred

    def start_merge(self, batch, spatial, count):
        return []

    def swi_predictor(self, win_data, unravel_slice, *, merge, model_index):
        device_type = win_data.device.type
        mixed_precision = device_type == "cuda"
        with torch.autocast(device_type, enabled=mixed_precision):
            pred = self.model.net.inference_step(win_data)
        tile_size = tuple(win_data.shape[-3:])
        for i, entry in enumerate(unravel_slice):
            boxes = pred["pred_boxes"][i].detach()
            scores = pred["pred_scores"][i].detach()
            labels = pred["pred_labels"][i].detach()
            origin = self.tile_origin(entry)
            weights = self.box_tile_weight(boxes, tile_size)
            boxes = offset_nndet_xyxyzz_boxes(boxes, origin)
            merge.append(dict(boxes=boxes, scores=scores, labels=labels, weights=weights))
        return pred["pred_seg"]

    def finish_merge(self, merge, spatial, seg, batch):
        boxes, scores, labels = self.merge_tile_boxes(merge, spatial)
        limit = self.model.plan.get("detections_per_img")
        if limit is not None:
            keep = scores.argsort(descending=True)
            keep = keep[:int(limit)]
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]
        return seg, boxes, scores, labels

    def run_swi(self, img, batch):
        """Run every fold through one merge: tile boxes of all folds feed it, segmentation is the fold mean."""
        spatial = tuple(img.shape[-3:])
        states = batch.get("fold_states", self.states)
        merge = self.start_merge(batch, spatial, len(states))
        for m in self.members(states):
            predictor = partial(self.swi_predictor, merge=merge, model_index=m)
            if self.keeps_views:
                prediction = self.inferer(inputs=img, network=predictor, device="cpu")
            else:
                prediction = self.inferer(inputs=img, network=predictor)
            prediction = prediction.cpu()
            if m == 0:
                seg = prediction
            else:
                seg += prediction
            del prediction
        seg /= len(states)
        result = self.finish_merge(merge, spatial, seg, batch)
        return result

    def predict_inner(self, batch):
        parameter = next(self.model.net.parameters())
        img = self.image_on_model_device(batch, parameter.device)
        self.model.eval()
        if not self.needs_swi(img):
            batch["raw_pred"] = self.forward_tile(img)
            return batch

        vol = img.unsqueeze(0)
        seg, boxes, scores, labels = self.run_swi_fitting(vol, batch)
        batch["stitched_seg"] = seg
        batch["merged_boxes"] = boxes
        batch["merged_scores"] = scores
        batch["merged_labels"] = labels
        return batch

    def run_swi_fitting(self, vol, batch):
        def scan(image):
            result = self.run_swi(image, batch)
            return result

        predict = scan
        if self.uses_memory_plan:
            predict = partial(self.run_with_memory_plan, predict=scan)
        while True:
            try:
                result = predict(vol)
                return result
            except torch.cuda.OutOfMemoryError:
                if self.inferer.sw_batch_size == 1:
                    raise
                self.inferer.sw_batch_size //= 2
            torch.cuda.empty_cache()
            cprint(f"{self.run_name}: CUDA out of memory, tile batch -> {self.inferer.sw_batch_size}", color="yellow")


TILE_SETTING_KEYS = dict(score_thresh="score_thresh", nms_thresh="nms_thresh", detections_per_img="detections_per_img",
                         topk_candidates="topk_candidates_per_level", remove_small_boxes="remove_small_boxes")


def saved_tile_settings(configs):
    """Tile box filter saved with the run: the `postprocess` sheet, or `plan_train` in runs trained before it."""
    source = configs["postprocess"] if "postprocess" in configs else configs["plan_train"]
    settings = {attr: source[key] for attr, key in TILE_SETTING_KEYS.items()}
    return settings


class RetinaUNetNNDetInferer(RetinaUNetInferer):
    """Retina U-Net with a fitted nnDetection box merge."""

    merge_mode = "whole-scan"

    keys_preproc = RetinaUNetInferer.keys_preproc + ",Pad"
    default_mirror_axes = (0, 1, 2)
    save_states = None
    view_score_kind = "probabilities"
    target_metric = "mAP_IoU_0.10_0.50_0.05_MaxDet_100"

    def __init__(
        self, run_name, *, tile_score_thresh=None, tile_nms_thresh=None, topk_candidates=None,
        tile_min_box=None, detections_per_img=None, model_topk=None,
        model_iou=None, model_score_thresh=None, save_states=None,
        **kwargs,
    ):
        super().__init__(run_name, **kwargs)
        self.save_states = save_states
        self.merge_plan = None
        given = dict(score_thresh=tile_score_thresh, nms_thresh=tile_nms_thresh, topk_candidates=topk_candidates,
                     remove_small_boxes=tile_min_box, detections_per_img=detections_per_img)
        self.tile_overrides = {k: v for k, v in given.items() if v is not None}
        given = dict(model_topk=model_topk, model_iou=model_iou, model_score_thresh=model_score_thresh)
        self.merge_overrides = {k: v for k, v in given.items() if v is not None}
        self.merge_settings = dict(self.merge_overrides)

    def validate_mirrors(self, axes, save_views):
        tta_count(axes)
        if save_views and not axes:
            raise ValueError("RetinaUNetNNDetInferer save_views requires mirrored views")

    def resolve_mirror_axes(self, dataset_params):
        axes = resolve_mirror_axes(dataset_params)
        return axes

    @property
    def num_tta(self):
        count = tta_count(self.mirror_axes)
        return count

    def prepare_for_cascade(self):
        super().prepare_for_cascade()
        self.merge_mode = "cascade"
        self.merge_plan = None
        self.merge_settings = dict(self.merge_overrides)

    def needs_swi(self, img):
        return True

    def start_merge(self, batch, spatial, count):
        properties = self.case_properties(batch)
        merge = self.make_tta_ensembler(spatial, properties, count)
        return merge

    def swi_predictor(self, win_data, unravel_slice, *, merge, model_index):
        from det3d.inference.mirror_tta import mirror_tta_step

        device_type = win_data.device.type
        num_tta = self.num_tta
        mixed_precision = device_type == "cuda"
        with torch.autocast(device_type, enabled=mixed_precision):
            views, seg = mirror_tta_step(self.model.net, win_data, num_tta)
        origins = [self.tile_origin(entry) for entry in unravel_slice]
        origin_columns = zip(*origins)
        batch = {"tile_origin": list(origin_columns), "data": win_data}
        for t, pred in enumerate(views):
            merge.model_current = f"model{model_index}_t{t}"
            merge.process_batch(result=pred, batch=batch)
        if self.keeps_views:
            view_segs = [view["pred_seg"] for view in views]
            view_segs.insert(0, seg)
            seg = torch.cat(view_segs, dim=1)
        return seg

    def finish_merge(self, merge, spatial, seg, batch):
        if self.save_states is not None:
            self.save_ensembler_state(merge)
        boxes, scores, labels = self.merge_tta_views(merge)
        if self.keeps_views:
            seg = self.export_views(merge, seg, batch)
        return seg, boxes, scores, labels

    def export_views(self, merge, seg, batch):
        nndet_order = self.nndet_view_combos()
        chunks = len(nndet_order) + 1
        segments = seg.chunk(chunks, dim=1)
        seg, *view_segs = segments
        fran_order = mirror_view_combos(self.mirror_axes)
        order = [nndet_order.index(combo) for combo in fran_order]
        ordered_segs = [view_segs[t] for t in order]
        batch[TTA_VIEWS_KEY] = torch.cat(ordered_segs, dim=1)
        view_boxes = []
        for t in order:
            slots = [name for name in merge.model_results if name.endswith(f"_t{t}")]
            if len(slots) == 1:
                boxes, scores, labels, _ = merge.process_model(slots[0])
            else:
                result = merge.get_case_result(names=slots)
                boxes = result["pred_boxes"]
                scores = result["pred_scores"]
                labels = result["pred_labels"]
            boxes = from_nndet(boxes)
            view_boxes.append((boxes, scores, labels))
        batch["pred_view_boxes"] = view_boxes
        return seg

    @staticmethod
    def case_properties(batch):
        """Keep native ITK geometry and both centre-coordinate RAS affines for grid replay."""
        image = batch["image"]
        meta = getattr(image, "meta", {})
        case_id = batch.get("case_id", meta.get("case_id"))
        if case_id is None and "filename_or_obj" in meta:
            case_id = Path(meta["filename_or_obj"]).name.removesuffix(".gz").removesuffix(".nii").removesuffix(".pt")
        props = dict(case_id=case_id, original_size_of_raw_data=None, itk_origin=None,
                     itk_spacing=None, itk_direction=None)
        if "original_affine" in meta and "spatial_shape" in meta:
            native = np.asarray(meta["original_affine"]).reshape(4, 4)
            itk = np.diag([-1, -1, 1, 1]) @ native
            spacing = np.linalg.norm(itk[:3, :3], axis=0)
            props.update(original_size_of_raw_data=tuple(np.asarray(meta["spatial_shape"]).ravel()[::-1]),
                         itk_origin=tuple(itk[:3, 3]), itk_spacing=tuple(spacing),
                         itk_direction=tuple((itk[:3, :3] / spacing).ravel()),
                         native_affine=native, model_affine=np.asarray(image.affine).reshape(4, 4))
        return props

    def make_tta_ensembler(self, spatial, properties, num_models=1):
        """Allocate one nnDetection slot per fold and mirror view."""
        import nndet.compat  # noqa: F401
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        parameters = BoxEnsemblerSelective.get_default_parameters()
        settings = self.inference_params()
        parameters.update(settings)
        properties = dict(properties, shape=spatial)
        ensembler = BoxEnsemblerSelective(properties=properties, parameters=parameters)
        count = max(1, self.num_tta)
        for m in range(num_models):
            for t in range(count):
                ensembler.add_model(name=f"model{m}_t{t}", model_weight=1.0)
        return ensembler

    def nndet_view_combos(self):
        from nndet.inference.transforms import get_tta_transforms

        transforms, _ = get_tta_transforms(self.num_tta, True)
        dims = [getattr(transform, "dims", ()) for transform in transforms]
        combos = [tuple(axes) for axes in dims]
        return combos

    def merge_tta_views(self, ensembler):
        pred = ensembler.get_case_result(restore=False)
        boxes = from_nndet(pred["pred_boxes"])
        labels = pred["pred_labels"].long()
        return boxes, pred["pred_scores"], labels

    def save_ensembler_state(self, ensembler):
        from nndet.inference.ensembler.detection import BoxEnsembler

        properties = ensembler.properties
        case_id = properties["case_id"]
        if not case_id or "model_affine" not in properties:
            raise ValueError(f"save_states={self.save_states}, case_id={case_id!r}, geometry keys={sorted(properties)}")
        folder = Path(self.save_states)
        folder.mkdir(parents=True, exist_ok=True)
        # The selective writer truncates and reorders tied scores. Its parent saves the full slot.
        with TemporaryDirectory(dir=folder) as temp:
            BoxEnsembler.save_state(ensembler, Path(temp), case_id)
            name = f"{case_id}_{ensembler.ID}.pt"
            with open(Path(temp) / name, "rb") as saved:
                os.fsync(saved.fileno())  # on disk before the rename: a crash must not leave an empty file
            (Path(temp) / name).replace(folder / name)

    def create_preprocess_transforms(self):
        super().create_preprocess_transforms()
        self.Pad = SpatialPadd(keys=["image"], spatial_size=self.plan["patch_size"])
        self.preprocess_transforms_dict["Pad"] = self.Pad

    def setup(self):
        self.read_merge_plan()
        super().setup()

    def setup_for_collection(self):
        """Load the model for saving raw slots without a fitted plan."""
        self.merge_plan = None
        self.merge_settings = dict(self.merge_overrides)
        super().setup()

    def inference_params(self):
        params = super().inference_params()
        if len(self.plan["fg_labels"]) > 1:
            params["ensemble_nms_fn"] = wbc_nms_no_label_ensemble
        params.update(self.merge_settings)
        return params

    @staticmethod
    def transform_box(box, centre_transform):
        from det3d.inference.post import transform_voxel_box

        bounds = transform_voxel_box(box, centre_transform)
        return bounds

    def prepare_case(self, case_id, image_path, preprocess):
        """Keep the input affine before padding or resampling."""
        data = {"image": image_path, "case_id": case_id}
        if image_path.suffix == ".pt":
            data = preprocess(data, end=1)
            native = data["image"]
            batch = preprocess(data, start=1)
        else:
            native = nib.load(image_path)
            batch = preprocess(data)
        image = batch["image"].unsqueeze(0)
        image.meta["original_affine"] = native.affine
        image.meta["spatial_shape"] = native.shape
        batch["image"] = image
        return batch

    @staticmethod
    def write_ground_truth(case_id, records, properties, label_map, gt_dir):
        """Native exclusive XYZXYZ edges to model-grid xyxyzz with minima padded by one, unclipped."""
        if properties["case_id"] != case_id:
            raise ValueError(f'{case_id}: properties.case_id={properties["case_id"]}')
        transform = np.linalg.solve(properties["model_affine"], properties["native_affine"])
        boxes, classes = [], []
        for record in records:
            label = record["label"]
            if label not in label_map:
                raise ValueError(f"{case_id}: label={label}, label_map={label_map}")
            boxes.append(RetinaUNetNNDetInferer.transform_box(record["bbox_xyzxyz"], transform))
            classes.append(label_map[label])
        boxes = to_nndet(torch.as_tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 6)))
        folder = Path(gt_dir)
        folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=folder, delete=False) as temp:
            np.savez(temp, boxes=boxes.numpy(), classes=np.asarray(classes, dtype=int))
            temp.flush()
            os.fsync(temp.fileno())  # on disk before the rename: a crash must not leave an empty file
        Path(temp.name).replace(folder / f"{case_id}_boxes_gt.npz")

    def stored_preprocess(self):
        transforms = self.preprocess_transforms_dict.copy()
        transforms["Norm"] = NormaliseClipd.from_plan(
            keys=["image"], plan=self.plan, detection_params=self.dataset_params, stored_plan=self.plan
        )
        keys = f"{RetinaUNetInfererPT.keys_preproc},Pad"
        selected = self.tfms_from_dict(keys, transforms)
        preprocess = Compose(selected)
        return preprocess

    def collect_states(self, cases, states, gt, references, label_map, crops=None, chunksize=12):
        """Resume cases without a complete pair of raw slots and model-grid references."""
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        saved = BoxEnsemblerSelective.get_case_ids(states)
        done = set(saved)
        todo = []
        for case_id in cases:
            target = gt / f"{case_id}_boxes_gt.npz"
            if case_id not in done or not target.is_file():
                todo.append(case_id)
        collect = partial(self.collect_case, cases=cases, references=references, gt=gt, label_map=label_map)
        previous = self.save_states
        self.save_states = states
        try:
            if crops is None:
                self.setup_for_collection()
                preprocess = self.preprocess_compose
                if self.merge_mode == "cascade":
                    preprocess = self.stored_preprocess()
                for case_id in tqdm(todo, unit="scan"):
                    batch = self.prepare_case(case_id, cases[case_id]["image"], preprocess)
                    collect(case_id, batch)
            else:
                groups = chunks(todo, n_sized_chunks=chunksize)
                for ids in tqdm(groups, unit="chunk"):
                    images = [cases[key]["image"] for key in ids]
                    data = crops(images)
                    self.collect_crop_states(ids, data, collect)
        finally:
            self.save_states = previous

    def collect_crop_states(self, ids, data, collect):
        try:
            self.setup_for_collection()
            self.prepare_data(data)
            for case_id, batch in zip(ids, self.pred_dl, strict=True):
                batch["case_id"] = case_id
                self.scan_name = case_id
                bbox = batch["bounding_box"][0]
                origin = [axis.start for axis in bbox[-3:]]
                collect(case_id, batch, origin)
        finally:
            CascadeInferer.release_model(self)

    @torch.inference_mode()
    def collect_case(self, case_id, batch, origin=None, *, cases, references, gt, label_map):
        reference = references / f"{case_id}.json"
        raw = reference.read_text()
        records = json.loads(raw)["boxes"]
        if origin is not None:
            offset = origin * 2
            for record in records:
                corners = zip(record["bbox_xyzxyz"], offset, strict=True)
                record["bbox_xyzxyz"] = [value - start for value, start in corners]
        properties = self.case_properties(batch)
        self.write_ground_truth(case_id, records, properties, label_map, gt)
        member = cases[case_id]["member"]
        batch["fold_states"] = [self.states[member]]
        self.predict_inner(batch)

    def merge_plan_stage(self, case_ids=None):
        """Reuse or fit the plan for the checkpoint's training inputs."""
        training_mode = self.plan["mode"]
        modes = {"source": "whole-scan", "lbd": "cascade"}
        if training_mode not in modes:
            raise ValueError(f"Unsupported training mode {training_mode!r} for merge-plan fitting")
        self.merge_mode = modes[training_mode]
        try:
            record = self.read_merge_plan()
        except (FileNotFoundError, ValueError):
            record = None
        if record is None:
            record = self.fit_merge_plan(case_ids=case_ids)
        return record

    def fit_merge_plan(self, crops=None, case_ids=None, chunksize=12):
        """Fit on validation images, localiser crops or stored LBD crops."""
        self.merge_plan = None
        self.merge_settings = dict(self.merge_overrides)
        if crops is not None and self.merge_mode != "cascade":
            raise ValueError("Call prepare_for_cascade() before fitting localiser crops")
        stored_input = self.merge_mode == "cascade" and crops is None
        stage, cases, label_map = self.open_merge_stage(stored_input, case_ids)
        states = stage / "states"
        gt = stage / "gt"
        references = stage / "references"
        self.collect_states(cases, states, gt, references, label_map, crops, chunksize)
        record = self.sweep(cases, states, gt, label_map, dusting_threshold=DUSTING_THRESHOLD_MM)
        shutil.rmtree(stage)
        cprint(f"{self.run_name}: merge-plan stage {stage.name} done, tile batch {self.inferer.sw_batch_size}, "
               f"{record['metric']}={record['score']:.4f}", color="cyan")
        return record

    def open_merge_stage(self, stored_input, case_ids):
        """Open or resume the stage with this cohort's native reference boxes."""
        path = self.winners_path()
        params = [load_params(ckpt) for ckpt in self.ckpts]
        folds = [p["configs"]["dataset_params"]["fold"] for p in params]
        fold = folds[0] if len(folds) == 1 else folds
        plan = self.params["configs"]["plan_train"]
        try:
            cases = validation_cases(self.project, plan, fold, stored_input=stored_input, case_ids=case_ids)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"{self.run_name}: fitting {path} requires validation data for fold {fold}. {error}"
            ) from error
        stage = path.parent / "_stage" / path.stem
        owner = stage / "inputs.json"
        mirror_axes = list(self.mirror_axes)
        inputs = dict(checkpoint_sha256=self.checkpoint_sha256, tile_settings=self.tile_settings,
                      mirror_axes=mirror_axes)
        if stored_input or case_ids is not None:
            inputs["stored_input"] = stored_input
            inputs["case_ids"] = sorted(cases)
        if stage.is_dir() and (not owner.is_file() or json.loads(owner.read_text()) != inputs):
            shutil.rmtree(stage)
        (stage / "references").mkdir(parents=True, exist_ok=True)
        owner.with_suffix(".tmp").write_text(json.dumps(inputs))
        owner.with_suffix(".tmp").replace(owner)
        label_map = {label: index for index, label in enumerate(plan["fg_labels"])}
        cprint(f"{self.run_name}: merge-plan stage {path.name} start, fold {fold}, {len(cases)} cases", color="cyan")
        for case_id, case in cases.items():
            reference = stage / "references" / f"{case_id}.json"
            if not reference.is_file():
                records = reference_records(case["lm"], case["remapping"], plan["fg_labels"], DUSTING_THRESHOLD_MM)
                reference.with_suffix(".tmp").write_text(json.dumps({"boxes": records}))
                reference.with_suffix(".tmp").replace(reference)
        return stage, cases, label_map

    @staticmethod
    def check_cohort(case_ids, pred_dir, gt_dir):
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        counts = Counter(iter(case_ids))
        expected = set(counts)
        states = set(BoxEnsemblerSelective.get_case_ids(pred_dir))
        gt = {p.name.removesuffix("_boxes_gt.npz") for p in Path(gt_dir).glob("*_boxes_gt.npz")}
        duplicates = sorted(key for key, count in counts.items() if count != 1)
        if not expected or duplicates or states != expected or gt != expected:
            raise ValueError(f"cohort={len(expected)}, duplicates={duplicates}, "
                             f"states missing={sorted(expected-states)}, extra={sorted(states-expected)}, "
                             f"GT missing={sorted(expected-gt)}, extra={sorted(gt-expected)}")

    @cached_property
    def member_sha256(self):
        hashes = [sha256(ckpt) for ckpt in self.ckpts]
        return sorted(hashes)

    @property
    def checkpoint_sha256(self):
        _, digest = merge_plan_identity(self.ckpts, self.merge_mode, self.member_sha256)
        return digest

    def winners_path(self):
        path, _ = merge_plan_identity(self.ckpts, self.merge_mode, self.member_sha256)
        return path

    @staticmethod
    def decode_parameters(parameters, fg_labels):
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        defaults, grid = BoxEnsemblerSelective.sweep_parameters()
        if len(fg_labels) > 1:
            grid["ensemble_nms_fn"] = [defaults["ensemble_nms_fn"], wbc_nms_no_label_ensemble]
        if not isinstance(parameters, dict):
            raise ValueError("expected a merge parameter dictionary")
        keys = parameters.keys()
        expected = defaults.keys()
        if keys != expected:
            raise ValueError("unexpected merge parameter keys")
        params = parameters.copy()
        for key, default in defaults.items():
            value = params[key]
            if callable(default):
                functions = grid.get(key, [default])
                choices = {fn.__name__: fn for fn in functions}
                if value not in choices:
                    raise ValueError(f"{key}={value!r}")
                params[key] = choices[value]
                continue
            if type(value) not in (int, float) or value < 0:
                raise ValueError(f"{key}={value!r}")
            if isinstance(default, int):
                valid = type(value) is int and value > 0
            elif key == "remove_small_boxes":
                valid = math.isfinite(value)
            else:
                valid = value <= 1
            if not valid:
                raise ValueError(f"{key}={value!r}")
        return params

    @classmethod
    def read_plan_file(cls, path, mode, tile, digest, fg_labels):
        """Validate one plan and resolve the recorded nnDetection functions."""
        owner = "cascade" if mode == "cascade" else "detector"
        command = f"Run {owner}.fit_merge_plan()"
        try:
            raw = path.read_bytes()
            record = json.loads(raw)
            if record["mode"] != mode:
                raise ValueError("stale plan mode")
            if record["tile_settings"] != tile:
                raise ValueError("stale tile settings")
            if record["checkpoint_sha256"] != digest:
                raise ValueError("stale checkpoint digest")
            params = cls.decode_parameters(record["parameters"], fg_labels)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing merge plan {path}. {command}") from error
        except (KeyError, TypeError, ValueError, OverflowError, OSError) as error:
            raise ValueError(f"Invalid merge plan {path} ({error}). {command}") from error
        return record, params

    def read_merge_plan(self):
        if self.merge_plan is None or self.merge_plan["mode"] != self.merge_mode:
            path, digest = merge_plan_identity(self.ckpts, self.merge_mode, self.member_sha256)
            record, params = self.read_plan_file(
                path, self.merge_mode, self.tile_settings, digest, self.plan["fg_labels"]
            )
            self.merge_settings = params | self.merge_overrides
            self.merge_plan = record
        return self.merge_plan

    @classmethod
    def settings_lines(cls, stage, configs, ckpts, digests, mode="whole-scan"):
        lines, paths = super().settings_lines(stage, configs, ckpts, digests, mode)
        path, digest = merge_plan_identity(ckpts, mode, digests)
        tile = cls.model_manager.inference_tile_settings()
        labels = configs["plan_train"]["fg_labels"]
        try:
            record, _ = cls.read_plan_file(path, mode, tile, digest, labels)
        except FileNotFoundError:
            lines.append(f"{stage}.merge: {path.name} missing")
        except ValueError as error:
            lines.append(f"{stage}.merge: {path.name} invalid ({error.__cause__})")
        else:
            lines.append(f"{stage}.merge: {path.name} {record['parameters']} (fitted)")
            paths.append(path)
        return lines, paths

    def sweep(self, case_ids, pred_dir, gt_dir, label_map, dusting_threshold=None):
        """Score saved predictions on the exact cohort and write this detector's plan."""
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective
        from nndet.inference.sweeper import BoxSweeper

        path = self.winners_path()
        case_ids = list(case_ids)
        self.check_cohort(case_ids, pred_dir, gt_dir)
        classes = [str(label) for label in self.plan["fg_labels"]]
        if set(label_map.values()) != set(range(len(classes))):
            raise ValueError(f"label_map={label_map}, fg_labels={self.plan['fg_labels']}")
        # BoxSweeper asks its state reader for the starting parameters as well as the grid.
        # Keep constructor overrides (e.g. model_topk) during every candidate evaluation.
        _, grid = BoxEnsemblerSelective.sweep_parameters()
        reader = SimpleNamespace(get_case_ids=BoxEnsemblerSelective.get_case_ids,
                                 from_checkpoint=BoxEnsemblerSelective.from_checkpoint,
                                 sweep_parameters=lambda: (self.inference_params(), grid))
        sweeper = BoxSweeper(classes, pred_dir, gt_dir, self.target_metric, reader)
        state = sweeper.run_postprocessing_sweep()
        score = float(sweeper._evaluate_value(state)[self.target_metric])
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
        self.load_weights()
        epoch = self.epochs[0] if len(self.epochs) == 1 else self.epochs
        parameters = state.copy()
        for key, value in state.items():
            if callable(value):
                parameters[key] = value.__name__
        axes = list(self.mirror_axes)
        ordered = sorted(case_ids)
        names = [path.parents[1].name for path in self.ckpts]
        record = dict(
            checkpoint_sha256=self.checkpoint_sha256, member_sha256=self.member_sha256,
            member_runs=names, mode=self.merge_mode, epoch=epoch, mirror_axes=axes,
            tile_settings=self.tile_settings, det3d_commit=commit, case_ids=ordered, case_count=len(case_ids),
            label_map=label_map, reference_dusting_threshold_mm=dusting_threshold,
            metric=self.target_metric, score=score, parameters=parameters,
        )
        path.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
            json.dump(record, temp, indent=2, allow_nan=False)
            temp.write("\n")
            temp.flush()
            os.fsync(temp.fileno())
        Path(temp.name).replace(path)
        self.merge_settings = state | self.merge_overrides
        self.merge_plan = record
        return record


class RetinaNetInferer(_DetInferer):
    arch_name = "RetinaNet"
    model_manager = RetinaNetManager
    keys_postproc = "Pack,SqL,InvPreBox,Sav"

    @classmethod
    def settings_lines(cls, stage, configs, ckpts, digests, mode="whole-scan"):
        source = "postprocess" if "postprocess" in configs else "plan_train"
        views = inference_tta(configs)
        lines = [f"{stage}.tta: 0 (default, checkpoint {views})"]
        tile = saved_tile_settings(configs)
        for key, value in tile.items():
            lines.append(f"{stage}.tile_{key}: {value} (saved: {source})")
        return lines, []

    def prepare_model(self):
        super().prepare_model()
        self.model.detector.set_sliding_window_inferer(
            roi_size=self.model.val_patch_size, overlap=self.inferer.overlap,
            sw_batch_size=self.inferer.sw_batch_size, mode="constant", device="cpu",
        )

    def create_postprocess_transforms(self, preprocess_transform):
        from det3d.inference.post import InvPreprocessBoxd, PackRetinaNetPredsd

        self.postprocess_transforms_dict = {
            "Pack": PackRetinaNetPredsd(),
            "SqL": SqueezeListofListsd(keys=["bounding_box"]),
            "InvPreBox": InvPreprocessBoxd(),
        }
        self.add_output_transforms()
        self.bind_transforms(self.postprocess_transforms_dict)

    def predict_inner(self, batch):
        """Boxes of every fold are pooled and reduced by the detector's own class-wise NMS."""
        img = self.image_on_model_device(batch, next(self.model.parameters()).device)
        detector = self.model.detector
        detector.eval()
        val_input = img.contiguous()
        patch_size = self.model.val_patch_size
        use_inferer = val_input[0, ...].numel() >= int(torch.prod(torch.tensor(patch_size)))
        outputs = []
        for _ in self.members(self.states):
            with torch.inference_mode():
                output = detector([val_input], use_inferer=use_inferer)
            outputs.append(output[0])
        pooled = {key: torch.cat([output[key] for output in outputs]) for key in ("box", "label", "label_scores")}
        selector = detector.box_selector
        keep = batched_nms(pooled["box"], pooled["label_scores"], pooled["label"], selector.nms_thresh,
                           box_overlap_metric=selector.box_overlap_metric, max_proposals=selector.detections_per_img)
        batch["raw_pred"] = {key: value[keep] for key, value in pooled.items()}
        return batch


class RetinaUNetInfererPT(RetinaUNetInferer):
    """Pre-spaced LBD .pt crops; patch post includes save when save=True."""

    keys_preproc = "L,E,Norm,Dtype"
    stored_input = True
    keys_postproc = "Pack,SqL,Lab,W,Sav"

    def create_postprocess_transforms(self, preprocess_transform):
        from fran.transforms.inferencetransforms import MakeWritabled

        from det3d.inference.post import PackRetinaUNetPredsd, SegToLabeld

        self.postprocess_transforms_dict = {
            "Pack": PackRetinaUNetPredsd(),
            "SqL": SqueezeListofListsd(keys=["bounding_box"]),
            "Lab": SegToLabeld(),
            "W": MakeWritabled(keys=["pred"]),
        }
        if self.save:
            self.postprocess_transforms_dict["Sav"] = self.output_writer
        self.bind_transforms(self.postprocess_transforms_dict)

# %%
# SECTION:-------------------- setup --------------------------------------------------------------------------------------
if __name__ == "__main__":
    from pathlib import Path

    import torch
    from fran.inference import helpers
    from fran.inference.cascade import img_bbox_collated
    from fran.inference.common_vars import *
    from utilz.imageviewers import ImageBBoxViewer, ImageMaskViewer

    devices = [0]
    safe_mode = True
    patch_overlap = 0.25
    debug_ = False


# %%
# SECTION:-------------------- LIDC patch — 0 paths ---------------------------------------------------------------------
    run_p = "LIDCA-QUARK"
    project_title = "lidca"
    case_id = "lidc_0001"

    lidc_fldr = Path("/media/UB/datasets/lidc/images")
    lbd_pt_fldr = Path(
        "/r/datasets/preprocessed/lidca/lbd/spc_080_080_150_rlb40c36831_rlb40c36831_ex000/images"
    )
    imgs_nii = [p for p in sorted(lidc_fldr.glob("*.nii.gz")) if case_id in p.name]
    imgs_pt = sorted(lbd_pt_fldr.glob("*.pt"))
    imgs_pt = [p for p in imgs_pt if case_id in p.name]

# %%
# SECTION:-------------------- LIDC RetinaUNet nifti — 1 setup ----------------------------------------------------------
    D = RetinaUNetInferer(
        run_name=run_p,
        devices=devices,
        safe_mode=safe_mode,
        patch_overlap=patch_overlap,
        debug=debug_,
        save=False,
    )
    data_nii = helpers.load_images_nifti(imgs_nii)
    D.setup()
    D.prepare_data(data=data_nii, collate_fn=img_bbox_collated)
    D.create_and_set_postprocess_transforms()
    print("preproc", D.keys_preproc)
    print("postproc", D.keys_postproc)
    print("patch_size", [int(v) for v in D.model.plan["patch_size"]])

# %%
# SECTION:-------------------- LIDC RetinaUNet nifti — 2 predict_inner ---------------------------------------------------
    batch = next(iter(D.pred_dl))
    batch = D.predict_inner(batch)
    if "raw_pred" in batch:
        print("path: single tile")
        raw = batch["raw_pred"]
        print("raw boxes", raw["pred_boxes"].shape, "raw seg", raw["pred_seg"].shape)
    else:
        print("path: swi", batch["merged_boxes"].shape, batch["stitched_seg"].shape)

# %%
# SECTION:-------------------- LIDC RetinaUNet nifti — 3 postprocess stepwise -------------------------------------------
    tfms = D.postprocess_transforms_dict
    dici = dict(batch)
    for key in D.keys_postproc.split(","):
        dici = tfms[key](dici)
        print(
            key,
            "pred fg",
            int(dici["pred"].sum()),
            "n_boxes",
            dici["pred_box"].shape[0],
        )
    img = dici["image"][0, 0].detach().cpu()
    pred = dici["pred"][0].detach().cpu()
    boxes = dici["pred_box"].detach().cpu()
    ImageMaskViewer([img, pred], "nifti")
    ImageBBoxViewer(img, boxes)

# %%
# SECTION:-------------------- LIDC RetinaUNet LBD .pt — 4 setup --------------------------------------------------------
    D = PatchInfererLBD(
        run_name=run_p,
        devices=devices,
        safe_mode=safe_mode,
        patch_overlap=patch_overlap,
        debug=debug_,
        save=False,
    )
    from det3d.inference.lbd_pt import load_lbd_pt_patch_data

    data_pt = load_lbd_pt_patch_data(imgs_pt)
    D.setup()
    D.prepare_data(data=data_pt, collate_fn=img_bbox_collated)
    D.create_and_set_postprocess_transforms()
    print("LBD crop shape", tuple(data_pt[0]["image"].shape))

# %%
# SECTION:-------------------- LIDC RetinaUNet LBD .pt — 5 predict + postprocess ---------------------------------------
    batch = next(iter(D.pred_dl))
    batch = D.predict_inner(batch)
    batch = D.postprocess(batch)
    img = batch["image"][0, 0].detach().cpu()
    pred = batch["pred"][0].detach().cpu()
    boxes = batch["pred_box"].detach().cpu()
    scores = batch["pred_score"].detach().cpu()
    print("LBD fg", int(pred.sum()), "n_boxes", boxes.shape[0], "score_max", float(scores.max()))
    ImageMaskViewer([img, pred], "lbd")
    ImageBBoxViewer(img, boxes)

# %%
# SECTION:-------------------- LIDC patch — 6 single-tile probe ---------------------------------------------------------
    batch = next(iter(D.pred_dl))
    img = plain_tensor(batch["image"]).float()
    if img.dim() == 5:
        img = img[0]
    if img.dim() == 3:
        img = img.unsqueeze(0)
    patch_size = [int(v) for v in D.model.plan["patch_size"]]
    sx, sy, sz = 60, 0, 100
    slc = (
        slice(sx, sx + patch_size[0]),
        slice(sy, sy + patch_size[1]),
        slice(sz, sz + patch_size[2]),
    )
    im_tile = img[slc].unsqueeze(0).to(next(D.model.net.parameters()).device)
    raw = D.forward_tile(im_tile)
    print("tile raw boxes", raw["pred_boxes"].shape)

# %%
# SECTION:-------------------- LIDC RetinaNet patch — 7 setup -----------------------------------------------------------
    P = PatchInferer(
        run_name=run_p,
        devices=devices,
        safe_mode=safe_mode,
        patch_overlap=patch_overlap,
        debug=debug_,
        save=False,
    )
    P.setup()
    P.prepare_data(data=data_pt, collate_fn=img_bbox_collated)
    P.create_and_set_postprocess_transforms()

# %%
    batch = next(iter(P.pred_dl))
    batch = P.predict_inner(batch)
    batch = P.postprocess(batch)
    img = batch["image"][0, 0].detach().cpu()
    boxes = batch["pred_box"].detach().cpu()
    print("RetinaNet n_boxes", boxes.shape[0])
    ImageBBoxViewer(img, boxes)
