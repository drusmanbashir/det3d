import json
import os
import shutil
import subprocess
from collections import Counter
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
from det3d.geometry.nndet_boxes import from_nndet, offset_nndet_xyxyzz_boxes, to_nndet
from det3d.inference.merge_plan import DUSTING_THRESHOLD_MM, reference_records, validation_cases
from det3d.inference.mirror_tta import MIRROR_AXES_BY_TTA
from det3d.inference.transforms import LoadInferImaged
from det3d.managers.retinanet import RetinaNetManager
from det3d.managers.retinaunet import RetinaUNetManager
from det3d.utils.tensor import plain_tensor
from fran.inference.base import BaseInferer
from fran.inference.cascade import img_bbox_collated
from fran.inference.helpers import (
    TTA_VIEWS_KEY,
    channel_first,
    mirror_axes_from_params,
    mirror_view_combos,
    mirror_view_name,
    sha256,
)
from fran.transforms.inferencetransforms import SqueezeListofListsd
from fran.transforms.intensitytransforms import NormaliseClipd
from monai.inferers import SlidingWindowInferer
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, Orientationd, Spacingd, SpatialPadd
from monai.transforms.post.dictionary import Invertd
from tqdm import tqdm
from utilz.cprint import cprint
from utilz.stringz import ast_literal_eval


class _DetInferer(BaseInferer):
    """Det patch inference on localiser crops (or stored LBD crops when stored_input)."""

    sliding_window_class = SlidingWindowInferer  # detector box callbacks consume MONAI tile coordinates
    arch_name = "base"
    stored_input = False  # True: inputs come from the preprocessed store (LBD .pt)
    default_mirror_axes = ()
    force_slots = False  # one identity ensembler slot without mirroring (RetinaUNetNNDetInferer mirror_views=1)

    def window_count(self, padded):
        patch = np.asarray(self.inferer.roi_size)
        step = np.maximum(1, (patch * (1 - np.asarray(self.inferer.overlap))).astype(int))
        return int(np.prod(1 + (padded - patch + step - 1) // step))

    def resolve_mirror_axes(self, dataset_params):
        """fran hook: the run's saved mirror axes (`det3d.inference.mirror_tta.resolve_mirror_axes`)."""
        from det3d.inference.mirror_tta import resolve_mirror_axes

        return resolve_mirror_axes(dataset_params)

    def view_names(self):
        """Names of the kept mirror views in fran order; [] when views are not kept."""
        return [mirror_view_name(c) for c in mirror_view_combos(self.mirror_axes)] if self.keeps_views else []

    def box_keys(self):
        """The merged box key and every kept view's box key."""
        from det3d.inference.post import view_box_keys

        return ["pred_box", *[view_box_keys(name)[0] for name in self.view_names()]]

    @property
    def num_tta(self):
        """nnDetection view count of self.mirror_axes (the ensembler slots and get_tta_transforms follow it)."""
        from det3d.inference.mirror_tta import tta_count

        return tta_count(self.mirror_axes)
    model_manager = None
    keys_preproc = "L,E,S,O,Norm,Dtype"

    def __init__(
        self,
        run_name,
        project_title=None,
        patch_overlap=None,
        devices=(0,),
        safe_mode=False,
        save=False,
        params=None,
        ckpt=None,
        debug=False,
        save_states=None,
        mirror_axes=None,
        **kwargs,
    ):
        self.save_states = save_states
        cprint(f"Setting up {self.arch_name} Det patch inference", color="red", bold=True)
        super().__init__(
            run_name=run_name,
            project_title=project_title,
            patch_overlap=patch_overlap,
            devices=devices,
            safe_mode=safe_mode,
            save=save,
            save_channels=False,
            params=params,
            ckpt=ckpt,
            debug=debug,
            keys_preproc=self.keys_preproc,
            keys_postproc=self.keys_postproc,
            model_manager=self.model_manager,
            mirror_axes=self.default_mirror_axes if mirror_axes is None else mirror_axes,
            **kwargs,
        )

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
        self.postprocess_tfms_keys = ",".join(
            k for k in self.keys_postproc.split(",") if self.save or k != "Sav"
        )

    def check_plan_compatibility(self):
        pass

    def prepare_data(self, data, collate_fn=img_bbox_collated):
        super().prepare_data(data, collate_fn=collate_fn)

    def image_on_model_device(self, batch, device):
        return channel_first(plain_tensor(batch["image"]).float().to(device))


class RetinaUNetInferer(_DetInferer):
    save_states = None
    default_mirror_axes = MIRROR_AXES_BY_TTA[8]
    tile_overrides = {}
    arch_name = "RetinaUNet"
    view_score_kind = "probabilities"  # nnDetection pred_seg is the segmenter's softmax
    model_manager = RetinaUNetManager
    keys_postproc = "Pack,SqL,InvP,Lab,InvPreBox"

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
        self.bind_transforms(self.postprocess_transforms_dict)

    def setup(self):
        super().setup()
        self.inferer.with_coord = True
        for key, value in self.tile_settings.items():
            setattr(self.model.net, key, value)

    @property
    def tile_settings(self):
        defaults = self.model_manager.inference_tile_settings()
        settings = defaults | self.tile_overrides
        return settings

    def prepare_for_cascade(self):
        """Run each scan under the cascade's memory plan (tile batch and stitch device sized for this crop; an
        out-of-memory retries once with one tile stitched on CPU); run_swi drops its own box state on every exit."""
        self.uses_memory_plan = True
        scan = self.run_swi

        def planned(image, properties=None):
            return self.run_with_memory_plan(image, lambda volume: scan(volume, properties))

        self.run_swi = planned

    def model_tile_terms(self, image, patch, voxels, window):
        """Retina U-Net bytes of one tile under native CUDA autocast (det3d calls inference_step outside Fabric):
        pyramid features and every mirror view's head outputs. Kept views stitch the mean and every view:
        (V+1)*C channels."""
        detector = self.model.net
        classes = detector.segmenter.seg_classes
        logit = voxels * classes * 4  # autocast softmax returns float32
        features = self.detector_network_memory(detector, patch, torch.get_autocast_dtype("cuda"))
        views = max(1, self.num_tta)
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

    def offset_boxes(self, boxes, origin):
        return offset_nndet_xyxyzz_boxes(boxes, origin)

    def box_tile_weight(self, boxes, tile_size):
        import nndet.compat  # noqa: F401
        from nndet.core.boxes.ops import box_center
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        centers = box_center(boxes) if boxes.numel() else boxes
        return BoxEnsemblerSelective._get_box_in_tile_weight(centers, tile_size)

    def clip_boxes_xyzxyz(self, boxes, spatial):
        if boxes.numel() == 0:
            return boxes
        out = boxes.clone()
        out[:, 0] = out[:, 0].clamp(0, spatial[0])
        out[:, 1] = out[:, 1].clamp(0, spatial[1])
        out[:, 2] = out[:, 2].clamp(0, spatial[2])
        out[:, 3] = out[:, 3].clamp(0, spatial[0])
        out[:, 4] = out[:, 4].clamp(0, spatial[1])
        out[:, 5] = out[:, 5].clamp(0, spatial[2])
        return out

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
        patch_size = [int(v) for v in self.model.plan["patch_size"]]
        spatial = tuple(int(v) for v in img.shape[-3:])
        return any(s > p for s, p in zip(spatial, patch_size))

    def forward_tile(self, img):
        x = img.unsqueeze(0)
        device_type = x.device.type
        with torch.autocast(device_type, enabled=device_type == "cuda"):
            pred = self.model.net.inference_step(x)
        return pred

    def swi_predictor(self, win_data, unravel_slice):
        """Predict every mirror view (self.mirror_axes, nnDetection order); the seg is the mean over views.
        With TTA, or when saving states, each view goes to its own nnDetection BoxEnsemblerSelective model slot
        (TTA 0: the identity view in one slot); otherwise boxes are tile-weighted into one pool."""
        from det3d.inference.mirror_tta import mirror_tta_step

        device_type = win_data.device.type
        with torch.autocast(device_type, enabled=device_type == "cuda"):
            views, seg = mirror_tta_step(self.model.net, win_data, self.num_tta)
        if self.slotted():
            origins = [self.tile_origin(entry) for entry in unravel_slice]
            batch = {"tile_origin": list(zip(*origins)), "data": win_data}
            for t, pred in enumerate(views):
                self._ensembler.model_current = f"model0_t{t}"
                self._ensembler.process_batch(result=pred, batch=batch)
            if self.keeps_views:
                return torch.cat([seg, *[view["pred_seg"] for view in views]], dim=1)
            return seg
        tile_size = tuple(int(v) for v in win_data.shape[-3:])
        for pred in views:
            for i in range(win_data.shape[0]):
                boxes = pred["pred_boxes"][i].detach()
                scores = pred["pred_scores"][i].detach()
                labels = pred["pred_labels"][i].detach()
                origin = self.tile_origin(unravel_slice[i])
                weights = self.box_tile_weight(boxes, tile_size)
                boxes = self.offset_boxes(boxes, origin)
                self._box_acc.append(
                    {
                        "boxes": boxes,
                        "scores": scores,
                        "labels": labels,
                        "weights": weights,
                    }
                )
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

    def make_tta_ensembler(self, spatial, properties=None):
        """Build one upstream model slot per view, using every effective merge parameter."""
        import nndet.compat  # noqa: F401
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        parameters = BoxEnsemblerSelective.get_default_parameters()
        parameters.update(self.inference_params())
        if properties is None:
            properties = self.case_properties({"image": None})
        ensembler = BoxEnsemblerSelective(properties=dict(properties, shape=spatial), parameters=parameters)
        for t in range(len(self._tta_view_names())):
            ensembler.add_model(name=f"model0_t{t}", model_weight=1.0)
        return ensembler

    def _tta_view_names(self):
        from nndet.inference.transforms import get_tta_transforms

        return get_tta_transforms(self.num_tta, True)[0]

    def nndet_view_combos(self):
        """Flipped spatial axes of each ensembler slot, in nnDetection's get_tta_transforms order."""
        combos = [tuple(getattr(t, "dims", ())) for t in self._tta_view_names()]
        return combos

    def merge_tta_views(self, ensembler):
        """Per view: topk -> clip -> small boxes -> weighted NMS; then WBC across views
        (BoxEnsembler.process_model / process_ensemble)."""
        pred = ensembler.get_case_result(restore=False)
        return from_nndet(pred["pred_boxes"]), pred["pred_scores"], pred["pred_labels"].long()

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

    def slotted(self):
        """Boxes go to per-view ensembler slots: mirror TTA, or saved states (the stage's sweep reads them)."""
        return self.num_tta > 0 or self.save_states is not None or self.force_slots

    def run_swi(self, img, properties=None):
        """One scan: stitched seg and merged boxes; with kept views also every view's boxes (self._view_boxes,
        nnDetection order). The per-scan box state is dropped on return or failure (an out-of-memory retry starts
        clean)."""
        self._box_acc = []
        spatial = tuple(int(v) for v in img.shape[-3:])
        try:
            if self.slotted():
                if properties is None:
                    properties = self.case_properties({"image": img})
                self._ensembler = self.make_tta_ensembler(spatial, properties)
            if self.keeps_views:
                stitched_seg = self.inferer(inputs=img, network=self.swi_predictor, device=torch.device("cpu"))
            else:
                stitched_seg = self.inferer(inputs=img, network=self.swi_predictor)
            if self.slotted():
                if self.save_states is not None:
                    self.save_ensembler_state(self._ensembler)
                boxes, scores, labels = self.merge_tta_views(self._ensembler)
                if self.keeps_views:
                    self._view_boxes = []
                    for name in self._ensembler.model_results:
                        b, s, l, _ = self._ensembler.process_model(name)
                        self._view_boxes.append((from_nndet(b), s, l))
            else:
                boxes, scores, labels = self.merge_tile_boxes(self._box_acc, spatial)
            return stitched_seg, boxes, scores, labels
        finally:
            self._box_acc = []
            self._ensembler = None

    def detection_limit(self):
        return self.model.plan.get("detections_per_img")

    def predict_inner(self, batch):
        img = self.image_on_model_device(batch, next(self.model.net.parameters()).device)
        self.model.eval()
        slotted = self.slotted()
        if self.needs_swi(img) or slotted:
            vol = img.unsqueeze(0)
            seg, boxes, scores, labels = self.run_swi_fitting(vol, self.case_properties(batch) if slotted else None)
            limit = None if slotted else self.detection_limit()
            if limit is not None:
                keep = scores.argsort(descending=True)[:int(limit)]
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if self.keeps_views:
                # Slots stay in nnDetection order (the merge is order-sensitive on tied scores); the kept views are
                # handed over in fran's mirror_view_combos order.
                nndet = self.nndet_view_combos()
                seg, *view_segs = seg.chunk(len(nndet) + 1, dim=1)
                order = [nndet.index(combo) for combo in mirror_view_combos(self.mirror_axes)]
                batch[TTA_VIEWS_KEY] = torch.cat([view_segs[t] for t in order], dim=1)
                batch["pred_view_boxes"] = [self._view_boxes[t] for t in order]
            batch["stitched_seg"] = seg
            batch["merged_boxes"] = boxes
            batch["merged_scores"] = scores
            batch["merged_labels"] = labels
            return batch
        batch["raw_pred"] = self.forward_tile(img)
        return batch

    def run_swi_fitting(self, vol, properties):
        """`run_swi`, halving the tile batch on CUDA out of memory (kept for later cases) down to 1."""
        while True:
            try:
                return self.run_swi(vol, properties)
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
    """Whole-scan Retina U-Net with nnDetection tile settings and replayable view slots."""

    keys_preproc = RetinaUNetInferer.keys_preproc + ",Pad"
    target_metric = "mAP_IoU_0.10_0.50_0.05_MaxDet_100"

    def __init__(
        self, run_name, project_title=None, devices=(0,), safe_mode=False, save=False,
        params=None, ckpt=None, debug=False, bs=None, patch_overlap=None, mirror_views=None, mirror_axes=None,
        save_views=False,
        tile_score_thresh=None, tile_nms_thresh=None, topk_candidates=None,
        tile_min_box=None, detections_per_img=None, model_topk=None,
        model_iou=None, model_score_thresh=None, save_states=None, output=None, fit_merge_plan=True,
        merge_mode="whole-scan",
    ):
        """Use nnDetection tile defaults and eight views. The checkpoint supplies overlap and tile batch.
        fit_merge_plan=False with no matching plan merges with nnDetection's defaults (runs that save states for a sweep).
        merge_mode names the plan to load: 'whole-scan', or 'cascade' (fitted on localiser crops by the det3d cascade).
        mirror_views is the nnDetection view count
        for mirror_axes (0 = none, 1 = one identity slot, 4 = x and y, 8 = x, y and z); give one of the two."""
        if mirror_views not in (None, 0, 1, 4, 8):
            raise ValueError(f"mirror_views={mirror_views}, expected 0, 1, 4 or 8")
        if mirror_views is not None:
            if mirror_axes is not None:
                raise ValueError("Give mirror_views or mirror_axes, not both")
            mirror_axes = MIRROR_AXES_BY_TTA.get(mirror_views, ())
            self.force_slots = mirror_views == 1
        super().__init__(run_name, project_title=project_title, devices=devices, safe_mode=safe_mode,
                         save=save, params=params, ckpt=ckpt, debug=debug, bs=bs,
                         patch_overlap=patch_overlap, save_states=save_states, mirror_axes=mirror_axes,
                         save_views=save_views, output=output)
        self.source_checkpoint = Path(self.ckpt).resolve()
        self.fit_merge_plan = fit_merge_plan
        self.merge_mode = merge_mode
        given = dict(score_thresh=tile_score_thresh, nms_thresh=tile_nms_thresh, topk_candidates=topk_candidates,
                     remove_small_boxes=tile_min_box, detections_per_img=detections_per_img)
        self.tile_overrides = {k: v for k, v in given.items() if v is not None}
        given = dict(model_topk=model_topk, model_iou=model_iou, model_score_thresh=model_score_thresh)
        self.merge_overrides = {k: v for k, v in given.items() if v is not None}
        self.merge_settings = dict(self.merge_overrides)

    def create_preprocess_transforms(self):
        super().create_preprocess_transforms()
        self.Pad = SpatialPadd(keys=["image"], spatial_size=self.plan["patch_size"])
        self.preprocess_transforms_dict["Pad"] = self.Pad

    def setup(self):
        super().setup()
        self.merge_settings = dict(self.merge_overrides)
        _, record = self.matching_merge_plan(
            self.source_checkpoint, self.merge_mode, self.tile_settings, self.checkpoint_sha256
        )
        if record is None and self.fit_merge_plan:
            self.merge_plan_stage(self.merge_mode)
        if record is not None or self.fit_merge_plan:
            self.load_winners(self.merge_mode)
        self.merge_settings.update(self.merge_overrides)

    def detection_limit(self):
        return self.model.net.detections_per_img

    def inference_params(self):
        params = super().inference_params()
        params.update(self.merge_settings)
        return params

    @staticmethod
    def transform_box(box, centre_transform):
        """Transform all eight exclusive XYZXYZ voxel-edge corners between two grids."""
        from det3d.inference.post import _box_corners, apply_affine_row_points, box_from_corner_points

        corners = _box_corners(box).numpy() - 0.5
        points = apply_affine_row_points(corners, centre_transform) + 0.5
        return box_from_corner_points(points)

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

    @torch.inference_mode()
    def collect_states(self, cases, pred_dir, gt_dir, reference_dir, label_map, preprocess):
        """Save states and references, skipping cases with both files."""
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        done = set(BoxEnsemblerSelective.get_case_ids(pred_dir))
        previous = self.save_states
        self.save_states = pred_dir
        try:
            for case_id, path in tqdm(cases.items(), unit="scan"):
                if case_id in done and (Path(gt_dir) / f"{case_id}_boxes_gt.npz").is_file():
                    continue
                batch = self.prepare_case(case_id, path, preprocess)
                records = json.loads((Path(reference_dir) / f"{case_id}.json").read_text())["boxes"]
                self.write_ground_truth(case_id, records, self.case_properties(batch), label_map, gt_dir)
                self.predict_inner(batch)  # halves the tile batch on out of memory
        finally:
            self.save_states = previous
        self.check_cohort(cases, pred_dir, gt_dir)

    def merge_plan_stage(self, mode=None, case_ids=None):
        """Fit on the checkpoint's training input by default, optionally restricting the validation cohort."""
        if mode is None:
            training_mode = self.plan["mode"]
            modes = {"source": "whole-scan", "lbd": "cascade"}
            if training_mode not in modes:
                raise ValueError(f"Unsupported training mode {training_mode!r} for merge-plan fitting")
            mode = modes[training_mode]
        path = self.winners_path(mode)
        if path.is_file():
            _, record = self.matching_merge_plan(
                self.source_checkpoint, mode, self.tile_settings, self.checkpoint_sha256
            )
            if record is not None:
                return record
        stored_input = mode == "cascade"
        stage, cases, label_map = self.open_merge_stage(mode, stored_input=stored_input, case_ids=case_ids)
        super().setup()
        preprocess = self.preprocess_compose
        if stored_input:
            transforms = self.preprocess_transforms_dict.copy()
            transforms["Norm"] = NormaliseClipd.from_plan(
                keys=["image"], plan=self.plan, detection_params=self.dataset_params, stored_plan=self.plan
            )
            keys = f"{RetinaUNetInfererPT.keys_preproc},Pad"
            selected = self.tfms_from_dict(keys, transforms)
            preprocess = Compose(selected)
        images = {case_id: case["image"] for case_id, case in cases.items()}
        states = stage / "states"
        gt = stage / "gt"
        references = stage / "references"
        self.collect_states(images, states, gt, references, label_map, preprocess)
        record = self.sweep(images, states, gt, label_map, mode, DUSTING_THRESHOLD_MM)
        shutil.rmtree(stage)
        cprint(f"{self.run_name}: merge-plan stage {path.name} done, tile batch {self.inferer.sw_batch_size}, "
               f"{record['metric']}={record['score']:.4f}", color="cyan")
        return record

    def open_merge_stage(self, mode, stored_input=False, case_ids=None):
        """Open or resume the stage with this cohort's native reference boxes."""
        path = self.winners_path(mode)
        fold = self.dataset_params["fold"]
        plan = self.params["configs"]["plan_train"]
        try:
            cases = validation_cases(self.project, plan, fold, stored_input=stored_input, case_ids=case_ids)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"{self.run_name}: merge plan {path} missing and validation data for fold {fold} "
                                    "not on this host; ship it with the checkpoint") from error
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
    def checkpoint_sha256(self):
        return sha256(self.source_checkpoint)

    @staticmethod
    def merge_plan_path(ckpt, mode):
        """`<run>/checkpoints/inference_plans/<ckpt stem>_<mode>.json`; mode 'whole-scan' or 'cascade'."""
        if mode not in ("whole-scan", "cascade"):
            raise ValueError(f"mode={mode!r}, expected 'whole-scan' or 'cascade'")
        ckpt = Path(ckpt).resolve()
        return ckpt.parent / "inference_plans" / f"{ckpt.stem}_{mode}.json"

    @classmethod
    def matching_merge_plan(cls, ckpt, mode, tile_settings, digest=None):
        """Match fitted merge parameters to the checkpoint and tile filter. Mirror axes are not matched: one plan
        serves whatever mirroring inference chooses (the record keeps the axes it was fitted with)."""
        path = cls.merge_plan_path(ckpt, mode)
        # if not path.is_file():  #  THIS seems like a needless guard
        #     return path, None
        record = json.loads(path.read_text())
        if record["mode"] != mode or not record["parameters"] or record.get("tile_settings") != tile_settings:
            return path, None
        digest = sha256(ckpt) if digest is None else digest
        if record["checkpoint_sha256"] != digest:
            return path, None
        return path, record

    def winners_path(self, mode):
        return self.merge_plan_path(self.source_checkpoint, mode)

    def sweep(self, case_ids, pred_dir, gt_dir, label_map, mode="whole-scan", dusting_threshold=None):
        """Score the upstream sweep on the exact cohort. mode accepts 'whole-scan' or 'cascade';
        dusting_threshold (mm) of the references is recorded (None: references not built by the stage)."""
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective
        from nndet.inference.sweeper import BoxSweeper

        path = self.winners_path(mode)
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
        epoch = torch.load(self.source_checkpoint, map_location="cpu", weights_only=False)["epoch"]
        record = dict(checkpoint_sha256=self.checkpoint_sha256, mode=mode, epoch=epoch, mirror_axes=list(self.mirror_axes),
                      tile_settings=self.tile_settings,
                      det3d_commit=commit, case_ids=sorted(case_ids), case_count=len(case_ids),
                      label_map=label_map, reference_dusting_threshold_mm=dusting_threshold,
                      metric=self.target_metric, score=score,
                      parameters={k: v.__name__ if callable(v) else v for k, v in state.items()})
        path.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
            json.dump(record, temp, indent=2, allow_nan=False)
            temp.write("\n")
            temp.flush()
            os.fsync(temp.fileno())
        Path(temp.name).replace(path)
        return record

    def load_winners(self, mode="whole-scan"):
        """Apply scored winners to subsequent merges. mode accepts 'whole-scan' or 'cascade'."""
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        path, record = self.matching_merge_plan(
            self.source_checkpoint, mode, self.tile_settings, self.checkpoint_sha256
        )
        if record is None:
            raise ValueError(f"{path}: merge plan missing or stale for this checkpoint and tile filter")
        defaults, grid = BoxEnsemblerSelective.sweep_parameters()
        params = record["parameters"].copy()
        if params.keys() != defaults.keys():
            raise ValueError(f"{path}: parameters={sorted(params)}, expected {sorted(defaults)}")
        for key, value in defaults.items():
            if callable(value):
                choices = {fn.__name__: fn for fn in grid.get(key, [value])}
                if params[key] not in choices:
                    raise ValueError(f"{path}: {key}={params[key]!r}, expected {sorted(choices)}")
                params[key] = choices[params[key]]
        self.merge_settings.update(params)
        return record


class RetinaNetInferer(_DetInferer):
    arch_name = "RetinaNet"
    model_manager = RetinaNetManager
    keys_postproc = "Pack,SqL,InvPreBox"

    def resolve_mirror_axes(self, dataset_params):
        """MONAI's RetinaNet detector runs no mirror TTA, whatever the run's sheet saved."""
        return ()

    def setup(self):
        """The detector's own sliding window takes this inferer's overlap and tile batch."""
        if self.mirror_axes:
            raise ValueError(f"{self.run_name}: RetinaNet inference runs no mirror TTA, got mirror_axes {self.mirror_axes}")
        super().setup()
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
        self.bind_transforms(self.postprocess_transforms_dict)

    def predict_inner(self, batch):
        img = self.image_on_model_device(batch, next(self.model.parameters()).device)
        detector = self.model.detector
        detector.eval()
        val_input = img.contiguous()
        patch_size = self.model.val_patch_size
        use_inferer = val_input[0, ...].numel() >= int(torch.prod(torch.tensor(patch_size)))
        with torch.inference_mode():
            outputs = detector([val_input], use_inferer=use_inferer)
        batch["raw_pred"] = outputs[0]
        return batch


class RetinaUNetInfererPT(RetinaUNetInferer):
    """Pre-spaced LBD .pt crops; patch post includes save when save=True."""

    keys_preproc = "L,E,Norm,Dtype"
    stored_input = True
    keys_postproc = "Pack,SqL,Lab,W,Sav"

    def create_postprocess_transforms(self, preprocess_transform):
        from fran.transforms.inferencetransforms import MakeWritabled

        from det3d.inference.post import PackRetinaUNetPredsd, SaveDetOutputd, SegToLabeld

        self.postprocess_transforms_dict = {
            "Pack": PackRetinaUNetPredsd(),
            "SqL": SqueezeListofListsd(keys=["bounding_box"]),
            "Lab": SegToLabeld(),
            "W": MakeWritabled(keys=["pred"]),
            "Sav": SaveDetOutputd(
                output_dir=self.output_folder,
                run_w="",
                run_p=self.run_name,
                write_seg=True,
            ),
        }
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
        project_title=project_title,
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
        project_title=project_title,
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
        project_title=project_title,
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
