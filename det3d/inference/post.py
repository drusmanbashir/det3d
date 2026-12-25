from copy import deepcopy
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from det3d.geometry.nndet_boxes import from_nndet, to_nndet
from det3d.managers.data.collate import adjust_boxes_for_pad
from det3d.inference.lbd_pt import full_volume_bounding_box
from det3d.inference.markups import save_inference_markups
from det3d.utils.bbox_sidecar import save_inference_sidecar
from fran.transforms.inferencetransforms import TokenFolderLayout
from fran.transforms.inferencetransforms import MakeWritabled
from fran.inference.helpers import TTA_VIEWS_KEY
from fran.transforms.spatialtransforms import _ornt_current_to_original
from monai.apps.detection.transforms.dictionary import (
    AffineBoxToWorldCoordinated,
)
from monai.config import KeysCollection
from monai.data.meta_tensor import MetaTensor
from monai.data.utils import to_affine_nd
from monai.transforms.io.dictionary import SaveImaged
from monai.transforms.transform import MapTransform
from utilz.stringz import info_from_filename, strip_extension
from utilz.fileio import maybe_makedirs



def bbox_slice_starts(bounding_box):
    starts = []
    for sl in bounding_box[1:]:
        starts.append(int(sl.start) if isinstance(sl, slice) else int(sl))
    return starts


def encode_bounding_box(bounding_box):
    out = []
    for sl in bounding_box:
        if isinstance(sl, slice):
            out.append([int(sl.start), int(sl.stop)])
        elif isinstance(sl, (list, tuple)):
            out.append([int(v) for v in sl])
        else:
            out.append(int(sl))
    return out


def _box_corners(box):
    x1, y1, z1, x2, y2, z2 = (float(v) for v in box)
    return torch.tensor(
        [
            [x1, y1, z1],
            [x2, y1, z1],
            [x1, y2, z1],
            [x2, y2, z1],
            [x1, y1, z2],
            [x2, y1, z2],
            [x1, y2, z2],
            [x2, y2, z2],
        ],
        dtype=torch.float64,
    )


def _apply_ornt_points(pts, ornt, spatial_shape):
    """Flip + permute Nx3 exclusive box-edge points by a MONAI orientation."""
    sh = torch.tensor([float(v) for v in spatial_shape], dtype=torch.float64)
    coords = pts.clone()
    axes = [int(o[0]) for o in ornt]
    coords = coords[:, axes]
    sh = sh[axes]
    for i, flip in enumerate(ornt[:, 1]):
        if int(flip) == -1:
            coords[:, i] = sh[i] - coords[:, i]
    return coords


def _box_apply_ornt(boxes, ornt, spatial_shape):
    boxes = torch.as_tensor(boxes, dtype=torch.float64)
    if boxes.numel() == 0:
        return boxes.reshape(0, 6)
    if boxes.ndim == 1:
        boxes = boxes.unsqueeze(0)
    out = []
    for i in range(boxes.shape[0]):
        corners = _apply_ornt_points(_box_corners(boxes[i]), ornt, spatial_shape)
        lo = corners.min(dim=0).values
        hi = corners.max(dim=0).values
        out.append(torch.cat([lo, hi]))
    return torch.stack(out, 0).to(torch.float32)


def apply_affine_row_points(pts, mat):
    """#AI Apply 4x4 affine to Nx3 voxel points (row-vector convention)."""
    mat = to_affine_nd(3, mat)
    mat = np.asarray(mat, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    out = []
    for p in pts:
        ph = np.append(p, 1.0)
        out.append((ph @ mat.T)[:3])
    return np.stack(out, 0)


def apply_ornt_points_np(pts, ornt, shape):
    """#AI Flip + permute Nx3 exclusive box-edge points like _apply_ornt_points (MONAI orientation indices)."""
    sh = np.array(shape, dtype=np.float64)
    coords = np.asarray(pts, dtype=np.float64).copy()
    if coords.ndim == 1:
        coords = coords.reshape(1, 3)
    tr = np.asarray(ornt)
    axes = [int(o[0]) for o in tr]
    coords = coords[:, axes]
    sh = sh[axes]
    for i, flip in enumerate(tr[:, 1]):
        if int(flip) == -1:
            coords[:, i] = sh[i] - coords[:, i]
    return coords


def inverse_preprocess_points_from_ops(points, applied_operations, spatial_shape, affine):
    """Reverse padding, orientation and spacing on box corners using the image's transform trace."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    running_shape = tuple(int(v) for v in spatial_shape)
    running_affine = np.asarray(affine, dtype=np.float64)
    for op in reversed(applied_operations):
        if op["class"] == "SpatialPad":
            running_shape = tuple(int(v) for v in op["orig_size"])
            pad_before = np.asarray(op["extra_info"]["padded"])[1:, 0]
            pts = np.clip(pts - pad_before, 0, running_shape)
        elif op["class"] == "Orientation":
            orig_affine = op["extra_info"]["original_affine"]
            orig_affine = np.asarray(orig_affine, dtype=np.float64)
            src_o = nib.io_orientation(to_affine_nd(3, orig_affine))
            dst_o = nib.orientations.axcodes2ornt("RAS")
            inv_o = nib.orientations.ornt_transform(dst_o, src_o)
            pts = apply_ornt_points_np(pts, inv_o, running_shape)
            running_shape = tuple(int(v) for v in op["orig_size"])
            running_affine = orig_affine
        elif op["class"] == "SpatialResample":
            orig = np.array([float(v) for v in op["orig_size"]], dtype=np.float64)
            cur = np.array([float(v) for v in running_shape], dtype=np.float64)
            pts = pts * (orig / cur)
            running_shape = tuple(int(v) for v in op["orig_size"])
            running_affine = np.asarray(op["extra_info"]["src_affine"], dtype=np.float64)
    return pts


def box_from_corner_points(corners):
    lo = corners.min(axis=0)
    hi = corners.max(axis=0)
    return np.concatenate([lo, hi])


def transform_voxel_box(box, centre_transform):
    """Transform all eight exclusive XYZXYZ voxel-edge corners between two grids."""
    corners = _box_corners(box)
    corners = corners.numpy()
    centres = corners - 0.5
    points = apply_affine_row_points(centres, centre_transform)
    edges = points + 0.5
    bounds = box_from_corner_points(edges)
    return bounds


def inverse_preprocess_box(box, applied_operations, spatial_shape, affine):
    """#AI xyzxyz box: preproc crop voxels -> native crop voxels."""
    corners = inverse_preprocess_points_from_ops(
        _box_corners(box).numpy(), applied_operations, spatial_shape, affine
    )
    return box_from_corner_points(corners)


class PackRetinaNetPredsd(MapTransform):
    """Map MONAI RetinaNet detector outputs to pred_box/label/score."""

    def __init__(self, keys=("image",)):
        super().__init__(keys=keys)

    def __call__(self, data):
        d = dict(data)
        pred = d.pop("raw_pred")
        d["pred_box"] = pred["box"].detach()
        d["pred_label"] = pred["label"].detach()
        d["pred_score"] = pred["label_scores"].detach()
        return d


def view_box_keys(name):
    """Box, label and score keys of the kept mirror view `name` (fran mirror_view_name)."""
    return f"pred_box_view_{name}", f"pred_label_view_{name}", f"pred_score_view_{name}"


class PackRetinaUNetPredsd(MapTransform):
    """Map RetinaUNet predict_inner outputs to pred / pred_box / label / score; kept mirror views (view_names, fran
    order) to TTA_VIEWS_KEY (channel-first, the image's meta) and view_box_keys per view."""

    def __init__(self, keys=("image",), view_names=()):
        super().__init__(keys=keys)
        self.view_names = list(view_names)

    def _pack_seg(self, seg, image):
        """Channel-first seg scores on the image's meta; SegToLabeld makes labels after any inverse resampling."""
        seg = seg.detach()
        if seg.dim() == 5:
            seg = seg[0]
        meta = deepcopy(image.meta)
        return MetaTensor(seg.contiguous(), meta=meta)

    def __call__(self, data):
        from det3d.geometry.nndet_boxes import (
            from_nndet,
            nndet_pred_to_vis,
        )

        d = dict(data)
        image = d["image"][0, 0]
        if "raw_pred" in d:
            vis = nndet_pred_to_vis(d.pop("raw_pred"))
            d["pred_box"] = from_nndet(vis["bbox"].detach())
            d["pred_label"] = vis["label"].detach()
            d["pred_score"] = vis["label_scores"].detach()
            seg = vis["pred_seg"].detach()
            d["pred"] = self._pack_seg(seg, image)
            return d
        d["pred_box"] = d.pop("merged_boxes").detach()
        d["pred_label"] = d.pop("merged_labels").detach()
        d["pred_score"] = d.pop("merged_scores").detach()
        d["pred"] = self._pack_seg(d.pop("stitched_seg"), image)
        if TTA_VIEWS_KEY in d:
            views = d[TTA_VIEWS_KEY].detach()
            d[TTA_VIEWS_KEY] = MetaTensor(views[0] if views.dim() == 5 else views, meta=deepcopy(image.meta))
            for name, (boxes, scores, labels) in zip(self.view_names, d.pop("pred_view_boxes"), strict=True):
                box_key, label_key, score_key = view_box_keys(name)
                d[box_key], d[label_key], d[score_key] = boxes.detach(), labels.detach().long(), scores.detach()
        return d


class SegToLabeld(MapTransform):
    """Seg scores to a uint8 label channel (nnU-Net order: after score resampling). One channel: > 0; else argmax."""

    def __init__(self, keys=("pred",)):
        super().__init__(keys=keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            seg = d[key]
            if seg.shape[0] == 1:
                out = seg[0] > 0
            else:
                out = seg.argmax(dim=0)
            d[key] = MetaTensor(out.to(torch.uint8).unsqueeze(0), meta=deepcopy(seg.meta))
        return d


class InvPreprocessBoxd(MapTransform):
    """Restore XYZXYZ boxes to the native crop and discard boxes wholly in padding."""

    def __init__(
        self,
        box_key: str | list[str] = "pred_box",
        image_key: str = "image",
    ):
        super().__init__(keys=box_key)
        self.image_key = image_key

    def __call__(self, data):
        d = dict(data)
        image = d[self.image_key]
        if image.dim() == 5:
            image = image[0, 0]
        image = image.detach().cpu()
        spatial_shape = tuple(int(v) for v in image.shape[-3:])
        affine = image.affine.numpy()
        ops = image.applied_operations
        padded = any(op["class"] == "SpatialPad" for op in ops)
        full_scan = "full_meta" in d
        if full_scan:
            native = d["full_meta"]
            to_native = np.linalg.solve(native["original_affine"], affine)
            native_shape = np.tile(native["spatial_shape"], 2)
        for key in self.key_iterator(d):
            boxes = torch.as_tensor(d[key], dtype=torch.float32).detach().cpu()
            if boxes.numel() == 0:
                d[key] = boxes.reshape(0, 6)
                continue
            if boxes.ndim == 1:
                boxes = boxes.unsqueeze(0)
            if full_scan:
                out = [transform_voxel_box(box, to_native) for box in boxes]
                out = np.clip(out, 0, native_shape)
            else:
                out = [inverse_preprocess_box(box.numpy(), ops, spatial_shape, affine) for box in boxes]
            stacked = np.stack(out, 0)
            restored = torch.tensor(stacked, dtype=torch.float32)
            if full_scan or padded:
                keep = (restored[:, 3:] > restored[:, :3]).all(dim=1)
                restored = restored[keep]
                for field in ("label", "score"):
                    companion = key.replace("box", field, 1)
                    if companion != key and companion in d:
                        values = d[companion]
                        d[companion] = values[keep.to(values.device)]
            d[key] = restored
        return d


class Offd(MapTransform):
    """Shift pred_box from crop voxels to full-volume voxels (xyzxyz)."""

    def __init__(
        self,
        box_keys: KeysCollection,
        bbox_key: str = "bounding_box",
    ):
        super().__init__(box_keys)
        self.bbox_key = bbox_key

    def __call__(self, data):
        d = dict(data)
        offsets = bbox_slice_starts(d[self.bbox_key])
        for key in self.key_iterator(d):
            d[key] = adjust_boxes_for_pad(
                torch.as_tensor(d[key], dtype=torch.float32), offsets
            )
        return d


class BoxRd(MapTransform):
    """Apply RestoreOriginalOrientationd-equivalent transform to xyzxyz boxes."""

    def __init__(
        self,
        box_key: str | list[str] = "pred_box",
        full_meta_key: str = "full_meta",
    ):
        super().__init__(keys=box_key)
        self.full_meta_key = full_meta_key

    def __call__(self, data):
        d = dict(data)
        meta = deepcopy(d[self.full_meta_key])
        ornt = _ornt_current_to_original(meta)
        spatial_shape = tuple(int(v) for v in meta["spatial_shape"])
        for key in self.key_iterator(d):
            d[key] = _box_apply_ornt(d[key], ornt, spatial_shape)
        return d


def det_output_paths(output_dir, source_image, makedirs=False):
    """#AI FRAN TokenFolderLayout: {run}/{proj_title}/{case}.ext; makedirs for the saver only (lookups create nothing)."""
    layout = TokenFolderLayout(data_root_dir=Path(output_dir), extension=".nii.gz", makedirs=makedirs)
    nii = Path(layout.filename(source_image))
    stem = strip_extension(Path(str(source_image)).name)
    out_json = nii.parent / f"{stem}.json"
    out_mrk = nii.parent / f"{stem}.mrk.json"
    return layout, out_json, out_mrk


class SaveDetOutputd(MapTransform):
    """Write pred seg NIfTI + detection sidecar (all scores; world from pred.meta)."""

    def __init__(
        self,
        output_dir: str | Path,
        run_w: str,
        run_p: str,
        write_seg: bool = True,
        seg_key: str = "pred",
        box_key: str = "pred_box",
        label_key: str = "pred_label",
        score_key: str = "pred_score",
        view_names=(),
        score_min: float = 0.5,
        full_scan: bool = False,
    ):
        """view_names: kept mirror views (fran order); each gets `<case>_view_<name>.json` and `.mrk.json` beside the
        merged sidecar, from its view_box_keys."""
        super().__init__(keys=[seg_key] if write_seg else [box_key])
        self.view_names = list(view_names)
        self.score_min = score_min  # merged .mrk.json only; the sidecar keeps every detection
        self.output_dir = Path(output_dir)
        self.run_w = run_w
        self.run_p = run_p
        self.write_seg = write_seg
        self.full_scan = full_scan
        self.seg_key = seg_key
        self.box_key = box_key
        self.label_key = label_key
        self.score_key = score_key

    @staticmethod
    def box_path(folder, image):
        _, path, _ = det_output_paths(folder, image)
        return path

    @staticmethod
    def collect(item):
        keys = ("pred_box", "pred_score", "pred_label")
        result = {key: item[key].cpu() for key in keys}
        result["full_meta"] = item["full_meta"]
        return result

    @staticmethod
    def fuse(image, members):
        """Cluster image-space boxes once per scan. The unused tile overlap map needs only its shape."""
        import nndet.compat  # noqa: F401
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        params = BoxEnsemblerSelective.get_default_parameters()
        meta = members[0]["full_meta"]
        shape = meta["spatial_shape"]
        properties = {"shape": shape}
        with torch.device("meta"):
            merger = BoxEnsemblerSelective(properties, params)
            grid = torch.empty(shape)
        boxes = [to_nndet(member["pred_box"]) for member in members]
        scores = [member["pred_score"] for member in members]
        labels = [member["pred_label"] for member in members]
        weights = [torch.ones_like(score) for score in scores]
        fused, scores, labels = merger.process_ensemble(boxes, scores, labels, weights)
        boxes = from_nndet(fused)
        labels = labels.long()
        bbox = full_volume_bounding_box(grid)
        result = dict(source_image=image, full_meta=meta, bounding_box=bbox,
                      pred_box=boxes, pred_score=scores, pred_label=labels)
        return result

    def __call__(self, data):
        d = dict(data)
        maybe_makedirs(self.output_dir)
        source_image = d["source_image"]
        fname = Path(str(source_image))
        case_id = info_from_filename(fname.name, full_caseid=True)["case_id"]
        layout, out_json, out_mrk = det_output_paths(self.output_dir, source_image, makedirs=True)
        meta = d[self.seg_key].meta if self.write_seg else deepcopy(d["full_meta"])
        if not self.write_seg:
            meta["affine"] = torch.as_tensor(meta["original_affine"]).clone()
        spacing = [float(v) for v in meta["spacing"]]
        affine = torch.as_tensor(meta["affine"]).cpu().tolist()
        lbd_bbox = encode_bounding_box(d["bounding_box"])

        ref_key = self.seg_key if self.write_seg else "_world_ref"
        ref_tensor = d[self.seg_key] if self.write_seg else MetaTensor(
            torch.zeros(1, 1, 1, 1), meta=meta
        )

        def write(box_key, label_key, score_key, out_json, out_mrk, score_min=0.0):
            boxes_voxel = torch.as_tensor(d[box_key], dtype=torch.float32)
            if self.full_scan:
                bounds = []
                for box in boxes_voxel:
                    corners = _box_corners(box)
                    points = apply_affine_row_points(corners, meta["affine"])
                    box_world = box_from_corner_points(points)
                    bounds.append(box_world)
                bounds = np.asarray(bounds, dtype=np.float32)
                boxes_world = bounds.reshape(-1, 6)
            else:
                converter = AffineBoxToWorldCoordinated(
                    box_keys=["boxes"], box_ref_image_keys=ref_key, affine_lps_to_ras=False,
                )
                original = boxes_voxel.clone()
                world_batch = converter({ref_key: ref_tensor, "boxes": original})
                boxes_world = world_batch["boxes"]
            sidecar = save_inference_sidecar(
                Path(out_json),
                source_image=str(source_image),
                case_id=case_id,
                lbd_bounding_box=lbd_bbox,
                localiser_run=self.run_w,
                det_run=self.run_p,
                spacing=spacing,
                affine=affine,
                boxes_voxel=boxes_voxel,
                boxes_world=boxes_world,
                labels=torch.as_tensor(d[label_key]),
                scores=torch.as_tensor(d[score_key]),
                boxes_pre_tfm=None,
            )
            save_inference_markups(out_mrk, sidecar, score_min)

        write(self.box_key, self.label_key, self.score_key, out_json, out_mrk, self.score_min)
        d["sidecar_path"] = str(out_json)
        d["markups_path"] = str(out_mrk)
        for name in self.view_names:
            stem = Path(out_json).name.removesuffix(".json")
            folder = Path(out_json).parent
            write(*view_box_keys(name), folder / f"{stem}_view_{name}.json", folder / f"{stem}_view_{name}.mrk.json")

        if self.write_seg:
            seg_batch = MakeWritabled(keys=[self.seg_key])({self.seg_key: d[self.seg_key]})
            seg_batch = SaveImaged(
                keys=[self.seg_key],
                output_dir=self.output_dir,
                separate_folder=False,
                output_dtype=torch.uint8,
                output_postfix="",
                resample=False,
                folder_layout=layout,
            )(seg_batch)
            d[self.seg_key] = seg_batch[self.seg_key]
            d["pred_seg_nii"] = str(d[self.seg_key].meta["filename_or_obj"])
        return d
