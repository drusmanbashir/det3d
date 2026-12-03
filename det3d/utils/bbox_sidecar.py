import json
from ast import literal_eval
from pathlib import Path

import pandas as pd
import torch
from fran.utils.bbox_sidecar import (
    bbox_sidecar_path,
    extended_bbox_df_column,
    load_nbrhood_sidecar,
    nbrhood_df_to_detection_records,
    save_nbrhood_sidecar,
)
from utilz.fileio import save_json


NBRHOOD_SIDECAR_EXT = ".csv"
DETECTION_JSON_EXT = ".json"


def _box_to_list(box):
    return [float(x) for x in torch.as_tensor(box).reshape(-1).tolist()]


def _box_to_int_list(box):
    return [int(x) for x in torch.as_tensor(box).reshape(-1).tolist()]


def _label_to_int(label):
    return int(torch.as_tensor(label).reshape(-1)[0].item())


def save_detection_sidecar(out_fn, boxes, labels, ignore_labels=None, instances: dict = None):
    if not isinstance(boxes, list):
        boxes = [boxes]
    if not isinstance(labels, list):
        labels = [labels]
    labels = [_label_to_int(label) for label in labels]
    labels_unique = set(labels)
    boxes = [_box_to_list(box) for box in boxes]
    if not instances:
        instances = {str(x): x for x in labels_unique}
    payload = {
        "bbox": boxes,
        "label": labels,
        "instances": instances,
    }
    if ignore_labels is not None:
        payload["ignore_labels"] = [int(x) for x in ignore_labels]
    save_json(payload, out_fn)


def valid_detection_box(box):
    b = torch.as_tensor(box).flatten()
    if b.numel() != 6:
        return False
    if (b[3:] < 1).any():
        return False
    return True


def sidecar_bbox_empty(bbox_fn):
    path = Path(bbox_fn)
    if path.suffix == ".csv":
        df = load_nbrhood_sidecar(path)
        if df.empty:
            return True
        boxes, _labels, _instances = nbrhood_df_to_detection_records(df)
        if len(boxes) == 0:
            return True
        for box in boxes:
            if valid_detection_box(box):
                return False
        return True
    boxes, _labels, _instances = load_detection_sidecar(bbox_fn)
    if len(boxes) == 0:
        return True
    for box in boxes:
        if valid_detection_box(box):
            return False
    return True


def load_detection_sidecar(bbox_fn):
    path = Path(bbox_fn)
    if path.suffix == ".csv":
        return nbrhood_df_to_detection_records(load_nbrhood_sidecar(path))
    sidecar = json.loads(path.read_text())
    boxes = sidecar["bbox"]
    labels = sidecar["label"]
    valid_boxes = []
    valid_labels = []
    for box, label in zip(boxes, labels):
        valid_boxes.append(torch.tensor(box, dtype=torch.float32))
        valid_labels.append(torch.tensor(int(label), dtype=torch.long))
    instances = {str(k): int(v) for k, v in sidecar["instances"].items()}
    return valid_boxes, valid_labels, instances


def _boxes_to_list(boxes):
    box_t = torch.as_tensor(boxes, dtype=torch.float32)
    if box_t.numel() == 0:
        return []
    if box_t.ndim == 1:
        box_t = box_t.unsqueeze(0)
    return [_box_to_list(box_t[i]) for i in range(box_t.shape[0])]


def _labels_to_list(labels):
    label_t = torch.as_tensor(labels)
    if label_t.numel() == 0:
        return []
    return [int(v) for v in label_t.reshape(-1).tolist()]


def _scores_to_list(scores):
    score_t = torch.as_tensor(scores, dtype=torch.float32)
    if score_t.numel() == 0:
        return []
    return [float(v) for v in score_t.reshape(-1).tolist()]


def save_inference_sidecar(
    out_fn,
    source_image,
    case_id,
    lbd_bounding_box,
    localiser_run,
    det_run,
    spacing,
    affine,
    boxes_voxel,
    boxes_world,
    labels,
    scores,
    boxes_pre_tfm=None,
):
    voxel_list = _boxes_to_list(boxes_voxel)
    world_list = _boxes_to_list(boxes_world)
    pre_tfm_list = _boxes_to_list(boxes_pre_tfm) if boxes_pre_tfm is not None else []
    label_list = _labels_to_list(labels)
    score_list = _scores_to_list(scores)
    predictions = []
    n = max(len(voxel_list), len(world_list), len(label_list), len(score_list))
    for idx in range(n):
        predictions.append(
            {
                "bbox_voxel_full": voxel_list[idx] if idx < len(voxel_list) else [],
                "bbox_world": world_list[idx] if idx < len(world_list) else [],
                "bbox_pre_tfm": pre_tfm_list[idx] if idx < len(pre_tfm_list) else [],
                "label": label_list[idx] if idx < len(label_list) else 0,
                "score": score_list[idx] if idx < len(score_list) else 0.0,
            }
        )
    payload = {
        "source_image": str(source_image),
        "case_id": case_id,
        "lbd_bounding_box": lbd_bounding_box,
        "localiser_run": localiser_run,
        "det_run": det_run,
        "spacing": spacing,
        "affine": affine,
        "predictions": predictions,
    }
    save_json(payload, out_fn)
    return payload


def load_inference_sidecar(sidecar_fn):
    path = Path(sidecar_fn)
    return json.loads(path.read_text())


class SidecarBoxFilter:
    """Filter saved detections by confidence, optional per-class 3D NMS and top-k."""

    def __init__(self, score_min: float = 0.0, top_k: int | None = None, nms_iou: float | None = None):
        self.score_min = score_min
        self.top_k = top_k
        self.nms_iou = nms_iou

    def __call__(self, sidecar):
        predictions = [pred for pred in sidecar["predictions"] if pred["score"] >= self.score_min]
        if self.nms_iou is not None and predictions:
            from monai.data.box_utils import batched_nms

            boxes = torch.as_tensor([pred["bbox_voxel_full"] for pred in predictions], dtype=torch.float32)
            scores = torch.as_tensor([pred["score"] for pred in predictions], dtype=torch.float32)
            labels = torch.as_tensor([pred["label"] for pred in predictions], dtype=torch.long)
            keep = batched_nms(boxes, scores, labels, self.nms_iou)
            predictions = [predictions[index] for index in keep.tolist()]
        if self.top_k is not None:
            predictions = sorted(predictions, key=lambda pred: pred["score"], reverse=True)[:self.top_k]
        filtered = {**sidecar, "predictions": predictions}
        return filtered

    def filter_file(self, path):
        filtered = self(load_inference_sidecar(path))
        return filtered


# %%
# %%
#SECTION:-------------------- setup--------------------------------------------------------------------------------------
if __name__ == "__main__":
    from pathlib import Path

    from det3d.utils.bbox_sidecar import SidecarBoxFilter

    pred_file = Path("/s/fran_storage/predictions/lidc/LIDC-PANGS/litq/litq_pt4_20191029_CAP1p5mm.json")  # Or the matching .nii.gz.
    sidecar_path = pred_file
    if pred_file.name.endswith(".nii.gz"):
        sidecar_path = pred_file.with_name(pred_file.name.removesuffix(".nii.gz") + ".json")

    box_filter = SidecarBoxFilter(score_min=0.0, top_k=50)
    filtered_sidecar = box_filter.filter_file(sidecar_path)
    best_preds = filtered_sidecar["predictions"]
    print(f"{sidecar_path.name}: kept {len(best_preds)} boxes")
# %%
