#!/usr/bin/env python3
"""Batch-convert inference box sidecars to one Slicer ROI Box `.mrk.json` per case (Slicer template).

Two sidecar forms: the inference sidecar dict (`case_id`, `source_image`, `predictions`), and the plain box list
(`[{bbox_xyzxyz, label, score}, ...]`, voxel-edge boxes of the case image) written by the nnDetection full-scan and
the SDE lung cascade; a list needs `--images` (folder holding `<case>.nii.gz`), which also replaces a dict's moved `source_image`. Other JSON files are skipped."""
import argparse
import json
from pathlib import Path

from det3d.inference.markups import save_inference_markups
from det3d.inference.visualize import list_sidecar_files
from fran.inference.helpers import infer_project, load_params
from fran.trainers import pinned_checkpoint


def predictions_dir(args):
    if args.dir is not None:
        return Path(args.dir)
    params = load_params(pinned_checkpoint(args.run_p))
    project = infer_project(params)
    return project.predictions_folder / args.run_p


def as_sidecar(sidecar_fn, images):
    """The sidecar dict for `sidecar_fn`, or None when the file holds no boxes."""
    data = json.loads(sidecar_fn.read_text())
    if isinstance(data, dict) and "predictions" in data:
        if images is not None and not Path(data["source_image"]).is_file():
            data["source_image"] = str(Path(images) / f"{data['case_id']}.nii.gz")
        return data
    if not (isinstance(data, list) and all(isinstance(r, dict) and "bbox_xyzxyz" in r for r in data)):
        return None
    if images is None:
        raise SystemExit(f"{sidecar_fn}: a box-list sidecar needs --images")
    # A per-view sidecar `<case>_<view>.json` belongs to image `<case>.nii.gz`: drop trailing `_` parts until found.
    case_id = sidecar_fn.stem
    while not (Path(images) / f"{case_id}.nii.gz").is_file():
        if "_" not in case_id:
            raise SystemExit(f"{sidecar_fn}: no image <case>.nii.gz under {images}")
        case_id = case_id.rsplit("_", 1)[0]
    image = Path(images) / f"{case_id}.nii.gz"
    predictions = [{"bbox_voxel_full": r["bbox_xyzxyz"], "label": r["label"], "score": r["score"]} for r in data]
    return {"case_id": case_id, "source_image": str(image), "predictions": predictions}


def main(args):
    pred_dir = predictions_dir(args)
    written = skipped = 0
    for sidecar_fn in list_sidecar_files(pred_dir):
        out_fn = sidecar_fn.with_suffix(".mrk.json")
        if out_fn.exists() and not args.overwrite:
            continue
        sidecar = as_sidecar(sidecar_fn, args.images)
        if sidecar is None:
            skipped += 1
            continue
        save_inference_markups(out_fn, sidecar, score_min=args.score_min)
        written += 1
    print(f"MRK_DONE {pred_dir} written={written} skipped_non_box={skipped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Write Slicer ROI Box markups from inference sidecar JSON."
    )
    parser.add_argument("--dir", default=None, help="Predictions folder with sidecar JSON.")
    parser.add_argument("--run-p", default=None, help="Run id under project predictions folder.")
    parser.add_argument("--images", default=None, help="Folder of <case>.nii.gz images, for box-list sidecars.")
    parser.add_argument("--project", default="lidca")
    parser.add_argument("--score-min", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.dir is None and args.run_p is None:
        raise SystemExit("Pass --dir or --run-p")
    main(args)
