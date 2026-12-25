#!/usr/bin/env python3
"""Standalone file-input RetinaNet/RetinaUNet cascade or pre-cropped LBD inference.
Cascade input requires --run-w: stock TotalSegmentator is not integrated;
LBD input needs no localiser. Helpers live in _infer_common.py; the cascade
classes are also used by fran/run/inference/infer.py.
"""
import argparse
from dataclasses import replace
from pathlib import Path

from fran.inference.helpers import parse_member
from fran.run.inference.infer import build_inferer, det_cascade_inferer_cls, resolve_inference_spec
from det3d.inference.lbd import DetLBDRunner

from det3d.run.inference._infer_common import (
    default_run_w,
    resolve_input_images,
    resolve_localiser_labels,
)


def resolve_lbd_pt_paths(lbd_folder, case_ids=None):
    folder = Path(lbd_folder)
    if case_ids is not None:
        return [folder / f"{case_id}.pt" for case_id in case_ids]
    return sorted(folder.glob("*.pt"))


def member_spec(run, args):
    spec = resolve_inference_spec(run=run, localiser=args.run_w)
    if spec.localiser and (args.localiser_labels or args.lung_localiser):
        labels = resolve_localiser_labels(args)
        localiser = spec.localiser._replace(labels=labels)
        spec = replace(spec, localiser=localiser)
    return spec


def main(args):
    if len(args.run_p) > 1:
        specs = [member_spec(run, args) for run in args.run_p]
        input_images = resolve_input_images(args.folder, args.dataset)
        inferer = build_inferer(
            specs, args.gpus, args.output, safe_mode=args.safe_mode, save=args.save,
            patch_overlap=args.patch_overlap, save_localiser=False, debug=args.debug,
        )
        inferer.run(input_images, overwrite=args.overwrite, chunksize=args.chunksize)
        return

    args.run_p, = args.run_p
    if args.lbd_folder is not None:
        pt_paths = resolve_lbd_pt_paths(args.lbd_folder, args.case_ids)
        runner = DetLBDRunner(
            run_p=args.run_p,
            devices=args.gpus,
            patch_overlap=args.patch_overlap,
            safe_mode=args.safe_mode,
            debug=args.debug,
            pred_run_p=args.pred_run_p,
            save=args.save,
        )
        runner.run(pt_paths, overwrite=args.overwrite, chunksize=args.chunksize)
        return

    cls = det_cascade_inferer_cls(args.run_p)
    localiser_labels = resolve_localiser_labels(args)
    run_w = args.run_w if args.run_w is not None else default_run_w(args.run_p)
    input_images = resolve_input_images(args.folder, args.dataset)
    inferer = cls(
        run_w=run_w,
        run_p=args.run_p,
        localiser_labels=localiser_labels,
        output=args.output,
        devices=args.gpus,
        patch_overlap=args.patch_overlap,
        save=args.save,
        save_localiser=False,
        debug=args.debug,
    )
    inferer.run(input_images, overwrite=args.overwrite, chunksize=args.chunksize)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cascade detection inference: TotalSeg localiser + RetinaNet or RetinaUNet on localiser crop."
    )
    parser.add_argument("--run-p", required=True, type=parse_member, nargs="+", metavar="MEMBER",
                        help="Space-separated members, each a run, RUN@CKPTSTEM or comma-separated folds.")
    parser.add_argument("--run-w", default=None, help="FRAN or NVSEG-* localiser run id.")
    parser.add_argument(
        "--localiser-labels",
        nargs="+",
        default=None,
        help="Localiser label ids for fg bbox; default: the run's organ, or lung with --lung-localiser.",
    )
    parser.add_argument(
        "--lung-localiser",
        action="store_true",
        help="Use lung TotalSeg labels for run-w (same as LIDC / chest runs).",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--folder", nargs="+")
    source.add_argument("--dataset", nargs="+")
    source.add_argument(
        "--lbd-folder",
        help="Single member only. Pre-cropped LBD .pt folder; runs RetinaUNetInfererPT directly (no localiser).",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Optional case stems with --lbd-folder (default: all *.pt).",
    )
    parser.add_argument(
        "--pred-run-p",
        default=None,
        help="Predictions subfolder (default: {run-p}-lbd with --lbd-folder).",
    )
    parser.add_argument("--output", type=Path, default=None,
                        help="Cascade input: final predictions folder; stage intermediates go under <output>/_stages/.")
    parser.add_argument("--gpus", nargs="+", type=int, default=[1])
    parser.add_argument("--chunksize", type=int, default=4)
    parser.add_argument("--patch-overlap", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--safe-mode", action="store_true")
    parser.add_argument("--save", action="store_true", default=True)
    parser.add_argument("--no-save", dest="save", action="store_false")
    args = parser.parse_known_args()[0]
    main(args)
