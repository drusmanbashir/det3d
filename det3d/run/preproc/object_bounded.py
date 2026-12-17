#!/usr/bin/env python3
import argparse

from det3d.configs.parser import ConfigMakerDet
from det3d.preprocessing.object_bounded import (
    ObjectBoundedDataGenerator,
    resolve_input_folder,
)
from fran.configs.helpers import parse_plan_id, intensity_values
from fran.managers import Project
from fran.preprocessing.plan_intensity import plan_intensity_properties


def main():
    """Generate object-bounded patches for the project, plan, and optional case selection."""
    parser = argparse.ArgumentParser(
        description="Object-bounded detection preprocessing to images/lms/bboxes *_bboxN.json"
    )
    parser.add_argument("--project", required=True, dest="project_title")
    parser.add_argument("--plan", required=True, type=parse_plan_id)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--num-processes", type=int,
        default=ConfigMakerDet.fixed()["PREPROCESSING_DRIVER_NUM_PROCESSES"],
    )
    parser.add_argument("--case-ids", default="", help="comma-separated case filter for smoke")
    parser.add_argument("--input-folder", default="", help="optional input data folder override")
    args = parser.parse_args()

    project = Project(project_title=args.project_title)
    config_maker = ConfigMakerDet(project)
    config_maker.setup(args.plan)
    plan = config_maker.configs["plan_train"]
    if intensity_values(plan, bounds_only=not plan.get("preprocessing_clip_center")) is None:
        plan["intensity_properties"], _ = plan_intensity_properties(project, plan)
    input_folder = resolve_input_folder(
        project,
        plan,
        input_folder=args.input_folder or None,
    )

    generator = ObjectBoundedDataGenerator(
        project=project,
        plan=plan,
        data_folder=input_folder,
    )
    generator.setup(debug=args.debug, mean_std_mode="dataset")
    if args.case_ids.strip():
        case_ids = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        generator.df = generator.df[generator.df["case_id"].isin(case_ids)].reset_index(
            drop=True
        )
    generator.run(overwrite=args.overwrite, num_processes=args.num_processes)


if __name__ == "__main__":
    main()
