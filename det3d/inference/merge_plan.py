"""Validation-fold inputs of the det3d merge-plan stage: case ids from the project's fold database, images and
label maps from the host's dataset registry, reference boxes from those label maps."""

from pathlib import Path

import SimpleITK as sitk
from fran.configs.remapping import parse_excel_datasources, parse_nested_remapping
from fran.data.dataregistry import DS
from label_analysis.geometry_itk import LabelMapGeometryITK

from det3d.geometry.lmg import voxel_start_size_to_xyzxyz

DUSTING_THRESHOLD_MM = 1.0  # label_analysis dust: PCA major axis below it is removed, flat blobs kept


def validation_cases(project, plan, fold):
    """{case_id: {image, lm, remapping}} for the validation ids of `fold` over the plan's datasources
    (`Project.get_train_val_case_ids`, unfiltered). Raises FileNotFoundError naming what this host lacks."""
    if not project.db.is_file():
        raise FileNotFoundError(f"fold database {project.db}")
    datasources = parse_excel_datasources(plan["datasources"])
    remappings = parse_nested_remapping(plan, "remapping_source", as_dict=True) or [None] * len(datasources)
    remapping = dict(zip(datasources, remappings))
    _, case_ids = project.get_train_val_case_ids(fold, datasources)
    rows = project.df.set_index("case_id").loc[case_ids]
    cases = {}
    for case_id, row in rows.iterrows():
        folder = DS[row["ds"]].folder
        cases[case_id] = dict(image=folder / "images" / Path(row["image"]).name,
                              lm=folder / "lms" / Path(row["lm"]).name, remapping=remapping[row["ds"]] or {})
    missing = [str(p) for case in cases.values() for p in (case["image"], case["lm"]) if not p.is_file()]
    if not cases or missing:
        raise FileNotFoundError(f"fold {fold}: {len(cases)} cases, missing files {missing[:5]}")
    return cases


def reference_records(lm_path, remapping, fg_labels, dusting_threshold=DUSTING_THRESHOLD_MM):
    """Native voxel-edge XYZXYZ box and label of every connected component of each label in `fg_labels`, after
    `remapping` (labels it does not name keep their value) and label_analysis dust at `dusting_threshold` mm."""
    lm = sitk.ReadImage(str(lm_path))
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(lm, sitk.sitkUInt16))
    change = {}
    for label in stats.GetLabels():
        target = remapping.get(label, label)
        change[label] = target if target in fg_labels else 0
    lm = sitk.Cast(sitk.ChangeLabel(lm, changeMap=change), sitk.sitkUInt8)
    if not any(change.values()):
        return []
    geometry = LabelMapGeometryITK(lm, compute_feret=False)
    geometry.dust(dusting_threshold)
    records = [dict(bbox_xyzxyz=voxel_start_size_to_xyzxyz(row.bbox), label=int(row.label_org))
               for row in geometry.nbrhoods.itertuples()]
    return records
