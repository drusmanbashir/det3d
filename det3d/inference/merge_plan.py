"""Validation-fold inputs and reference boxes for the det3d merge-plan stage."""

from hashlib import sha256
from pathlib import Path

import SimpleITK as sitk
from fran.configs.remapping import parse_excel_datasources, parse_nested_remapping
from fran.data.dataregistry import DS
from fran.utils.folder_names import FolderNames
from label_analysis.geometry_itk import LabelMapGeometryITK
from utilz.itk_sitk import monai_to_sitk_image
from utilz.listify import listify

from det3d.geometry.lmg import voxel_start_size_to_xyzxyz

DUSTING_THRESHOLD_MM = 1.0  # label_analysis dust: PCA major axis below it is removed, flat blobs kept


def merge_plan_identity(ckpts, mode, digests):
    """Store the plan beside the alphabetically first run. Keep single-checkpoint plan names."""
    if mode not in ("whole-scan", "cascade"):
        raise ValueError(f"mode={mode!r}, expected 'whole-scan' or 'cascade'")
    ckpt = min(ckpts, key=lambda path: path.parents[1].name)
    members = sorted(digests)
    if len(members) == 1:
        ckpt = ckpt.resolve()
        stem = ckpt.stem
        digest = members[0]
    else:
        joined = "".join(members)
        data = joined.encode()
        checksum = sha256(data)
        digest = checksum.hexdigest()
        stem = f"ensemble_{digest[:12]}"
    path = ckpt.parent / "inference_plans" / f"{stem}_{mode}.json"
    return path, digest


def validation_cases(project, plan, fold, stored_input=False, case_ids=None):
    """Resolve validation-fold files, optionally for a subset of case IDs."""
    if not project.db.is_file():
        raise FileNotFoundError(f"fold database {project.db}")
    datasources = parse_excel_datasources(plan["datasources"])
    owners = {}
    folds = listify(fold)
    for index, number in enumerate(folds):
        _, ids = project.get_train_val_case_ids(number, datasources)
        owners.update(dict.fromkeys(ids, index))
    validation_ids = list(owners)
    if case_ids is not None:
        requested_ids = list(case_ids)
        unknown_ids = set(requested_ids)
        unknown_ids.difference_update(validation_ids)
        if unknown_ids:
            unknown = sorted(unknown_ids)
            raise ValueError(f"case IDs outside validation fold {fold}: {unknown}")
        validation_ids = requested_ids
    if stored_input:
        names = FolderNames(project, plan)
        folder = names.lbd_folder
        images = folder / "images"
        lms = folder / "lms"
        cases = {}
        for case_id in validation_ids:
            image = images / f"{case_id}.pt"
            lm = lms / f"{case_id}.pt"
            cases[case_id] = dict(image=image, lm=lm, remapping={})
    else:
        cases = source_cases(project, plan, datasources, validation_ids)
    for case_id, case in cases.items():
        case["member"] = owners[case_id]
    missing = [str(p) for case in cases.values() for p in (case["image"], case["lm"]) if not p.is_file()]
    if not cases or missing:
        raise FileNotFoundError(f"fold {fold}: {len(cases)} cases, missing files {missing[:5]}")
    return cases


def source_cases(project, plan, datasources, case_ids):
    unmapped = [None] * len(datasources)
    source = parse_nested_remapping(plan, "remapping_source", as_dict=True)
    bounded = parse_nested_remapping(plan, "remapping_lbd_rbd", as_dict=True)
    source = source or unmapped
    bounded = bounded or unmapped
    remappings = {}
    for datasource, first, second in zip(datasources, source, bounded):
        first = first or {}
        second = second or {}
        composed = second.copy()
        for raw, intermediate in first.items():
            composed[raw] = second.get(intermediate, intermediate)
        remappings[datasource] = composed
    indexed = project.df.set_index("case_id")
    rows = indexed.loc[case_ids]
    cases = {}
    for case_id, row in rows.iterrows():
        folder = DS[row["ds"]].folder
        image_name = Path(row["image"]).name
        lm_name = Path(row["lm"]).name
        images = folder / "images"
        lms = folder / "lms"
        image = images / image_name
        lm = lms / lm_name
        remapping = remappings[row["ds"]]
        cases[case_id] = dict(image=image, lm=lm, remapping=remapping)
    return cases


def reference_records(lm_path, remapping, fg_labels, dusting_threshold=DUSTING_THRESHOLD_MM):
    """Native voxel-edge XYZXYZ box and label of every connected component of each label in `fg_labels`, after
    `remapping` (labels it does not name keep their value) and label_analysis dust at `dusting_threshold` mm."""
    lm_path = Path(lm_path)
    if lm_path.suffix == ".pt":
        lm, _ = monai_to_sitk_image(lm_path)
    else:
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
