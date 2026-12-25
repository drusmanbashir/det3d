"""fran specs/run_refactor/inference_run.md "Merge plan" Acceptance 9, stage inputs (direct functions, CPU).

Cases: `validation_cases` returns exactly `Project.get_train_val_case_ids(fold, datasources)` validation ids of a
tmp fold database, nodule-free cases included, files from the dataset registry folder. References: one native
voxel-edge box per connected component of each kept label after source and bounded remapping. Tile batch: CUDA out of
memory at 8 retries the case at 4; at 1 it raises; finished cases are skipped on a rerun.

MUTATION: `nnz_allowed=False` in validation_cases -> the nodule-free case drops and test_cases_are_the_fold_ids reds.
MUTATION: components before the remap -> the touching 3|5 pair gives two boxes and test_references reds.
MUTATION: no dust -> the 0.2 mm blob survives; dropping one-voxel-thick blobs -> the single-slice nodule goes
(test_references_dust_below_1mm_keeps_flat reds either way).
"""
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch
from fran.managers.project import Project

from det3d.inference import merge_plan
from det3d.inference.patch import RetinaUNetNNDetInferer

PLAN = {"datasources": "lidc", "remapping_source": [{1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2}], "fg_labels": [2]}


def fold_project(tmp_path, monkeypatch, rows):
    """Real fran Project on a tmp cases.db; the dataset registry maps `lidc` to tmp_path/lidc."""
    project = Project.__new__(Project)
    project.project_title = "fold_test"
    project.db = tmp_path / "cases.db"
    project.create_tables()
    folder = tmp_path / "lidc"
    with sqlite3.connect(project.db) as conn:
        for ds, case_id, fold, test in rows:
            nnz = int(case_id == "nodule_free")  # fran's nnz: 1 = no label in the label map
            image, lm = f"/elsewhere/images/{case_id}.nii.gz", f"/elsewhere/lms/{case_id}.nii.gz"
            conn.execute("INSERT INTO datasources VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (ds, ds, case_id, image, lm, image, lm, "[]", nnz, fold, test))
    for kind in ("images", "lms"):
        (folder / kind).mkdir(parents=True)
        for _, case_id, _, _ in rows:
            nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), np.eye(4)), folder / kind / f"{case_id}.nii.gz")
    monkeypatch.setattr(merge_plan, "DS", {"lidc": SimpleNamespace(folder=folder)})
    return project


def test_cases_are_the_fold_ids(tmp_path, monkeypatch):
    rows = [("lidc", "a", 0, 0), ("lidc", "nodule_free", 0, 0), ("lidc", "train", 1, 0), ("lidc", "held_test", 0, 1),
            ("other", "other_ds", 0, 0)]
    project = fold_project(tmp_path, monkeypatch, rows)
    cases = merge_plan.validation_cases(project, PLAN, 0)
    assert list(cases) == project.get_train_val_case_ids(0, ["lidc"])[1] == ["a", "nodule_free"]
    assert cases["a"]["image"] == tmp_path / "lidc/images/a.nii.gz"
    assert cases["a"]["lm"] == tmp_path / "lidc/lms/a.nii.gz"
    assert cases["a"]["remapping"] == PLAN["remapping_source"][0]


def test_missing_fold_data_raises(tmp_path, monkeypatch):
    project = fold_project(tmp_path, monkeypatch, [("lidc", "a", 0, 0)])
    (tmp_path / "lidc/lms/a.nii.gz").unlink()
    with pytest.raises(FileNotFoundError, match="missing files"):
        merge_plan.validation_cases(project, PLAN, 0)
    project.db.unlink()
    with pytest.raises(FileNotFoundError, match="fold database"):
        merge_plan.validation_cases(project, PLAN, 0)


def test_fit_rejects_unsupported_training_mode():
    """Fails when an unsupported training mode selects a sweep input."""
    inf = RetinaUNetNNDetInferer.__new__(RetinaUNetNNDetInferer)
    inf.plan = {"mode": "patch"}
    with pytest.raises(ValueError, match="training mode 'patch'"):
        inf.merge_plan_stage()


def test_references(tmp_path):
    lm = np.zeros((20, 16, 12), np.uint8)
    lm[:, :, :2] = 1                       # lung: remapped to 1, not a foreground label
    lm[2:5, 3:7, 4:6] = 3                  # nodule A
    lm[10:12, 10:13, 8:11] = 5             # nodule B: touches C after the remap, one component
    lm[12:14, 10:13, 8:11] = 6             # nodule C
    lm[16:18, 1:3, 9:10] = 4               # nodule D
    path = tmp_path / "lm.nii.gz"
    nib.save(nib.Nifti1Image(lm, np.diag([0.7, 0.7, 1.8, 1])), path)
    records = merge_plan.reference_records(path, PLAN["remapping_source"][0], PLAN["fg_labels"])
    boxes = sorted((tuple(r["bbox_xyzxyz"]), r["label"]) for r in records)
    assert boxes == [((2, 3, 4, 5, 7, 6), 2), ((10, 10, 8, 14, 13, 11), 2), ((16, 1, 9, 18, 3, 10), 2)]
    empty = tmp_path / "empty.nii.gz"
    nib.save(nib.Nifti1Image(np.where(lm == 1, 1, 0).astype(np.uint8), np.eye(4)), empty)
    assert merge_plan.reference_records(empty, PLAN["remapping_source"][0], PLAN["fg_labels"]) == []


@pytest.mark.parametrize(("source", "bounded"), [
    (None, [{5: 2, 6: 4}]),
    ([{5: 2, 6: 4}], None),
    ([{5: 3, 6: 5}], [{3: 2, 5: 4}]),
], ids=["bounded-only", "source-only", "source-then-bounded"])
def test_raw_references_follow_plan_remapping(tmp_path, monkeypatch, source, bounded):
    project = fold_project(tmp_path, monkeypatch, [("lidc", "a", 0, 0)])
    plan = dict(datasources="lidc", fg_labels=[2, 3, 4], remapping_source=source, remapping_lbd_rbd=bounded)
    path = tmp_path / "lidc/lms/a.nii.gz"
    lm = np.zeros((16, 4, 4), np.uint8)
    lm[1:4, :, :] = 5
    lm[6:9, :, :] = 6
    lm[11:14, :, :] = 2
    image = nib.Nifti1Image(lm, np.eye(4))
    nib.save(image, path)
    cases = merge_plan.validation_cases(project, plan, 0)
    case = cases["a"]
    records = merge_plan.reference_records(case["lm"], case["remapping"], plan["fg_labels"])
    labels = [record["label"] for record in records]
    assert sorted(labels) == [2, 2, 4]


def collector(tmp_path, oom_at):
    """RetinaUNetNNDetInferer.collect_states with its predictor, case loader and GT writer stubbed."""
    inf = RetinaUNetNNDetInferer.__new__(RetinaUNetNNDetInferer)
    inf.run_name, inf.save_states = "RUN", None
    inf.inferer = SimpleNamespace(sw_batch_size=8)
    calls = []

    def run_swi(case_id):
        calls.append((case_id, inf.inferer.sw_batch_size))
        if inf.inferer.sw_batch_size in oom_at:
            raise torch.cuda.OutOfMemoryError("stub")

    def predict(batch):  # predict_inner's tile pass goes through run_swi_fitting
        inf.run_swi = lambda vol, properties: run_swi(batch["case_id"])
        inf.run_swi_fitting(None, None)
        Path(inf.save_states).mkdir(exist_ok=True)
        (Path(inf.save_states) / f"{batch['case_id']}_boxes.pt").write_bytes(b"")

    def write_gt(case_id, records, properties, label_map, gt_dir):
        Path(gt_dir).mkdir(exist_ok=True)
        (Path(gt_dir) / f"{case_id}_boxes_gt.npz").write_bytes(b"")

    inf.prepare_case = lambda case_id, path, preprocess: {"case_id": case_id}
    inf.case_properties = lambda batch: {}
    inf.write_ground_truth = write_gt
    inf.predict_inner = predict
    inf.setup_for_collection = lambda: None
    inf.preprocess_compose = None
    refs = tmp_path / "references"
    refs.mkdir()
    for case_id in ("a", "b"):
        (refs / f"{case_id}.json").write_text('{"boxes": []}')
    inf.states = [{}]
    inf.loaded_state = None
    cases = {key: {"image": f"{key}.nii.gz", "member": 0} for key in ("a", "b")}
    states = tmp_path / "states"
    gt = tmp_path / "gt"
    return inf, calls, (cases, states, gt, refs, {2: 0})


def test_out_of_memory_halves_tile_batch_and_rerun_skips_done_cases(tmp_path):
    inf, calls, inputs = collector(tmp_path, oom_at={8})
    inf.collect_states(*inputs)
    assert calls == [("a", 8), ("a", 4), ("b", 4)] and inf.inferer.sw_batch_size == 4
    inf.collect_states(*inputs)
    assert len(calls) == 3


def test_out_of_memory_at_batch_1_raises(tmp_path):
    inf, calls, inputs = collector(tmp_path, oom_at={8, 4, 2, 1})
    with pytest.raises(torch.cuda.OutOfMemoryError):
        inf.collect_states(*inputs)
    assert [batch for _, batch in calls] == [8, 4, 2, 1]


def test_references_dust_below_1mm_keeps_flat(tmp_path):
    """label_analysis dust at merge_plan.DUSTING_THRESHOLD_MM (1 mm, PCA major axis); flat blobs are kept."""
    lm = np.zeros((40, 40, 40), np.uint8)
    lm[2:22, 2:22, 2:22] = 3     # 2 mm cube: kept
    lm[30:32, 30:32, 30:32] = 3  # 0.2 mm cube: major axis below 1 mm, removed
    lm[2:22, 25:38, 30:31] = 4   # single-slice nodule, major axis above 1 mm: kept
    path = tmp_path / "lm.nii.gz"
    nib.save(nib.Nifti1Image(lm, np.diag([0.1, 0.1, 0.1, 1])), path)
    records = merge_plan.reference_records(path, PLAN["remapping_source"][0], PLAN["fg_labels"])
    assert merge_plan.DUSTING_THRESHOLD_MM == 1.0
    assert sorted(tuple(r["bbox_xyzxyz"]) for r in records) == [(2, 2, 2, 22, 22, 22), (2, 25, 30, 22, 38, 31)]
