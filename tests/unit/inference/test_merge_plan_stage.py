"""Explicit fitting, plan reuse and validation-fold geometry on CPU with a stub network."""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

FRAN_ROOT = Path(importlib.util.find_spec("fran").submodule_search_locations[0]).parent

CODE = '''
import hashlib, json, sqlite3, torch
import nibabel as nib, numpy as np
from pathlib import Path
from types import SimpleNamespace
from monai.transforms import LoadImaged
from fran.inference.base import BaseInferer
from fran.managers.project import Project
from fran.trainers.helpers import run_checkpoints
from fran.utils.common import COMMON_PATHS
from det3d.inference import patch as P

torch.cuda.is_available = lambda: True  # BaseInferer's construction guard; every device below is the CPU
POST = {"topk_candidates_per_level": 1000, "remove_small_boxes": 0, "score_thresh": 0.02, "nms_thresh": 0.22,
        "detections_per_img": 100}
BOX = [4.0, 4.0, 12.0, 12.0, 2.0, 6.0]  # nnDetection xyxyzz, symmetric in the 16 x 16 x 8 tile


class Net(torch.nn.Module):
    """Model boundary: every view of every tile predicts BOX."""
    def inference_step(self, x):
        n = x.shape[0]
        return dict(pred_boxes=[torch.tensor([BOX]) for _ in range(n)], pred_scores=[torch.tensor([0.9])] * n,
                    pred_labels=[torch.tensor([0])] * n, pred_seg=torch.zeros(n, 2, *x.shape[2:]))


def stub_model(self):
    self.model = torch.nn.Module()
    self.model.net = Net()
    self.model.net.weight = torch.nn.Parameter(torch.zeros(1))
    self.model.plan = {"patch_size": [16, 16, 8]}
    self.states = [{"net.weight": torch.tensor([float(i)])} for i, run in enumerate(self.runs)]
    self.loaded_state = None
    self.epochs = [60] * len(self.runs)
    self.fabric = SimpleNamespace(setup_dataloaders=lambda dl, move_to_device: dl)


BaseInferer.prepare_model = stub_model
'''

SOURCE_CODE = '''
P.RetinaUNetNNDetInferer.create_and_set_preprocess_transforms = lambda self: setattr(
    self, "preprocess_compose", LoadImaged(keys=["image"], ensure_channel_first=True))

folder = Path(COMMON_PATHS["cold_storage_folder"]).parent / "lidc"
cases = {"a": 3, "free": None, "train": 3}  # nodule label (None: no nodule)
for kind in ("images", "lms"):
    (folder / kind).mkdir(parents=True)
for case_id, label in cases.items():
    nib.save(nib.Nifti1Image(np.zeros((16, 16, 8), np.int16), np.eye(4)), folder / "images" / f"{case_id}.nii.gz")
    lm = np.zeros((16, 16, 8), np.uint8)
    lm[:, :, 7] = 1
    if label:
        lm[4:12, 4:12, 2:6] = label
    nib.save(nib.Nifti1Image(lm, np.eye(4)), folder / "lms" / f"{case_id}.nii.gz")
project = Project("lidcproj")
project.project_folder.mkdir(parents=True)
project.create_tables()
with sqlite3.connect(project.db) as conn:
    for case_id, fold in (("a", 0), ("free", 0), ("train", 1)):
        conn.execute("INSERT INTO datasources VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                     ("lidc", "lidc", case_id, f"/x/{case_id}.nii.gz", f"/x/{case_id}.nii.gz", "", "", "[]", 0, fold, 0))

plan = {"plan_name": "p", "datasources": "lidc", "remapping_source": [{1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2}],
        "remapping_lbd_rbd": None, "remapping_train": None, "merge_imported_labels": None, "mode": "source",
        "spacing": [1, 1, 1], "patch_size": [16, 16, 8], "fg_labels": [2]}
configs = {"plan_train": plan, "dataset_params": {"fold": 0, "inference_tta": TTA, "inference_overlap": 0.5},
           "model_params": {"arch": "retinaunet", "compiled": 0}, "postprocess": POST}
ckpt = Path(COMMON_PATHS["checkpoints_parent_folder"]) / "lidcproj" / "det3d" / "RUN" / "checkpoints" / "last.ckpt"
ckpt.parent.mkdir(parents=True)


def save(epoch):
    hp = {"project_title": "lidcproj", "configs": configs, "lr": None}
    torch.save({"epoch": epoch, "state_dict": {}, "hyper_parameters": hp, "datamodule_hyper_parameters": hp}, ckpt)
    return hashlib.sha256(ckpt.read_bytes()).hexdigest()


def make_inferer():
    inf = P.RetinaUNetNNDetInferer("RUN", devices="cpu",
                        mirror_axes=None if TTA else ())
    return inf
'''

SOURCE_SETUP_CODE = '''
import pytest
from unittest.mock import patch

out = {}
sha = save(60)
inf = make_inferer()
artifact = ckpt.parent / "inference_plans" / "last_whole-scan.json"
with pytest.raises(FileNotFoundError, match="detector.fit_merge_plan") as error:
    inf.setup()
assert str(artifact) in str(error.value)
assert not artifact.exists()
fitted = inf.fit_merge_plan()
raw = artifact.read_text()
record = json.loads(raw)
assert fitted["parameters"] == record["parameters"]
settings = inf.inference_params()
assert settings["model_iou"] == record["parameters"]["model_iou"]
relative = artifact.relative_to(ckpt.parent)
stage = artifact.parent / "_stage" / artifact.stem
assert not stage.exists()
assert record["checkpoint_sha256"] == sha
out["plan"] = str(relative)
out["cases"] = record["case_ids"]
out["labels"] = record["label_map"]
out["dust"] = record["reference_dusting_threshold_mm"]
with patch.object(P.RetinaUNetNNDetInferer, "fit_merge_plan") as fit:
    other = make_inferer()
    other.setup()
    settings = other.inference_params()
    assert settings["model_iou"] == record["parameters"]["model_iou"]
    other.merge_plan_stage()
    axes = () if TTA else None
    mirrored = P.RetinaUNetNNDetInferer("RUN", devices="cpu", mirror_axes=axes)
    mirrored.setup()
    fit.assert_not_called()
sha = save(61)
changed = make_inferer()
with pytest.raises(ValueError, match="stale") as error:
    changed.setup()
assert str(artifact) in str(error.value)
assert "detector.fit_merge_plan()" in str(error.value)
assert artifact.read_text() == raw
changed.merge_plan_stage()
updated = artifact.read_text()
refit = json.loads(updated)
assert refit["checkpoint_sha256"] == sha
(folder / "lms" / "a.nii.gz").unlink()
save(62)
fresh = make_inferer()
with pytest.raises(FileNotFoundError, match="validation data for fold 0") as error:
    fresh.fit_merge_plan()
assert str(artifact) in str(error.value)
out["num_tta"] = inf.num_tta
out["mirror_axes"] = record["mirror_axes"]
out["tile_settings"] = record["tile_settings"]
out["lookup"] = [p.name for p in run_checkpoints("RUN")]
print("JSON=" + json.dumps(out))
'''

SOURCE_FIT_CODE = '''
sha = save(60)
inf = make_inferer()
record = inf.merge_plan_stage()
assert record["mode"] == "whole-scan"
assert record["case_ids"] == ["a", "free"]
assert record["label_map"] == {2: 0}
assert record["checkpoint_sha256"] == sha
artifact = ckpt.parent / "inference_plans" / "last_whole-scan.json"
assert artifact.is_file()
'''


LBD_CODE = '''
from monai.data import MetaTensor
from fran.utils.folder_names import FolderNames

project = Project("lidcproj")
project.project_folder.mkdir(parents=True)
project.create_tables()
with sqlite3.connect(project.db) as conn:
    for case_id, fold in (("a", 0), ("b", 0), ("excluded", 0), ("train", 1)):
        row = ("lidc", "lidc", case_id, f"/x/{case_id}.nii.gz", f"/x/{case_id}.nii.gz",
               "", "", "[]", 0, fold, 0)
        conn.execute("INSERT INTO datasources VALUES (?,?,?,?,?,?,?,?,?,?,?)", row)

plan = {
    "plan_name": "p", "datasources": "lidc", "mode": "lbd",
    "remapping_source": [{1: 1, 2: 2, 3: 2, 4: 3}], "remapping_lbd_rbd": None,
    "spacing": [1, 1, 1], "patch_size": [16, 16, 8], "fg_labels": [4],
    "fg_indices_exclude": [], "expand_by": [0, 0, 0], "det_lbd": True,
    "preprocessing_clip_center": True,
    "intensity_properties": {"percentile_00_5": -1000, "percentile_99_5": 1000, "mean": 0, "sd": 1},
}
names = FolderNames(project, plan)
folder = names.lbd_folder
for kind in ("images", "lms"):
    target = folder / kind
    target.mkdir(parents=True)

affine = torch.tensor([[0, -1, 0, 101], [0.5, 0, 0, 202], [0, 0, 2, 303], [0, 0, 0, 1]])
for case_id, fill in (("a", 2.5), ("b", 3.5)):
    image = torch.full((14, 16, 8), fill)
    lm = torch.zeros_like(image, dtype=torch.uint8)
    lm[3:11, 4:12, 2:6] = 4
    lm[0:2, 0:2, 0:2] = 1
    lm[12, 14, 0] = 4
    meta = {"original_affine": torch.eye(4), "spatial_shape": (100, 200, 300)}
    crop = MetaTensor(image, affine=affine, meta=meta)
    labels = MetaTensor(lm, affine=affine)
    torch.save(crop, folder / "images" / f"{case_id}.pt")
    torch.save(labels, folder / "lms" / f"{case_id}.pt")

configs = {
    "plan_train": plan, "model_params": {"arch": "retinaunet", "compiled": 0},
    "dataset_params": {"fold": 0, "inference_overlap": 0.5}, "postprocess": POST,
}
hp = {"project_title": "lidcproj", "configs": configs, "lr": None}
root = Path(COMMON_PATHS["checkpoints_parent_folder"])
ckpt = root / "lidcproj" / "det3d" / "RUN" / "checkpoints" / "last.ckpt"
ckpt.parent.mkdir(parents=True)
torch.save({"epoch": 60, "datamodule_hyper_parameters": hp}, ckpt)

seen = []
predict = Net.inference_step


def check_tile(self, x):
    assert x.device.type == "cpu"
    assert x.shape == (1, 1, 16, 16, 8)
    fill = x[0, 0, 1, 0, 0].item()
    expected = torch.full_like(x[:, :, 1:-1], fill)
    torch.testing.assert_close(x[:, :, 1:-1], expected)
    assert torch.count_nonzero(x[:, :, [0, -1]]) == 0
    seen.append(fill)
    return predict(self, x)


Net.inference_step = check_tile
write_ground_truth = P.RetinaUNetNNDetInferer.write_ground_truth


def check_reference(case_id, records, properties, label_map, gt_dir):
    np.testing.assert_array_equal(properties["native_affine"], affine.numpy())
    expected = [{"bbox_xyzxyz": [3.0, 4.0, 2.0, 11.0, 12.0, 6.0], "label": 4}]
    assert records == expected
    write_ground_truth(case_id, records, properties, label_map, gt_dir)


P.RetinaUNetNNDetInferer.write_ground_truth = staticmethod(check_reference)
inf = P.RetinaUNetNNDetInferer("RUN", devices="cpu", mirror_axes=())
record = inf.merge_plan_stage(case_ids=["a", "b"])
assert seen == [2.5, 3.5]
assert record["case_ids"] == ["a", "b"]
assert record["label_map"] == {4: 0}
assert record["reference_dusting_threshold_mm"] == 1.0
assert record["score"] == 1.0, record
artifact = ckpt.parent / "inference_plans" / "last_cascade.json"
saved = json.loads(artifact.read_text())
assert saved["mode"] == "cascade"
assert saved["case_ids"] == ["a", "b"]
assert saved["checkpoint_sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
assert not (artifact.parent / "last_whole-scan.json").exists()
folder.rename(folder.with_name("moved"))
other = P.RetinaUNetNNDetInferer("RUN", devices="cpu", mirror_axes=())
other.merge_plan_stage()
assert seen == [2.5, 3.5]
'''


def run_stage(tmp_path, code):
    store = tmp_path / "store"
    conf = tmp_path / "conf"
    conf.mkdir()
    config = {"cold_storage_folder": str(store), "checkpoints_parent_folder": str(store / "checkpoints"),
              "configurations_folder": str(FRAN_ROOT / "configurations"), "cache_folder": str(tmp_path / "cache"),
              "rapid_access_folder": str(tmp_path / "rapid"), "slow_access_folder": str(tmp_path / "slow"),
              "training_num_workers": 2}
    (conf / "config.yaml").write_text(yaml.safe_dump(config))
    lidc = {"ds": "lidc", "folder": str(tmp_path / "lidc"), "alias": None, "organ": "misc"}
    (conf / "datasets.yaml").write_text(yaml.safe_dump({"datasets": {"lidc": lidc}}))
    (conf / "best_runs.yaml").write_text(yaml.safe_dump({"yolo": {}, "pretrained": {}}))
    (conf / "organs_registry.yaml").write_text("{}\n")
    repo = str(Path(__file__).resolve().parents[3])  # the checkout under test, not the installed det3d
    env = dict(os.environ, FRAN_CONF=str(conf), CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join(filter(None, [repo, os.environ.get("PYTHONPATH")])))
    script = textwrap.dedent(CODE + code)
    result = subprocess.run([sys.executable, "-c", script], env=env, cwd=conf, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-4000:]
    return result.stdout


def test_stage_uses_stored_lbd_crops(tmp_path):
    """Fails when training sweeps raw scans or changes stored crop intensities or reference geometry."""
    run_stage(tmp_path, LBD_CODE)


def test_direct_stage_uses_source_validation_scans(tmp_path):
    """Fails when a source checkpoint needs a fitted plan before its first sweep."""
    code = "TTA = 0\n" + SOURCE_CODE
    code += SOURCE_FIT_CODE
    run_stage(tmp_path, code)


@pytest.mark.parametrize("tta", [8, 0])
def test_explicit_fit_reloads_rejects_stale_and_needs_fold_data(tmp_path, tta):
    """An unmirrored prediction contributes one slot to the explicit fit."""
    code = f"TTA = {tta}\n" + SOURCE_CODE
    code += SOURCE_SETUP_CODE
    stdout = run_stage(tmp_path, code)
    out = json.loads([ln for ln in stdout.splitlines() if ln.startswith("JSON=")][-1][5:])
    assert out["plan"] == "inference_plans/last_whole-scan.json"
    assert out["cases"] == ["a", "free"]
    assert out["labels"] == {"2": 0}
    assert out["dust"] == 1.0
    assert out["lookup"] == ["last.ckpt"]
    assert out["num_tta"] == tta
    assert out["mirror_axes"] == ([0, 1, 2] if tta else [])
    assert out["tile_settings"] == dict(score_thresh=0, nms_thresh=0.6, detections_per_img=100,
                                        topk_candidates=10000, remove_small_boxes=0.01)


def test_cascade_crop_fit_offsets_both_corners_and_resumes(tmp_path):
    code = "TTA = 0\n" + SOURCE_CODE
    code += '''
import pytest
from monai.transforms import EnsureChannelFirstd
from det3d.inference.cascade import DetSegBBoxCascadeInferer

save(60)
cascade = DetSegBBoxCascadeInferer.__new__(DetSegBBoxCascadeInferer)
cascade.W = SimpleNamespace()
inf = make_inferer()
cascade.P = inf
inf.prepare_for_cascade()
inf.uses_memory_plan = False
def preprocess():
    inf.preprocess_compose = EnsureChannelFirstd(keys=["image"], channel_dim="no_channel")
inf.create_and_set_preprocess_transforms = preprocess
inf.save_states = folder / "other"
bbox = [slice(0, 1), slice(1, 16), slice(2, 16), slice(1, 8)]
seen = []
def boxes(data, overwrite):
    assert not hasattr(inf, "model")
    seen.append(len(data))
    cascade.W.model = object()
    return [bbox] * len(data)
cascade.extract_fg_bboxes = boxes
sweep = inf.sweep
def interrupt(case_ids, states, gt, label_map, dusting_threshold):
    assert not hasattr(cascade.W, "model")
    assert not hasattr(inf, "model")
    with np.load(gt / "a_boxes_gt.npz") as saved:
        np.testing.assert_array_equal(saved["boxes"], [[2, 1, 11, 10, 0, 5]])
    with np.load(gt / "free_boxes_gt.npz") as saved:
        assert saved["boxes"].shape == (0, 6)
    (gt / "free_boxes_gt.npz").unlink()
    raise InterruptedError
inf.sweep = interrupt
with pytest.raises(InterruptedError):
    cascade.fit_merge_plan(chunksize=1)
assert inf.save_states == folder / "other"
assert seen == [1, 1]
inf.sweep = sweep
result = cascade.fit_merge_plan()
assert seen == [1, 1, 1]
assert result["case_ids"] == ["a", "free"]
assert result["mode"] == "cascade"
assert inf.save_states == folder / "other"
assert (ckpt.parent / "inference_plans" / "last_cascade.json").is_file()
'''
    run_stage(tmp_path, code)


def test_pool_folds_with_only_the_held_out_network_per_case(tmp_path):
    code = "TTA = 8\n" + SOURCE_CODE
    code += '''
sha0 = save(60)
ckpt = ckpt.parents[2] / "RUN1" / "checkpoints" / "last.ckpt"
ckpt.parent.mkdir(parents=True)
configs["dataset_params"]["fold"] = 1
sha1 = save(61)
inf = P.RetinaUNetNNDetInferer(("RUN", "RUN1"), devices="cpu")
slots = {}
save_state = inf.save_ensembler_state
def capture(merge):
    case = merge.properties["case_id"]
    slots[case] = (inf.model.net.weight.item(), list(merge.model_results))
    save_state(merge)
inf.save_ensembler_state = capture
record = inf.fit_merge_plan()
views = [f"model0_t{i}" for i in range(8)]
assert slots == {"a": (0, views), "free": (0, views), "train": (1, views)}
assert record["member_sha256"] == sorted([sha0, sha1])
assert record["case_ids"] == ["a", "free", "train"]
other = P.RetinaUNetNNDetInferer(("RUN1", "RUN"), devices="cpu")
assert inf.winners_path() == other.winners_path()
assert other.read_merge_plan()["checkpoint_sha256"] == record["checkpoint_sha256"]
other.prepare_for_cascade()
assert other.winners_path() != inf.winners_path()
'''
    run_stage(tmp_path, code)
