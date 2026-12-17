"""fran specs/run_refactor/inference_run.md "Merge plan" Acceptance 9, the stage end to end (CPU).

The real RetinaUNetNNDetInferer constructor, setup(), collect_states, nnDetection BoxSweeper and sweep on a tmp fold:
fran Project with a tmp cases.db, the dataset registry folder with images and lms, a stub network at the model
boundary (one symmetric box per tile, so every mirror view agrees). An absent artifact runs the stage once and
writes `inference_plans/last_whole-scan.json`; a second setup loads it; a changed checkpoint re-runs it; a fold
without its lms raises the missing-data error; the checkpoint lookup lists only the `.ckpt`.

MUTATION: drop the stage call from setup -> load_winners finds no artifact and the first row reds.
MUTATION: drop the checkpoint_sha256 comparison from setup -> load_winners raises on the changed checkpoint.
MUTATION: match the record's mirror_axes again -> the other-mirroring setup refits and other_mirror_runs reds.
MUTATION: restore `num_tta > 0` as the only slot condition -> the tta 0 row raises "requires mirror slots" or finds no states.
"""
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
    self.fabric = "stub"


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
    inf = P.RetinaUNetNNDetInferer("RUN", devices="cpu", project_title="lidcproj", ckpt=ckpt,
                        mirror_axes=None if TTA else ())
    return inf
'''

SOURCE_SETUP_CODE = '''
runs = []
stage = P.RetinaUNetNNDetInferer.merge_plan_stage
P.RetinaUNetNNDetInferer.merge_plan_stage = lambda self, mode="whole-scan": runs.append(mode) or stage(self, mode)


def setup():
    inf = make_inferer()
    inf.setup()
    return inf


out = {}
sha = save(60)
inf = setup()
artifact = inf.winners_path("whole-scan")
record = json.loads(artifact.read_text())
out["first"] = dict(runs=len(runs), plan=str(artifact.relative_to(ckpt.parent)), sha=record["checkpoint_sha256"] == sha,
                    cases=record["case_ids"], label_map=record["label_map"], dust=record["reference_dusting_threshold_mm"], stage_left=(ckpt.parent / "inference_plans" / "_stage").exists() and any((ckpt.parent / "inference_plans" / "_stage").iterdir()),
                    merge_iou=inf.inference_params()["model_iou"] == record["parameters"]["model_iou"])
setup()
out["second_runs"] = len(runs)
P.RetinaUNetNNDetInferer("RUN", devices="cpu", project_title="lidcproj", ckpt=ckpt, mirror_axes=() if TTA else None).setup()
out["other_mirror_runs"] = len(runs)
sha = save(61)
setup()
out["changed"] = dict(runs=len(runs), sha=json.loads(artifact.read_text())["checkpoint_sha256"] == sha)
(folder / "lms" / "a.nii.gz").unlink()
save(62)
try:
    setup()
    out["missing"] = None
except FileNotFoundError as error:
    out["missing"] = str(error)
out["artifact_path"] = str(artifact)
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
inf = P.RetinaUNetNNDetInferer("RUN", devices="cpu", project_title="lidcproj", ckpt=ckpt, mirror_axes=())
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
other = P.RetinaUNetNNDetInferer("RUN", devices="cpu", project_title="lidcproj", ckpt=ckpt, mirror_axes=())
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
def test_stage_runs_once_reloads_reruns_on_sha_change_and_needs_fold_data(tmp_path, tta):
    """tta 0: the identity view is saved as one state slot and swept (ruling: the stage runs unattended)."""
    code = f"TTA = {tta}\n" + SOURCE_CODE
    code += SOURCE_SETUP_CODE
    stdout = run_stage(tmp_path, code)
    out = json.loads([ln for ln in stdout.splitlines() if ln.startswith("JSON=")][-1][5:])
    assert out["first"] == dict(runs=1, plan="inference_plans/last_whole-scan.json", sha=True, cases=["a", "free"],
                                label_map={"2": 0}, dust=1.0, stage_left=False, merge_iou=True)
    assert out["second_runs"] == 1
    assert out["other_mirror_runs"] == 1  # mirroring is chosen at inference: the plan is reused, not refitted
    assert out["changed"] == dict(runs=2, sha=True)
    assert out["missing"] == (f"RUN: merge plan {out['artifact_path']} missing and validation data for fold 0 "
                              "not on this host; ship it with the checkpoint")
    assert out["lookup"] == ["last.ckpt"]
    assert out["num_tta"] == tta
    assert out["mirror_axes"] == ([0, 1, 2] if tta else [])
    assert out["tile_settings"] == dict(score_thresh=0, nms_thresh=0.6, detections_per_img=100,
                                        topk_candidates=10000, remove_small_boxes=0.01)
