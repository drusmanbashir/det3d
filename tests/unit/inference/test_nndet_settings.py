"""Retina U-Net uses nnDetection tile and mirror defaults, including for older checkpoints.

The model-boundary stub calls nnDetection's real tile filter. Reusing the checkpoint's
tile settings or defaulting to identity fails the default-settings rows. An explicit
tile or mirror override still controls the corresponding setting.
"""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

FRAN_ROOT = Path(importlib.util.find_spec("fran").submodule_search_locations[0]).parent
SOTA_POST = {"topk_candidates_per_level": 1000, "remove_small_boxes": 0, "score_thresh": 0.02, "nms_thresh": 0.22, "detections_per_img": 100}
OILS_PLAN = {"score_thresh": 0.02, "nms_thresh": 0.22, "detections_per_img": 25, "topk_candidates_per_level": 1000, "remove_small_boxes": 0}
SOTA_MERGE = {"model_score_thresh": 0.0, "model_topk": 1000, "model_detections_per_image": 100, "remove_small_boxes": 2.0,
              "model_iou": 1e-05, "model_nms_fn": "batched_weighted_nms_model", "ensemble_iou": 0.30000000000000004,
              "ensemble_nms_fn": "batched_wbc_ensemble", "ensemble_topk": 1000, "ensemble_score_thresh": 0.0}
OILS_MERGE = {**SOTA_MERGE, "model_iou": 0.1}

PRELUDE = '''
import hashlib, json, torch
from pathlib import Path
from types import SimpleNamespace
import fran.inference.base as B
from fran.utils.common import COMMON_PATHS
import nndet.compat  # noqa: F401
from nndet.core.retina import BaseRetinaNet
from det3d.inference import patch as P

B.Project = lambda project_title: SimpleNamespace(project_title=project_title,  # no fold database on this host
                                                 db=Path(COMMON_PATHS["cold_storage_folder"]) / "projects" / project_title / "cases.db")
torch.cuda.is_available = lambda: True  # BaseInferer's construction guard; every device below is the CPU
TILE = ("score_thresh", "nms_thresh", "detections_per_img", "topk_candidates", "remove_small_boxes")
DEFAULT_TILE = dict(score_thresh=0, nms_thresh=0.6, detections_per_img=100,
                    topk_candidates=10000, remove_small_boxes=0.01)


class Net:
    """Model-boundary stub: unset filter attributes; the filter itself is nnDetection's."""
    num_foreground_classes = 1
    score_thresh = nms_thresh = detections_per_img = topk_candidates = remove_small_boxes = "unset"
    tile_filter = BaseRetinaNet.postprocess_detections_single_image

    def parameters(self):
        return iter([torch.zeros(1)])


def stub_model(self):
    self.model = SimpleNamespace(net=Net(), detector=SimpleNamespace(calls=[], set_sliding_window_inferer=lambda **kw: self.model.detector.calls.append(kw)),
                                 val_patch_size=[16, 16, 8])
    self.fabric = "stub"


B.BaseInferer.prepare_model = stub_model
for cls in (P.RetinaUNetNNDetInferer, P.RetinaNetInferer):
    cls.create_and_set_preprocess_transforms = lambda self: None  # image transforms play no part in the settings
root = Path(COMMON_PATHS["checkpoints_parent_folder"]) / "lidc" / "det3d"


def write_run(run, configs, merge=None, name="last.ckpt", tile=DEFAULT_TILE, axes=(0, 1, 2)):
    path = root / run / "checkpoints" / name
    path.parent.mkdir(parents=True)
    hp = {"project_title": "lidc", "configs": configs, "lr": None}
    torch.save({"epoch": 60, "state_dict": {}, "hyper_parameters": hp, "datamodule_hyper_parameters": hp}, path)
    if merge is not None:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        record = dict(checkpoint_sha256=sha, mode="whole-scan", parameters=merge,
                      tile_settings=tile, mirror_axes=list(axes))
        plan = path.parent / "inference_plans" / f"{path.stem}_whole-scan.json"
        plan.parent.mkdir()
        plan.write_text(json.dumps(record))
    return path


def configs(plan_extra=None, dataset_params=None, postprocess=None):
    plan = {"plan_name": "p", "datasources": "lidc", "remapping_source": None, "remapping_lbd_rbd": None,
            "remapping_train": None, "merge_imported_labels": None}  # the keys the load-time organ_label check reads
    out = {"plan_train": {**plan, "mode": "lbd", "spacing": [0.7, 0.7, 1.8], "patch_size": [16, 16, 8], "fg_labels": [1], **(plan_extra or {})},
           "dataset_params": {"inference_overlap": 0.5, "inference_mirror_axes": None, **(dataset_params or {})},
           "model_params": {"arch": "retinaunet", "compiled": 0}}
    if postprocess is not None:
        out["postprocess"] = postprocess
    return out


def cube(z, size=10.0):
    return [0.0, 0.0, size, size, z, z + size]


def kept(net, boxes, scores, shape=(4000, 4000, 4000)):
    boxes, scores, _ = net.tile_filter(torch.tensor(boxes), torch.tensor(scores).reshape(-1, 1), shape)
    return sorted(round(float(s), 3) for s in scores)


def effective(inf):
    net = inf.model.net
    merge = inf.inference_params()
    return dict(tile={k: getattr(net, k) for k in TILE}, num_tta=inf.num_tta, overlap=inf.inferer.overlap,
                tiles=inf.inferer.sw_batch_size, merge={k: merge[k] for k in ("model_score_thresh", "model_iou", "model_topk")})


def emit(out):
    print("JSON=" + json.dumps(out))
'''


def run_case(tmp_path, code):
    store = tmp_path / "store"
    conf = tmp_path / "conf"
    conf.mkdir()
    config = {"cold_storage_folder": str(store), "checkpoints_parent_folder": str(store / "checkpoints"),
              "configurations_folder": str(FRAN_ROOT / "configurations"), "cache_folder": str(tmp_path / "cache"),
              "rapid_access_folder": str(tmp_path / "rapid"), "training_num_workers": 2}
    (conf / "config.yaml").write_text(yaml.safe_dump(config))
    lidc = {"ds": "lidc", "folder": str(tmp_path / "lidc"), "alias": None, "organ": "misc"}  # no declared organ: organ_label None
    (conf / "datasets.yaml").write_text(yaml.safe_dump({"datasets": {"lidc": lidc}}))
    (conf / "best_runs.yaml").write_text(yaml.safe_dump({"yolo": {}, "pretrained": {}}))
    (conf / "organs_registry.yaml").write_text("{}\n")
    env = dict(os.environ, FRAN_CONF=str(conf), CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent(code)], env=env, cwd=conf,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads([ln for ln in result.stdout.splitlines() if ln.startswith("JSON=")][-1][5:])


def test_lidc_sota_defaults(tmp_path):
    code = f'''
write_run("SOTA", configs(dataset_params={{"inference_overlap": 0.5, "inference_tta": 8}}, postprocess={SOTA_POST!r}), merge={SOTA_MERGE!r})
inf = P.RetinaUNetNNDetInferer("SOTA", devices="cpu", project_title="lidc")
inf.setup()
net = inf.model.net
explicit = P.RetinaUNetNNDetInferer("SOTA", devices="cpu", project_title="lidc", mirror_axes=(0, 1, 2))
emit(dict(effective(inf), explicit_tta=explicit.num_tta,
          score=kept(net, [cube(0), cube(100), cube(150)], [0, 0.019, 0.021]),
          nms_below=kept(net, [cube(0), cube(2.6)], [0.9, 0.8]), nms_above=kept(net, [cube(0), cube(2)], [0.9, 0.8]),
          cap=kept(net, [cube(20 * i) for i in range(120)], [0.5] * 120)))
'''
    out = run_case(tmp_path, code)
    assert out["tile"] == {"score_thresh": 0, "nms_thresh": 0.6, "detections_per_img": 100, "topk_candidates": 10000, "remove_small_boxes": 0.01}
    assert out["merge"] == {"model_score_thresh": 0.0, "model_iou": 1e-05, "model_topk": 1000}
    assert (out["num_tta"], out["overlap"], out["explicit_tta"]) == (8, 0.5, 8)
    assert out["score"] == [0.019, 0.021]
    assert out["nms_below"] == [0.8, 0.9]
    assert out["nms_above"] == [0.9]
    assert len(out["cap"]) == 100


def test_merge_plan_beside_pinned_stem_and_lookup_ignores_it(tmp_path):
    """A pinned snapshot uses its own plan and stays the only checkpoint."""
    code = f'''
from fran.trainers.helpers import run_checkpoints
ckpt = write_run("SOTA", configs(dataset_params={{"inference_overlap": 0.5, "inference_tta": 8}}, postprocess={SOTA_POST!r}),
                 merge={SOTA_MERGE!r}, name="epoch0047-snapshot.ckpt")
inf = P.RetinaUNetNNDetInferer("SOTA", devices="cpu", project_title="lidc", ckpt=ckpt)
inf.setup()
emit(dict(effective(inf), plan=str(inf.winners_path().relative_to(ckpt.parent)),
          lookup=[p.name for p in run_checkpoints("SOTA")]))
'''
    out = run_case(tmp_path, code)
    assert out["plan"] == "inference_plans/epoch0047-snapshot_whole-scan.json"
    assert out["merge"] == {"model_score_thresh": 0.0, "model_iou": 1e-05, "model_topk": 1000}
    assert out["lookup"] == ["epoch0047-snapshot.ckpt"]


def test_explicit_cap_of_1000(tmp_path):
    code = f'''
write_run("CAP", configs(postprocess={SOTA_POST!r}), merge={SOTA_MERGE!r},
          tile=dict(DEFAULT_TILE, detections_per_img=1000, topk_candidates=2000))
inf = P.RetinaUNetNNDetInferer("CAP", devices="cpu", project_title="lidc", detections_per_img=1000, topk_candidates=2000)
inf.setup()
emit(dict(effective(inf), cap=kept(inf.model.net, [cube(20 * i) for i in range(1100)], [0.5] * 1100, shape=(40000, 40000, 40000))))
'''
    out = run_case(tmp_path, code)
    assert (out["tile"]["detections_per_img"], out["tile"]["topk_candidates"]) == (1000, 2000)
    assert len(out["cap"]) == 1000


def test_lidca_oils_legacy_checkpoint(tmp_path):
    """An older checkpoint gets the same tile defaults. A direct fit still requires validation data."""
    code = f'''
ckpt = write_run("BARE", configs(plan_extra={OILS_PLAN!r}, dataset_params={{"fold": 0}}))
try:
    P.RetinaUNetNNDetInferer("BARE", devices="cpu", project_title="lidc").setup()
    missing = None
except FileNotFoundError as error:
    missing = str(error)
write_run("OILS", configs(plan_extra={OILS_PLAN!r}), merge={OILS_MERGE!r})
inf = P.RetinaUNetNNDetInferer("OILS", devices="cpu", project_title="lidc")
inf.setup()
emit(dict(effective(inf), cap=kept(inf.model.net, [cube(20 * i) for i in range(120)], [0.5] * 120), missing=missing,
          plan=str(ckpt.parent / "inference_plans" / "last_whole-scan.json")))
'''
    out = run_case(tmp_path, code)
    assert out["missing"] == f"Missing merge plan {out['plan']}. Run detector.fit_merge_plan()"
    assert out["tile"] == {"score_thresh": 0, "nms_thresh": 0.6, "detections_per_img": 100, "topk_candidates": 10000, "remove_small_boxes": 0.01}
    assert len(out["cap"]) == 100
    assert out["merge"] == {"model_score_thresh": 0.0, "model_iou": 0.1, "model_topk": 1000}
    assert out["num_tta"] == 8


def test_override_changes_one_field(tmp_path):
    code = f'''
ckpt = write_run("SOTA", configs(dataset_params={{"inference_overlap": 0.5, "inference_tta": 8}}, postprocess={SOTA_POST!r}), merge={SOTA_MERGE!r})
base = P.RetinaUNetNNDetInferer("SOTA", devices="cpu", project_title="lidc")
base.setup()
inf = P.RetinaUNetNNDetInferer("SOTA", devices="cpu", project_title="lidc", tile_nms_thresh=0.5)
import pytest
with pytest.raises(ValueError, match="stale") as error:
    inf.setup()
stale = str(error.value)
plan = base.winners_path()
record = json.loads(plan.read_text())
record["tile_settings"]["nms_thresh"] = 0.5
plan.write_text(json.dumps(record))
inf.setup()
emit(dict(base=effective(base), given=effective(inf), stale=stale,
          nms_above=kept(inf.model.net, [cube(0), cube(6)], [0.9, 0.8])))
'''
    out = run_case(tmp_path, code)
    expected = dict(out["base"], tile=dict(out["base"]["tile"], nms_thresh=0.5))
    assert out["given"] == expected
    assert "last_whole-scan.json" in out["stale"]
    assert "detector.fit_merge_plan()" in out["stale"]
    assert out["nms_above"] == [0.8, 0.9]


def test_tta_zero_overlap_zero_and_no_tta_score_filter(tmp_path):
    code = f'''
write_run("SOTA", configs(dataset_params={{"inference_overlap": 0.5, "inference_tta": 8}}, postprocess={SOTA_POST!r}),
          merge={SOTA_MERGE!r}, axes=())
inf = P.RetinaUNetNNDetInferer("SOTA", devices="cpu", project_title="lidc", mirror_axes=(), patch_overlap=0, model_score_thresh=0.3)
inf.setup()
boxes = torch.tensor([cube(0), cube(100)])
_, scores, _ = inf.filter_boxes(boxes, torch.tensor([0.2, 0.4]), torch.zeros(2), torch.ones(2), (400, 400, 400))
emit(dict(effective(inf), merged=[round(float(s), 3) for s in scores]))
'''
    out = run_case(tmp_path, code)
    assert (out["num_tta"], out["overlap"]) == (0, 0)
    assert out["merge"]["model_score_thresh"] == 0.3
    assert out["merged"] == [0.4]


def test_retinanet_window_uses_inferer_overlap_and_batch(tmp_path):
    code = '''
write_run("RNET", configs(plan_extra={"infer_sw_batch_size": 3}, dataset_params={"inference_overlap": 0.4}))
inf = P.RetinaNetInferer("RNET", devices="cpu", project_title="lidc")
inf.setup()
call = inf.model.detector.calls[-1]
emit(dict(overlap=call["overlap"], tiles=call["sw_batch_size"], roi=list(call["roi_size"]), inferer=[inf.inferer.overlap, inf.inferer.sw_batch_size]))
'''
    out = run_case(tmp_path, code)
    assert [out["overlap"], out["tiles"]] == out["inferer"]
    assert (out["overlap"], out["roi"]) == (0.4, [16, 16, 8])



def test_prepare_model_reapplies_tile_settings_after_reload(monkeypatch):
    from det3d.inference.patch import RetinaUNetInferer
    from fran.inference.base import BaseInferer

    inf = RetinaUNetInferer.__new__(RetinaUNetInferer)
    inf.inferer = SimpleNamespace(with_coord=False, overlap=0.25, sw_batch_size=3)
    inf.tile_overrides = {"score_thresh": 0.25}

    def load_stub(self):
        self.model = SimpleNamespace(net=torch.nn.Identity())
        self.fabric = object()

    monkeypatch.setattr(BaseInferer, "prepare_model", load_stub)
    expected = inf.tile_settings
    inf.prepare_model()
    first = inf.model.net
    first.score_thresh = -1
    del inf.model
    inf.prepare_model()
    second = inf.model.net

    assert second is not first
    assert vars(second).items() >= expected.items()
    assert inf.inferer.with_coord
    assert (inf.inferer.overlap, inf.inferer.sw_batch_size) == (0.25, 3)


def test_direct_patch_prediction_requires_cascade_plan(tmp_path):
    code = f'''
import pytest
from det3d.inference.cascade import DetSegBBoxCascadeInferer

ckpt = write_run("RUN", configs(), merge={SOTA_MERGE!r})
cascade = DetSegBBoxCascadeInferer.__new__(DetSegBBoxCascadeInferer)
cascade.W = SimpleNamespace(model=object())
cascade.P = P.RetinaUNetNNDetInferer("RUN", devices="cpu", project_title="lidc")
cascade.P.prepare_for_cascade()
expected = ckpt.parent / "inference_plans" / "last_cascade.json"
with pytest.raises(FileNotFoundError) as error:
    cascade.patch_prediction([])
assert not hasattr(cascade.W, "model")
assert not hasattr(cascade.P, "model")
assert str(expected) in str(error.value)
assert "cascade.fit_merge_plan()" in str(error.value)
expected.write_text("{{")
with pytest.raises(ValueError, match="Invalid merge plan") as invalid:
    cascade.patch_prediction([])
assert str(expected) in str(invalid.value)
assert "cascade.fit_merge_plan()" in str(invalid.value)
assert not hasattr(cascade.P, "model")
emit(str(error.value))
'''
    error = run_case(tmp_path, code)
    assert "Missing merge plan" in error


def test_settings_report_reads_without_setup_or_writes(tmp_path):
    code = f'''
from det3d.inference.cascade import DetSegBBoxCascadeInferer
from fran.run.inference import resolved_settings as report
from unittest.mock import Mock

config = configs()
ckpt = write_run("RUN", config)
report.pinned_checkpoint = lambda run: ckpt
report.run_organ = lambda run, configs: "lung"
B.BaseInferer.prepare_model = Mock()
plan = ckpt.parent / "inference_plans" / "last_cascade.json"
plan.parent.mkdir()
digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
record = dict(mode="cascade", tile_settings=DEFAULT_TILE, parameters={SOTA_MERGE!r}, checkpoint_sha256=digest)
def snapshot():
    return {{p: p.stat().st_mtime_ns for p in ckpt.parent.rglob("*")}}
def check(status, expected_paths):
    before = snapshot()
    lines, paths = report.stage_lines("primary", "RUN", DetSegBBoxCascadeInferer)
    assert before == snapshot()
    assert paths == expected_paths
    assert status in lines[-1], lines
    assert plan.name in lines[-1]
    B.BaseInferer.prepare_model.assert_not_called()

check("missing", [ckpt])
plan.write_text("{{")
check("invalid", [ckpt])
plan.write_text(json.dumps(dict(record, checkpoint_sha256="wrong")))
check("stale", [ckpt])
plan.write_text(json.dumps(record))
check("batched_weighted_nms_model", [ckpt, plan])
emit(True)
'''
    assert run_case(tmp_path, code)
