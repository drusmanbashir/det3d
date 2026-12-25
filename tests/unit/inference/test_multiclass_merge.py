import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from det3d.inference.cascade import DetSegBBoxCascadeInferer
from det3d.inference.patch import RetinaUNetNNDetInferer
from nndet.inference.detection import batched_wbc_ensemble, wbc_nms_no_label_ensemble


SHAPE = (16, 16, 16)
BOX = [4.0, 4.0, 12.0, 12.0, 4.0, 12.0]


@pytest.fixture
def inferer(tmp_path):
    inf = RetinaUNetNNDetInferer.__new__(RetinaUNetNNDetInferer)
    inf.plan = {"fg_labels": [1, 2, 3]}
    inf.mirror_axes = ()
    inf.merge_overrides = {}
    inf.merge_settings = {}
    inf.merge_plan = None
    inf.tile_overrides = {}
    inf.ckpts = [tmp_path / "last.ckpt"]
    inf.states = []
    inf.loaded_state = None
    inf.epochs = []
    torch.save({"epoch": 1, "state_dict": {}}, inf.ckpts[0])
    return inf


def ensemble_one_object(inf, labels):
    data = torch.zeros(1, 1, *SHAPE)
    properties = inf.case_properties({"image": data})
    ensembler = inf.make_tta_ensembler(SHAPE, properties)
    boxes = torch.tensor([BOX, BOX])
    scores = torch.tensor([0.4, 0.9])
    labels = torch.tensor(labels)
    prediction = {"pred_boxes": [boxes], "pred_scores": [scores], "pred_labels": [labels]}
    ensembler.process_batch(result=prediction, batch={"tile_origin": [[0], [0], [0]], "data": data})
    return ensembler


@pytest.mark.parametrize(
    "fg_labels, labels, expected_label, merge_fn",
    [([1, 2, 3], [0, 2], 2, wbc_nms_no_label_ensemble), ([1], [0, 0], 0, batched_wbc_ensemble)],
)
def test_overlapping_boxes_keep_the_higher_score(inferer, fg_labels, labels, expected_label, merge_fn):
    inferer.plan["fg_labels"] = fg_labels
    ensembler = ensemble_one_object(inferer, labels)
    boxes, scores, labels = inferer.merge_tta_views(ensembler)
    expected_box = torch.tensor([[5.0, 5.0, 5.0, 12.0, 12.0, 12.0]])
    expected_scores = torch.tensor([0.9])
    torch.testing.assert_close(boxes, expected_box)
    torch.testing.assert_close(scores, expected_scores)
    assert labels.tolist() == [expected_label]
    assert ensembler.parameters["ensemble_nms_fn"] is merge_fn


def test_multiclass_sweep_and_reload(inferer, tmp_path):
    pred_dir = tmp_path / "states"
    pred_dir.mkdir()
    ensembler = ensemble_one_object(inferer, [0, 2])
    ensembler.save_state(pred_dir, "case")
    gt = tmp_path / "case_boxes_gt.npz"
    np.savez(gt, boxes=[BOX], classes=[2])

    inferer.sweep(["case"], pred_dir, tmp_path, {1: 0, 2: 1, 3: 2})
    path = inferer.winners_path()
    raw = path.read_text()
    record = json.loads(raw)
    assert record["epoch"] == 1
    assert record["parameters"]["ensemble_nms_fn"] == "wbc_nms_no_label_ensemble"
    inferer.merge_plan = None
    inferer.merge_settings = {}
    inferer.read_merge_plan()
    assert inferer.merge_settings["ensemble_nms_fn"] is wbc_nms_no_label_ensemble


def write_fitted_plan(inferer, merge_name):
    params = inferer.inference_params()
    for key, value in params.items():
        if callable(value):
            params[key] = value.__name__
    params["ensemble_nms_fn"] = merge_name
    record = dict(checkpoint_sha256=inferer.checkpoint_sha256, mode=inferer.merge_mode,
                  tile_settings=inferer.tile_settings, parameters=params)
    path = inferer.winners_path()
    path.parent.mkdir()
    raw = json.dumps(record)
    path.write_text(raw)


def test_multiclass_loads_legacy_per_class_merge(inferer):
    write_fitted_plan(inferer, "batched_wbc_ensemble")
    inferer.read_merge_plan()
    ensembler = ensemble_one_object(inferer, [0, 2])
    _, scores, labels = inferer.merge_tta_views(ensembler)
    expected_scores = torch.tensor([0.4, 0.9])
    torch.testing.assert_close(scores, expected_scores)
    assert labels.tolist() == [0, 2]


def test_completed_cascade_refit_starts_from_fresh_merge_settings(inferer, tmp_path):
    inferer.merge_mode = "cascade"
    inferer.merge_overrides = {"model_topk": 99}
    inferer.merge_settings = inferer.merge_overrides
    fresh = inferer.inference_params()
    write_fitted_plan(inferer, "batched_wbc_ensemble")
    inferer.read_merge_plan()
    loaded = inferer.inference_params()
    assert loaded["ensemble_nms_fn"] is batched_wbc_ensemble

    stage = tmp_path / "stage"
    states = stage / "states"
    states.mkdir(parents=True)
    gt = stage / "gt"
    gt.mkdir()
    ensembler = ensemble_one_object(inferer, [0, 2])
    ensembler.save_state(states, "case")
    np.savez(gt / "case_boxes_gt.npz", boxes=[BOX], classes=[2])
    cases = {"case": {"image": tmp_path / "case.nii.gz"}}
    inferer.open_merge_stage = Mock(return_value=(stage, cases, {1: 0, 2: 1, 3: 2}))
    inferer.save_states = None
    inferer.inferer = SimpleNamespace(sw_batch_size=1)
    inferer.run_name = "TEST"
    cascade = DetSegBBoxCascadeInferer.__new__(DetSegBBoxCascadeInferer)
    cascade.P = inferer
    cascade.validation_crops = Mock(side_effect=AssertionError("case already collected"))

    def sweep(case_ids, pred_dir, gt_dir, label_map, dusting_threshold):
        params = inferer.inference_params()
        assert params["ensemble_nms_fn"] is wbc_nms_no_label_ensemble
        assert params == fresh
        assert inferer.merge_plan is None
        return {"metric": "test", "score": 1.0}

    inferer.sweep = sweep
    cascade.fit_merge_plan()


def test_one_class_plan_rejects_label_free_merge(inferer):
    inferer.plan["fg_labels"] = [1]
    write_fitted_plan(inferer, "wbc_nms_no_label_ensemble")
    with pytest.raises(ValueError, match="ensemble_nms_fn=.*wbc_nms_no_label_ensemble"):
        inferer.read_merge_plan()
