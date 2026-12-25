"""TTA must follow nnDetection's order: reduce each mirror view (topk/clip/NMS), then WBC across views.

MUTATION: pool the views into one weighted NMS (the old merge_tile_boxes path) and the TTA-on test fails.
CONTROL: TTA off still equals merge_tile_boxes on the single view.
"""

from contextlib import nullcontext
from types import SimpleNamespace

from det3d.inference.mirror_tta import MIRROR_AXES_BY_TTA
import pytest
import torch

import nndet.compat  # noqa: F401
from nndet.inference.ensembler.detection import BoxEnsemblerSelective
from nndet.inference.transforms import get_tta_transforms

from det3d.inference.patch import RetinaUNetInferer, RetinaUNetNNDetInferer

SHAPE = (24, 28, 20)
OBJECT = (slice(8, 14), slice(10, 19), slice(5, 9))


class ToyNet(torch.nn.Module):  #AI
    """Detects the nonzero block plus one weaker off-centre box; boxes are nnDetection xyxyzz, tile-local."""

    topk_candidates = 1000
    detections_per_img = 25
    remove_small_boxes = 0.0

    def inference_step(self, data, **_):
        mask = data[0, 0] > 0.5
        idx = mask.nonzero().float()
        lo, hi = idx.min(0).values, idx.max(0).values
        box = torch.stack([lo[0], lo[1], hi[0], hi[1], lo[2], hi[2]])
        shifted = box + torch.tensor([1.0, 0, 1, 0, 0, 0])
        boxes = torch.stack([box, shifted])
        return {
            "pred_boxes": [boxes],
            "pred_scores": [torch.tensor([0.9, 0.4])],
            "pred_labels": [torch.zeros(2)],
            "pred_seg": data.clone(),
        }


def make_inferer(num_tta, cls=RetinaUNetInferer):  #AI
    inf = cls.__new__(cls)
    net = ToyNet()
    net.register_parameter("anchor", torch.nn.Parameter(torch.zeros(1)))
    inf.states = [net.state_dict()]
    inf.loaded_state = None
    inf.model = SimpleNamespace(net=net, load_state_dict=net.load_state_dict, plan={"patch_size": SHAPE}, eval=net.eval)
    if cls is RetinaUNetNNDetInferer:
        inf.plan = {"fg_labels": [1]}
        inf.merge_settings = {}
    inf.mirror_axes = MIRROR_AXES_BY_TTA[num_tta]
    inf.save_views = False
    spatial = tuple(slice(0, s) for s in SHAPE)
    inf.inferer = lambda inputs, network, device=None: network(inputs, [(slice(None), slice(None)) + spatial])
    return inf


def volume():  #AI
    vol = torch.zeros(1, 1, *SHAPE)
    vol[(0, 0) + OBJECT] = 1.0
    return vol


def reference(vol, params):  #AI
    """nnDetection's own ensembler fed per view exactly as Predictor.predict_tiles does."""
    parameters = BoxEnsemblerSelective.get_default_parameters()
    parameters.update(params)
    ens = BoxEnsemblerSelective(properties={"shape": SHAPE}, parameters=parameters)
    net = ToyNet()
    transforms, inverses = get_tta_transforms(8, True)
    for t, (tf, inv) in enumerate(zip(transforms, inverses)):
        ens.add_model(name=f"model0_t{t}", model_weight=1.0)
        result = inv(**net.inference_step(tf(data=vol)["data"]))
        ens.process_batch(result=result, batch={"tile_origin": [[0], [0], [0]], "data": vol})
    parts = [ens.process_model(n) for n in ens.model_results]
    return ens.process_ensemble(*[[p[i] for p in parts] for i in range(4)])


def test_tta_on_matches_nndet_ensembler():  #AI
    from det3d.geometry.nndet_boxes import from_nndet

    vol = volume()
    inf = make_inferer(8, RetinaUNetNNDetInferer)
    _, boxes, scores, labels = inf.run_swi(vol, {"image": vol})
    ref_b, ref_s, ref_l = reference(vol, inf.inference_params())
    assert torch.equal(boxes, from_nndet(ref_b))
    assert torch.equal(scores, ref_s)
    assert torch.equal(labels, ref_l.long())
    assert boxes.shape[0] >= 1


@torch.inference_mode()
@pytest.mark.parametrize("save_views", [False, True])
def test_two_folds_stitch_probabilities_and_merge_all_mirrors_once(save_views):
    inf = make_inferer(8, RetinaUNetNNDetInferer)
    inf.save_views = save_views
    inf.states = [{"anchor": torch.tensor([score])} for score in (0.25, 0.75)]
    net = inf.model.net
    predict = net.inference_step
    calls = []

    def step(data):
        result = predict(data)
        result["pred_seg"] = data * net.anchor
        return result

    def capture(merge):
        calls.append(list(merge.model_results))
        return RetinaUNetNNDetInferer.merge_tta_views(inf, merge)

    net.inference_step = step
    inf.merge_tta_views = capture
    vol = volume()
    batch = {"image": vol}
    seg, boxes, scores, labels = inf.run_swi(vol, batch)
    if save_views:
        assert len(batch["pred_view_boxes"]) == 8
    expected = [f"model{m}_t{t}" for m in range(2) for t in range(8)]
    assert calls == [expected]
    assert torch.equal(seg, vol * 0.5)
    assert len(boxes) == len(scores) == len(labels) > 0


def test_tta_off_unchanged():  #AI
    vol = volume()
    inf = make_inferer(0)
    _, boxes, scores, labels = inf.run_swi(vol, {"image": vol})
    pred = ToyNet().inference_step(vol)
    acc = [{
        "boxes": pred["pred_boxes"][0],
        "scores": pred["pred_scores"][0],
        "labels": pred["pred_labels"][0],
        "weights": inf.box_tile_weight(pred["pred_boxes"][0], SHAPE),
    }]
    exp_b, exp_s, exp_l = inf.merge_tile_boxes(acc, SHAPE)
    assert torch.equal(boxes, exp_b) and torch.equal(scores, exp_s) and torch.equal(labels, exp_l)


def test_saved_mirror_predictions_are_unflipped_and_boxes_are_unchanged():
    vol = volume()
    inf = make_inferer(4, RetinaUNetNNDetInferer)
    inf.image_on_model_device = lambda batch, device: vol[0]
    original_step = inf.model.net.inference_step

    def position_sensitive_step(data):
        prediction = original_step(data)
        prediction["pred_seg"] = vol.clone()
        return prediction

    inf.model.net.inference_step = position_sensitive_step
    standard = inf.predict_inner({"image": vol})
    inf.save_views = True
    exported = inf.predict_inner({"image": vol})

    from fran.inference.helpers import TTA_VIEWS_KEY

    views = exported[TTA_VIEWS_KEY].chunk(4, dim=1)  # fran order: none, x, y, xy
    assert len(views) == len(exported["pred_view_boxes"]) == 4
    assert torch.equal(views[0], vol)
    assert torch.equal(views[1], vol.flip((2,)))
    assert torch.equal(views[2], vol.flip((3,)))
    assert torch.equal(views[3], vol.flip((2, 3)))
    for key in ("stitched_seg", "merged_boxes", "merged_scores", "merged_labels"):
        assert torch.equal(standard[key], exported[key])


def test_single_tile_identity_slot_applies_merge_settings():
    from det3d.geometry.nndet_boxes import from_nndet

    inf = make_inferer(0, RetinaUNetNNDetInferer)
    inf.merge_settings = {"model_score_thresh": 0.8}
    vol = volume()
    raw = inf.model.net.inference_step(vol)

    result = inf.predict_inner({"image": vol})
    assert "merged_boxes" in result, "one identity slot bypassed fitted box merging"
    torch.testing.assert_close(result["merged_boxes"], from_nndet(raw["pred_boxes"][0][:1]))
    torch.testing.assert_close(result["merged_scores"], torch.tensor([0.9]))
    torch.testing.assert_close(result["stitched_seg"], vol)


@pytest.mark.parametrize("kwargs", [{"mirror_axes": (0, 1)}, {"save_views": True}])
def test_plain_inferer_rejects_mirrors_and_saved_views(kwargs):
    with pytest.raises(ValueError, match="RetinaUNetNNDetInferer"):
        RetinaUNetInferer("stub", **kwargs)


@pytest.mark.parametrize("planned", [False, True])
def test_oom_retry_starts_with_a_fresh_merge(monkeypatch, planned):
    inf = make_inferer(0)
    inf.run_name = "stub"
    inf.gpu = torch.device("cpu")
    vol = volume()
    original_inferer = inf.inferer

    class FailAfterFirstTile:
        sw_batch_size = 2
        device = torch.device("cpu")

        def __call__(self, inputs, network, device=None):
            seg = original_inferer(inputs, network, device)
            if self.sw_batch_size == 2:
                raise torch.cuda.OutOfMemoryError("stub")
            return seg

    inf.inferer = FailAfterFirstTile()
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    if planned:
        inf.prepare_for_cascade()
        inf.memory_plan = lambda image: (2, inf.gpu, 0)
        inf.log_memory = lambda *args: None
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
        monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    finish_merge = inf.finish_merge
    sizes = []

    def record_merge(merge, spatial, seg, batch):
        sizes.append(len(merge))
        return finish_merge(merge, spatial, seg, batch)

    inf.finish_merge = record_merge
    seg, boxes, scores, labels = inf.run_swi_fitting(vol, {"image": vol})
    assert sizes == [1]
    assert inf.inferer.sw_batch_size == (2 if planned else 1)
    assert torch.equal(seg, vol)
    assert len(boxes) == len(scores) == len(labels) > 0
