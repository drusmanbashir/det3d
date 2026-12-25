"""det3d mirror TTA follows fran's contract (mirror_axes, save_views, TTA_VIEWS_KEY) without changing its results.

Goldens: tests/unit/inference/fixtures/tta_golden_59c3b80.npz, captured at det3d 59c3b80 (before the refactor) from
RetinaUNetInferer.predict_inner on tta_toy (tied scores, position-sensitive seg) for inference_tta 0 / 4 / 8, plus
that version's export_mirror_views output (views in nnDetection get_tta_transforms order).

Rows: (a) merged boxes, scores, labels and stitched seg equal the golden for mirror axes () / (0, 1) / (0, 1, 2);
(b) with save_views the views arrive in fran's mirror_view_combos order under TTA_VIEWS_KEY / pred_view_boxes, each
equal to the golden view of the same flips, and the merged result is unchanged; (c) checkpoint mapping:
inference_tta alone, inference_mirror_axes alone, both agreeing, both disagreeing (raises), unsupported axes (raises).
MUTATION: feed the ensembler slots in fran order -> row (a) reds at axes (0, 1, 2) (tied scores reorder); drop the
reorder of saved views -> row (b) reds.
"""
from pathlib import Path

import pytest
import torch

from det3d.inference.patch import RetinaUNetInferer, RetinaUNetNNDetInferer
from fran.inference.helpers import TTA_VIEWS_KEY, mirror_view_combos
from tta_toy import SHAPE, ToyTieNet, volume

def load_golden(path):  #AI
    """{n: {key: tensor, "mirror_segmentations": [tensor], "mirror_boxes": [(boxes, scores, labels)]}}."""
    import numpy as np

    flat = np.load(path)
    golden = {}
    for name in flat.files:
        n, key, *rest = name.split("/")
        case = golden.setdefault(int(n), {"mirror_segmentations": {}, "mirror_boxes": {}})
        value = torch.from_numpy(flat[name])
        if not rest:
            case[key] = value
        elif key == "mirror_segmentations":
            case[key][int(rest[0])] = value
        else:
            case[key].setdefault(int(rest[0]), {})[int(rest[1])] = value
    for case in golden.values():
        case["mirror_segmentations"] = [case["mirror_segmentations"][t] for t in sorted(case["mirror_segmentations"])]
        case["mirror_boxes"] = [tuple(v[i] for i in sorted(v)) for _, v in sorted(case["mirror_boxes"].items())]
    return golden


GOLDEN = load_golden(Path(__file__).parent / "fixtures" / "tta_golden_59c3b80.npz")
AXES = {0: (), 4: (0, 1), 8: (0, 1, 2)}
NNDET_ORDER = {4: [(), (0,), (1,), (0, 1)], 8: [(), (0,), (1,), (0, 1), (2,), (0, 2), (1, 2), (0, 1, 2)]}


def inferer(axes, save_views=False):  #AI
    cls = RetinaUNetNNDetInferer if axes else RetinaUNetInferer
    inf = cls.__new__(cls)
    if axes:
        inf.plan = {"fg_labels": [1]}
        inf.merge_settings = {}
    inf.model = type("M", (), {"net": ToyTieNet()})()
    inf.states = [{}]
    inf.loaded_state = None
    inf.model.load_state_dict = lambda state: None
    inf.model.eval = lambda: None
    inf.model.plan = {"patch_size": (12, 14, 10)}
    inf.model.net.parameters = lambda: iter([torch.zeros(1)])
    inf.mirror_axes = axes
    inf.save_views = save_views
    spatial = tuple(slice(0, s) for s in SHAPE)
    inf.inferer = lambda inputs, network, device=None: network(inputs, [(slice(None), slice(None)) + spatial])
    vol = volume()
    inf.image_on_model_device = lambda batch, device: vol[0]
    return inf, vol


@pytest.mark.parametrize("n", [0, 4, 8])
def test_merged_result_matches_golden(n):
    inf, vol = inferer(AXES[n])
    batch = inf.predict_inner({"image": vol})
    for key in ("stitched_seg", "merged_boxes", "merged_scores", "merged_labels"):
        assert torch.equal(batch[key], GOLDEN[n][key]), (n, key)


@pytest.mark.parametrize("n", [4, 8])
def test_saved_views_in_fran_order(n):
    inf, vol = inferer(AXES[n], save_views=True)
    batch = inf.predict_inner({"image": vol})
    for key in ("stitched_seg", "merged_boxes", "merged_scores", "merged_labels"):
        assert torch.equal(batch[key], GOLDEN[n][key]), (n, key)
    combos = mirror_view_combos(AXES[n])
    classes = GOLDEN[n]["stitched_seg"].shape[1]
    views = batch[TTA_VIEWS_KEY]
    assert views.shape[1] == len(combos) * classes
    for v, combo in enumerate(combos):
        t = NNDET_ORDER[n].index(combo)
        assert torch.equal(views[:, v * classes:(v + 1) * classes], GOLDEN[n]["mirror_segmentations"][t]), combo
        for got, want in zip(batch["pred_view_boxes"][v], GOLDEN[n]["mirror_boxes"][t]):
            assert torch.equal(got, want), combo


def test_checkpoint_mapping():
    resolve = RetinaUNetNNDetInferer.resolve_mirror_axes
    inf = RetinaUNetNNDetInferer.__new__(RetinaUNetNNDetInferer)
    assert resolve(inf, {"inference_tta": 8}) == (0, 1, 2)
    assert resolve(inf, {"inference_tta": 4}) == (0, 1)
    assert resolve(inf, {}) == () and resolve(inf, {"inference_tta": None}) == ()
    assert resolve(inf, {"inference_mirror_axes": (0, 1, 2)}) == (0, 1, 2)
    assert resolve(inf, {"inference_tta": 8, "inference_mirror_axes": (0, 1, 2)}) == (0, 1, 2)
    with pytest.raises(ValueError, match="disagree"):
        resolve(inf, {"inference_tta": 4, "inference_mirror_axes": (0, 1, 2)})
    with pytest.raises(ValueError, match="supported"):
        resolve(inf, {"inference_mirror_axes": (2,)})
