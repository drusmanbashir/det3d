"""The Retina U-Net cascade takes plan_train.use_nn_inference from the checkpoint when its argument is None (absent:
True); an explicit argument overrides it. The RetinaNet cascade never reads it. Stubbed checkpoint and inferers."""
import pytest

import det3d.inference.cascade as cascade
from det3d.inference.patch import RetinaNetInferer, RetinaUNetInferer


class Built:
    def __init__(self, **settings):
        self.settings = settings


class StubNNDet(Built):
    pass


class StubRetinaUNet(Built, RetinaUNetInferer):
    pass


class StubRetinaNet(Built, RetinaNetInferer):
    pass


def _inferer(cls, patch_cls, plan_train, use_nn_inference, monkeypatch):
    monkeypatch.setattr(cascade, "pinned_checkpoint", lambda run: f"/ckpt/{run}.ckpt")
    monkeypatch.setattr(cascade, "RetinaUNetNNDetInferer", StubNNDet)
    inf = cls.__new__(cls)
    monkeypatch.setattr(cls, "PatchInfererCls", patch_cls)
    inf.bs = 3
    inf.use_nn_inference = use_nn_inference
    inf.params = {"configs": {"plan_train": plan_train}}
    inf.run_p = "RUN-P"
    inf.mirror_axes = None
    inf.output = None
    inf.project_title = "lidc"
    inf.devices = [0]
    inf.patch_overlap = None
    inf.safe_mode = False
    inf.debug = False
    inf.save_views = False
    return inf


@pytest.mark.parametrize("plan_train, use_nn_inference, expected", [
    ({"use_nn_inference": True}, None, StubNNDet),
    ({}, None, StubNNDet),
    ({"use_nn_inference": False}, None, StubRetinaUNet),
    ({"use_nn_inference": False}, True, StubNNDet),
    ({"use_nn_inference": True}, False, StubRetinaUNet),
])
def test_retina_unet_cascade(monkeypatch, plan_train, use_nn_inference, expected):
    inf = _inferer(cascade.DetSegBBoxCascadeInferer, StubRetinaUNet, plan_train, use_nn_inference, monkeypatch)
    patch = inf.setup_patch_inferer()
    assert type(patch) is expected
    assert inf.use_nn_inference is (expected is StubNNDet)


def test_retinanet_cascade_ignores_field(monkeypatch):
    inf = _inferer(cascade.DetBBoxCascadeInferer, StubRetinaNet, {"use_nn_inference": True}, None, monkeypatch)
    patch = inf.setup_patch_inferer()
    assert type(patch) is StubRetinaNet
    assert patch.settings["bs"] == 3
    assert "use_nn_inference" not in patch.settings
