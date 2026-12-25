"""Full-scan output, completion and checkpoint routing through the public inference entry points."""

import pytest

from test_nndet_settings import SOTA_MERGE
from test_organ_keep_det import run_case


SCAN = """
import nibabel as nib
from det3d.geometry.nndet_boxes import to_nndet
from det3d.inference.lbd_pt import full_volume_bounding_box
from det3d.inference.patch import RetinaNetInferer, RetinaUNetInferer, RetinaUNetNNDetInferer
from fran.inference.cascade import img_bbox_collated
from monai.apps.detection.utils.box_selector import BoxSelector


class StubNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.box_selector = BoxSelector()
        self.calls = 0

    def xyz_box(self):
        coords = [4, 4, 6, 13, 13, 11] if WITH_VIEWS else [3, 2, 3, 11, 10, 8]
        return torch.tensor([coords], dtype=torch.float32)

    def inference_step(self, image):
        self.calls += 1
        box = self.xyz_box()
        native = to_nndet(box)
        foreground = image[:, :1]
        background = 1 - foreground
        scores = torch.cat([background, foreground], dim=1)
        return dict(pred_boxes=[native], pred_labels=[torch.zeros(1, dtype=torch.long)],
                    pred_scores=[torch.tensor([0.9])], pred_seg=scores)

    def set_sliding_window_inferer(self, **settings):
        pass

    def forward(self, images, use_inferer):
        self.calls += 1
        return [dict(box=self.xyz_box(), label=torch.zeros(1, dtype=torch.long),
                     label_scores=torch.tensor([0.9]))]


def cpu_loader(loader, move_to_device):
    return loader


def prepare_model(self):
    net = StubNet()
    self.states = [net.state_dict()]
    self.loaded_state = self.states[0]
    self.model = SimpleNamespace(net=net, detector=net, parameters=net.parameters, load_state_dict=net.load_state_dict,
                                 eval=net.eval, plan=self.plan, val_patch_size=self.plan["patch_size"])
    self.fabric = SimpleNamespace(setup_dataloaders=cpu_loader)


def cpu_memory_plan(self, image, predict):
    result = predict(image)
    return result


B.BaseInferer.prepare_model = prepare_model
B.BaseInferer.run_with_memory_plan = cpu_memory_plan
root = PREDS.parent
root.mkdir()
source = root / "lidc_001.nii.gz"
affine = np.array([[0, -3, 0, 20], [2, 0, 0, -8], [0, 0, 4, 5], [0, 0, 0, 1]])
scan = np.zeros((6, 7, 5), dtype=np.float32)
scan[2:4, 2:5, 2:4] = 1
nib.save(nib.Nifti1Image(scan, affine), source)
train = plan("pd", "lidc", mode="source", fg_labels=[1])
train["spacing"] = [1, 1.5, 2]
train["patch_size"] = [16, 16, 16]
train["intensity_properties"] = {"percentile_00_5": 0, "percentile_99_5": 1}
ARCH = "retinanet" if CLASS == "RetinaNetInferer" else "retinaunet"
write_run("RUN-D", train, arch=ARCH)
cls = globals()[CLASS]
axes = (0, 1) if WITH_VIEWS else ()
output = root / "out"
det = cls("RUN-D", output=output, devices="cpu", save=True, mirror_axes=axes, save_views=WITH_VIEWS)
if WITH_VIEWS:
    merge = det.winners_path()
    merge.parent.mkdir()
    merge.write_text(json.dumps(dict(mode="whole-scan", checkpoint_sha256=det.checkpoint_sha256,
                                     tile_settings=det.tile_settings, parameters=MERGE_PARAMETERS)))

paths = det.run([source])
sidecar = output / "lidc" / "lidc_001.json"
assert sidecar.is_file(), "standalone run must save the detection sidecar"
payload = json.loads(sidecar.read_text())
expected = [1.25, 1.25, 1.75, 5.25, 5.25, 4.25]
world = [4.25, -5.5, 12, 16.25, 2.5, 22]
if WITH_VIEWS:
    expected = [1.25, 0.75, 1.75, 5.75, 5.25, 4.25]
    world = [4.25, -5.5, 12, 17.75, 3.5, 22]
assert payload["source_image"] == str(source)
assert payload["localiser_run"] == ""
assert payload["lbd_bounding_box"][1:] == [[0, 6], [0, 7], [0, 5]]
np.testing.assert_allclose(payload["affine"], affine)
np.testing.assert_allclose(payload["predictions"][0]["bbox_voxel_full"], expected, atol=1e-5)
np.testing.assert_allclose(payload["predictions"][0]["bbox_world"], world, atol=1e-5)
roi = sidecar.with_suffix(".mrk.json")
points = sidecar.with_name("lidc_001_points.mrk.json")
assert len(json.loads(roi.read_text())["markups"]) == 1
assert len(json.loads(points.read_text())["markups"][0]["controlPoints"]) == 1
if ARCH == "retinaunet":
    assert paths == [output / "lidc" / source.name]
    seg = nib.load(paths[0])
    np.testing.assert_allclose(seg.affine, affine)
    np.testing.assert_array_equal(seg.get_fdata().squeeze(), scan)
else:
    assert paths == [sidecar]

if WITH_VIEWS:
    views = output / "tta_views" / "lidc_001"
    names = det.view_names()
    assert len(names) == 4
    for name in names:
        view = output / "lidc" / f"lidc_001_view_{name}.json"
        pred = json.loads(view.read_text())["predictions"][0]
        np.testing.assert_allclose(pred["bbox_voxel_full"], expected, atol=1e-5)
        np.testing.assert_allclose(pred["bbox_world"], world, atol=1e-5)
        assert view.with_suffix(".mrk.json").is_file()
        assert view.with_name(f"{view.stem}_points.mrk.json").is_file()
        prob = nib.load(views / f"view_{name}.nii.gz")
        np.testing.assert_allclose(prob.affine, affine)
        assert prob.shape == (6, 7, 5, 2)

rerun = cls("RUN-D", output=output, devices="cpu", save=True, mirror_axes=axes, save_views=WITH_VIEWS)
if WITH_VIEWS:
    saved_plan = merge.read_text()
    merge.unlink()
assert rerun.run([source]) == paths
assert not hasattr(rerun, "model"), "a completed input must skip model setup"
if WITH_VIEWS:
    merge.write_text(saved_plan)
assert rerun.run([source], overwrite=True) == paths
assert rerun.model.net.calls > 0

crop_output = root / "crop_predictions"
detector = cls("RUN-D", output=crop_output, devices="cpu", save=False, mirror_axes=axes, save_views=WITH_VIEWS)
detector.prepare_for_cascade()
if WITH_VIEWS:
    record = json.loads(merge.read_text())
    record["mode"] = "cascade"
    detector.winners_path().write_text(json.dumps(record))
    detector.setup()
    assert detector.merge_plan["mode"] == "cascade"
data = detector.load_images([source])
image = data[0]["image"]
extent = full_volume_bounding_box(image)
bbox = [extent[0], slice(30, 36), slice(40, 47), slice(50, 55)]
data[0]["bounding_box"] = bbox
pred, = detector.predict_postprocess(data, collate_fn=img_bbox_collated)
assert pred["pred_box"].shape == (1, 6)
crop_shape = torch.tensor(image.shape)
assert torch.all(pred["pred_box"][0, 3:] <= crop_shape), "the crop offset belongs to the cascade"
assert not crop_output.exists()
out = True
"""


FOLDS = """
import nibabel as nib
from det3d.geometry.nndet_boxes import to_nndet
from det3d.inference.patch import RetinaNetInferer, RetinaUNetInferer
from monai.apps.detection.utils.box_selector import BoxSelector


class FoldNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.box_selector = BoxSelector()

    def xyz_box(self):
        shift = 4 * float(self.weight)
        return torch.tensor([[shift, 0, 0, shift + 3, 3, 3]])

    def inference_step(self, image):
        foreground = torch.full_like(image[:, :1], 3 * float(self.weight))
        scores = torch.cat([torch.ones_like(foreground), foreground], dim=1)
        return dict(pred_boxes=[to_nndet(self.xyz_box())], pred_labels=[torch.zeros(1, dtype=torch.long)],
                    pred_scores=[torch.tensor([0.9])], pred_seg=scores)

    def set_sliding_window_inferer(self, **settings):
        pass

    def forward(self, images, use_inferer):
        return [dict(box=self.xyz_box(), label=torch.zeros(1, dtype=torch.long), label_scores=torch.tensor([0.9]))]


def prepare_model(self):
    net = FoldNet()
    self.states = [{"weight": torch.tensor([float(fold)])} for fold in range(len(self.runs))]
    net.load_state_dict(self.states[0])
    self.loaded_state = self.states[0]
    self.model = SimpleNamespace(net=net, detector=net, parameters=net.parameters, load_state_dict=net.load_state_dict,
                                 eval=net.eval, plan=self.plan, val_patch_size=self.plan["patch_size"])
    self.fabric = SimpleNamespace(setup_dataloaders=lambda loader, move_to_device: loader)


B.BaseInferer.prepare_model = prepare_model
B.BaseInferer.run_with_memory_plan = lambda self, image, predict: predict(image)
root = PREDS.parent
root.mkdir()
source = root / "lidc_001.nii.gz"
nib.save(nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), np.eye(4)), source)
train = plan("pd", "lidc", mode="source", fg_labels=[1])
train["intensity_properties"] = {"percentile_00_5": 0, "percentile_99_5": 1}
ARCH = "retinanet" if CLASS == "RetinaNetInferer" else "retinaunet"
for run in ("RUN-A", "RUN-B"):
    write_run(run, train, arch=ARCH)
output = root / "out"
det = globals()[CLASS](("RUN-A", "RUN-B"), output=output, devices="cpu", save=True)
paths = det.run([source])
payload = json.loads((output / "lidc" / "lidc_001.json").read_text())
out = dict(boxes=len(payload["predictions"]))
if ARCH == "retinaunet":
    out["foreground"] = int(nib.load(paths[0]).get_fdata().sum())
"""


@pytest.mark.parametrize("cls", ["RetinaNetInferer", "RetinaUNetInferer"])
def test_fold_ensemble_pools_every_fold(tmp_path, cls):
    """Fold 0 predicts one box and no foreground, fold 1 a disjoint box and strong foreground: the ensemble keeps
    both boxes and Retina U-Net segments the whole scan from the fold mean."""
    out = run_case(tmp_path, f"CLASS = {cls!r}\n" + FOLDS)
    assert out["boxes"] == 2
    if cls == "RetinaUNetInferer":
        assert out["foreground"] == 512


@pytest.mark.parametrize("cls", ["RetinaNetInferer", "RetinaUNetInferer", "RetinaUNetNNDetInferer"])
def test_full_scan_run(tmp_path, cls):
    views = cls == "RetinaUNetNNDetInferer"
    setup = f"CLASS = {cls!r}\nWITH_VIEWS = {views!r}\nMERGE_PARAMETERS = {SOTA_MERGE!r}\n"
    assert run_case(tmp_path, setup + SCAN)


def test_resolve_full_scan_detectors(tmp_path):
    result = run_case(tmp_path, """
from fran.run.inference import infer
from fran.inference.helpers import Localiser

source = plan("pd", "lidc", mode="source", fg_labels=[1])
plain = dict(source, use_nn_inference=False)
localised = dict(source, mode="lbd")
infer.resolve_localiser = lambda organ, localiser, fetch_hpc: Localiser("FRAN", "RUN-N", [1])
out = []
for arch, training_plan in [("retinaunet", source), ("retinaunet", plain), ("retinaunet", localised),
                            ("retinanet", source), ("unet", source)]:
    write_run("RUN-D", training_plan, arch=arch)
    infer.load_params.cache_clear()
    spec = infer.resolve_inference_spec(run="RUN-D")
    out.append(spec.inferer_cls.__name__)
    if arch.startswith("retina") and training_plan["mode"] == "source":
        detector = infer.build_inferer(spec, devices="cpu", output=PREDS, safe_mode=False)
        assert type(detector) is spec.inferer_cls
""")
    assert result == [
        "RetinaUNetNNDetInferer",
        "RetinaUNetInferer",
        "DetSegBBoxCascadeInferer",
        "RetinaNetInferer",
        "BaseInferer",
    ]


def test_multi_gpu_returns_final_paths_in_input_order(tmp_path):
    result = run_case(tmp_path, """
from unittest.mock import Mock
from fran.run.inference import infer

train = plan("pd", "lidc", mode="source", fg_labels=[1])
write_run("RUN-D", train, arch="retinanet")
spec = infer.resolve_inference_spec(run="RUN-D")
infer.ray_workers = Mock()
B.BaseInferer.prepare_model = Mock(side_effect=AssertionError("planning must not load a model"))
inputs = [Path(f"lidc_{case}.nii.gz") for case in (3, 1, 2)]
paths = infer.run_multi_gpu(spec, inputs, Path("out"), [0, 1], [2, 1], 1, False, {"safe_mode": False})
out = [str(path) for path in paths]
""")
    assert result == ["out/lidc/lidc_3.json", "out/lidc/lidc_1.json", "out/lidc/lidc_2.json"]
