"""fran specs/run_refactor/best_runs.md "Mnemonics" (a run's organ comes from best_runs membership or its saved
checkpoint mnemonic) and "Localiser resolution" (an unsupported localiser pair raises at start-up, before a model
loads) for the det3d CLIs' shared helpers and cascades.

Defects (audit 2026-11-28): `det3d/run/inference/_infer_common.py:50` read `configs["mnemonic"]`, absent from most
pinned checkpoints (KeyError); the det cascades checked the localiser pair only through fran's `infer()` resolver, so
`infer_cascade.py` / `infer_det.py` built with a TSL localiser loaded checkpoints first. Unit rows: the real
`resolve_localiser_labels` on synthetic pinned checkpoints (the TSL region table is a stub), and the real `DetSegBBoxCascadeInferer` /
`DetBBoxCascadeInferer` constructors with counting stubs at fran's checkpoint loaders.

best_runs.md Acceptance 10 (det part): both det cascades accept NVSEG-CT, prompt only the organ's labels and crop from
its map at the map's spacing; the CLI helper takes an NVSEG `--run-w`. The NVSEG network is a stub `predict_postprocess`
returning a 2 mm label map; the bundle's weights are a placeholder, never loaded.

MUTATION: `_infer_common` back to `canonical_mnemonic(...["configs"]["mnemonic"])` -> test_labels_from_membership reds
(KeyError 'mnemonic').
MUTATION: fran `CascadeInferer.extract_fg_bboxes` back to `get_patch_spacing(self.W.ckpt)` -> test_nvseg_det_cascades
reds (the placeholder weights are no FRAN checkpoint).
CONTROL: a FRAN localiser passes the pair check and reaches the first checkpoint load.
"""
from test_organ_keep_det import run_case


def test_labels_from_membership(tmp_path):
    """RUN-D is listed under lung and its checkpoint has no mnemonic: the non-bones branch gives the TSL regions."""
    out = run_case(tmp_path, """
from types import SimpleNamespace
import det3d.run.inference._infer_common as IC
IC.TotalSegmenterLabels = lambda: SimpleNamespace(label_region=[7, 8])  # its table reads the totalseg_meta dataset
write_run("RUN-N", plan("pn", "nodes", mode="source"))
write_run("RUN-D", dict(plan("pd", "lidc"), fg_labels=[1, 2]), arch="retinaunet")
path = Path(COMMON_PATHS["checkpoints_parent_folder"]) / "tproj" / "sub" / "RUN-D" / "checkpoints" / "last.ckpt"
state = torch.load(path, weights_only=False)
del state["datamodule_hyper_parameters"]["configs"]["mnemonic"]  # one hp dict shared with hyper_parameters
torch.save(state, path)
args = SimpleNamespace(run_w="RUN-N", run_p="RUN-D", localiser_labels=None, lung_localiser=False)
out = dict(labels=IC.resolve_localiser_labels(args))
""")
    assert out == {"labels": [7, 8]}


def test_unsupported_pair_raises_before_any_load(tmp_path):
    out = run_case(tmp_path, """
import fran.inference.cascade as C
from det3d.inference.cascade import DetBBoxCascadeInferer, DetSegBBoxCascadeInferer
LOADS = []


def stop(*args, **kwargs):
    LOADS.append(args)
    raise RuntimeError("checkpoint touched")


C.pinned_checkpoint = C.load_params = stop


def attempt(cls, run_w):
    before = len(LOADS)
    try:
        cls(run_w, "RUN-D", [1], PREDS.parent / "out", devices=[0], project_title="tproj")
    except Exception as e:
        return [type(e).__name__, str(e), len(LOADS) - before]


out = dict(seg=attempt(DetSegBBoxCascadeInferer, "TSL-3MM"), box=attempt(DetBBoxCascadeInferer, "TSL-3MM"),
           fran=attempt(DetSegBBoxCascadeInferer, "RUN-N"))
""")
    assert out == {
        "seg": ["ValueError", "localiser TSL:TSL-3MM unsupported for DetSegBBoxCascadeInferer; supported: ['FRAN', 'NVSEG']", 0],
        "box": ["ValueError", "localiser TSL:TSL-3MM unsupported for DetBBoxCascadeInferer; supported: ['FRAN', 'NVSEG']", 0],
        "fran": ["RuntimeError", "checkpoint touched", 1],
    }


def test_nvseg_det_cascades(tmp_path):
    """Both det cascades with NVSEG-CT: an NVSegInferer stage prompted with the lobes only, the crop is the lobe union
    of its 2 mm map at 2 mm; `resolve_localiser_labels` gives the organ's anatomy-table NVSEG labels."""
    out = run_case(tmp_path, """
import hashlib
import fran.inference.nvseg as N
from det3d.inference.cascade import DetBBoxCascadeInferer, DetSegBBoxCascadeInferer
import det3d.run.inference._infer_common as IC
bundle = Path(COMMON_PATHS["cold_storage_folder"]) / "pretrained/nvseg/ct"
bundle.mkdir(parents=True)
(bundle / "model.safetensors").write_bytes(b"weights")
(bundle / "MANIFEST.yaml").write_text(json.dumps({"weights": "model.safetensors", "sha256": hashlib.sha256(b"weights").hexdigest()}))
channels = {"0": "background", "5": "right kidney", "28": "left lung upper lobe", "29": "left lung lower lobe",
            "30": "right lung upper lobe", "31": "right lung middle lobe", "32": "right lung lower lobe"}
(bundle / "metadata.json").write_text(json.dumps({"network_data_format": {
    "inputs": {"image": {"spatial_shape": [96, 96, 96]}}, "outputs": {"pred": {"channel_def": channels}}}}))
N.Project = H.Project
lm = torch.zeros(1, 40, 40, 40, dtype=torch.uint8)
lm[0, 5:15, 5:15, 5:15] = 28
lm[0, 5:15, 25:35, 5:15] = 29
lm[0, 25:35, 25:35, 25:35] = 5
loc_map = MetaTensor(lm, affine=torch.diag(torch.tensor([2.0, 2.0, 2.0, 1.0])))
prompts = []
N.NVSegInferer.predict_postprocess = lambda self, data: prompts.append(list(self.label_prompt)) or [{"pred": loc_map}]
write_run("RUN-D", dict(plan("pd", "lidc"), fg_labels=[1, 2]), arch="retinaunet")
reference = [[s.start, s.stop] for s in H.bbox_from_localiser_pred({"pred": loc_map}, [28, 29, 30, 31, 32], [2.0, 2.0, 2.0], "lung")]
args = SimpleNamespace(run_w="NVSEG-CT", run_p="RUN-D", localiser_labels=None, lung_localiser=False)
labels = IC.resolve_localiser_labels(args)
out = dict(labels=labels, reference=reference)
for cls in (DetSegBBoxCascadeInferer, DetBBoxCascadeInferer):
    En = cls("NVSEG-CT", "RUN-D", labels, PREDS.parent / "out", devices=[0], project_title="tproj")
    bbox = En.extract_fg_bboxes([{"image": MetaTensor(torch.zeros(1), meta={"filename_or_obj": str(PREDS.parent / "lidc_001.nii.gz")})}])[0]
    out[cls.__name__] = dict(stage=type(En.W).__name__, names=En.W.labels, bbox=[[s.start, s.stop] for s in bbox])
out["prompts"] = prompts
""")
    lobes = [28, 29, 30, 31, 32]  # anatomy.NVSEG.ids("lung")
    assert out["labels"] == lobes
    assert out["prompts"] == [lobes, lobes]
    names = ["left lung upper lobe", "left lung lower lobe", "right lung upper lobe", "right lung middle lobe",
             "right lung lower lobe"]
    for name in ("DetSegBBoxCascadeInferer", "DetBBoxCascadeInferer"):
        assert out[name] == {"stage": "NVSegInferer", "names": names, "bbox": out["reference"]}, name
