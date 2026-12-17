from inspect import signature
from unittest.mock import Mock, patch

import pytest
from det3d.trainers.trainerdet import TrainerDet
from fran.trainers.trainer import Trainer


@pytest.mark.parametrize("interval", [None, 15, 0.2])
def test_permanent_checkpoint_interval_is_inherited(interval):
    trainer = object.__new__(TrainerDet)
    trainer.D = Mock()
    key = "permanent_checkpoint_every_n_epochs"
    kwargs = {} if interval is None else {key: interval}
    parent_signature = signature(Trainer.setup)
    with patch.object(Trainer, "setup", autospec=True) as setup:
        trainer.setup(**kwargs)

    forwarded = setup.call_args.kwargs
    if interval is None:
        assert key not in forwarded
        assert parent_signature.parameters[key].default == 0.25
    else:
        assert forwarded[key] is interval


@pytest.mark.parametrize("rank_zero, arch, staged", [(True, "retinaunet", True), (False, "retinaunet", False),
                                                     (True, "retinanet", False)])
def test_fit_runs_merge_plan_stage_on_last_checkpoint(tmp_path, rank_zero, arch, staged):
    """inference_run.md Merge plan: the training job runs the stage after `fit` on its own device (rank 0,
    Retina U-Net). MUTATION: drop the stage call from TrainerDet.fit -> the first row reds."""
    from types import SimpleNamespace

    trainer = object.__new__(TrainerDet)
    trainer.configs = {"model_params": {"arch": arch}}
    trainer.project = SimpleNamespace(project_title="lidc")
    last = tmp_path / "RUN" / "checkpoints" / "last.ckpt"
    trainer.trainer = SimpleNamespace(is_global_zero=rank_zero,
                                      checkpoint_callback=SimpleNamespace(dirpath=str(last.parent)),
                                      strategy=SimpleNamespace(root_device=SimpleNamespace(type="cuda", index=1)))
    built = []

    class Inferer:
        def __init__(self, run, **kwargs):
            built.append((run, kwargs))

        def merge_plan_stage(self, case_ids=None):
            built.append(("merge_plan_stage", case_ids))
            return {"mode": "cascade"}

        def winners_path(self, mode):
            built.append(("winners_path", mode))
            folder = last.parent / "inference_plans"
            path = folder / f"last_{mode}.json"
            return path

    with patch.object(Trainer, "fit", autospec=True) as fit, patch("det3d.inference.patch.RetinaUNetNNDetInferer", Inferer):
        trainer.fit(ckpt_path="resume.ckpt")
    assert fit.call_args.kwargs == {"ckpt_path": "resume.ckpt"}
    expected = []
    if staged:
        kwargs = dict(project_title="lidc", devices=[1], ckpt=last)
        expected = [("RUN", kwargs), ("merge_plan_stage", None), ("winners_path", "cascade")]
    assert built == expected
