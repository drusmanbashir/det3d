"""`last.ckpt` of a finished TrainerDet run: final-epoch weights without a tail, DetectionTail's average with one.

Callbacks come from the real `TrainerDet.init_cbs` (fran `LastCheckpoint` first; an enabled tail sets
`save_last=False` on every ModelCheckpoint and DetectionTail owns last.ckpt).
MUTATION: `LastCheckpoint.on_train_end` saves without honouring `save_last` -> the tail row reds (raw weights
overwrite the average).
"""
import lightning.pytorch as pl
import pytest
import torch
from lightning.pytorch.callbacks import LearningRateMonitor
from torch.utils.data import DataLoader

from det3d.managers.det_schedule import DetectionTail
from det3d.trainers.trainerdet import TrainerDet
from fran.callback.modelcheckpoint import LastCheckpoint
from fran.callback.throughput import ThroughputMonitor

EPOCHS = 5


class Probe(pl.LightningModule):
    """val0_metric falls every epoch, so the top-2 callback keeps epochs 0 and 1 only."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(1, 1)
        self.starts = []

    def on_train_epoch_start(self):
        self.starts.append({k: v.detach().clone() for k, v in self.state_dict().items()})

    def training_step(self, batch, batch_idx):
        return self.model(torch.ones(1, 1)).sum()

    def validation_step(self, batch, batch_idx):
        self.log("val0_metric", -float(self.current_epoch))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=.1)


def det_callbacks(fraction):
    owner = TrainerDet.__new__(TrainerDet)
    owner.debug = False
    owner.debug_tfm_keys = None
    owner.checkpoint_kwargs = {}
    owner.checkpoint_every_n_epochs = 1
    owner.permanent_checkpoint_every_n_epochs = 100
    owner.configs = {"plan_train": {"swa_tail_fraction": fraction}}
    owner.max_epochs = EPOCHS
    owner.run_through = False
    owner.val_every_n_epochs = 1
    owner.loader = None  # set by setup; ThroughputMonitor is dropped below
    cbs, _, _ = owner.init_cbs(cbs=[], wandb=False, batchsize_finder=False, profiler=False, tags=None,
                               description=None, early_stopping=False, early_stopping_patience=1,
                               wandb_grid_epoch_freq=1)
    return [cb for cb in cbs if not isinstance(cb, (LearningRateMonitor, ThroughputMonitor))]  # need a logger / full configs


@pytest.mark.parametrize("fraction", [0, .4])
def test_final_last_checkpoint(tmp_path, fraction):
    model = Probe()
    trainer = pl.Trainer(max_epochs=EPOCHS, accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                         enable_model_summary=False, default_root_dir=tmp_path, callbacks=det_callbacks(fraction))
    trainer.fit(model, DataLoader(range(3)), DataLoader(range(2)))
    folder = tmp_path / "checkpoints"
    saved = torch.load(folder / "last.ckpt", weights_only=False)
    assert saved["epoch"] == EPOCHS - 1 and saved["global_step"] == 3 * EPOCHS
    assert isinstance(trainer.checkpoint_callback, LastCheckpoint)
    tails = [cb for cb in trainer.checkpoint_callbacks if isinstance(cb, DetectionTail)]
    if fraction:
        (tail,) = tails
        expected = {k: torch.stack([s[k] for s in model.starts[tail.start_epoch:]]).mean(0) for k in model.starts[0]}
        assert tail.start_epoch == 3 and trainer.checkpoint_callback.last_model_path == ""
        assert "current_model_state" in saved
    else:
        assert not tails and trainer.checkpoint_callback.last_model_path == str(folder / "last.ckpt")
        expected = model.state_dict()
    assert all(torch.allclose(saved["state_dict"][k], v) for k, v in expected.items())
    assert sorted(p.name for p in folder.iterdir()) == [
        "epoch=0-val0_metric=0.0000.ckpt", "epoch=1-val0_metric=-1.0000.ckpt", "last.ckpt"]
