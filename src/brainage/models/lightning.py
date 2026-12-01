"""Brain-age LightningModule: embedder -> head, trained on ``(age - age_shift) / age_scale``, metrics in years."""

from collections.abc import Callable

import lightning as L
import torch
from torch import nn
from torchmetrics import MeanAbsoluteError, MeanSquaredError


class BrainAgeModule(L.LightningModule):
    """Regress ``(age - age_shift) / age_scale`` from a torchio batch; ``head``, ``optimizer`` and ``scheduler`` are factories.

    ``age_shift=0``: ``age / percentile`` target; ``age_shift=mean, age_scale=std`` (train set): z-score target.
    """

    def __init__(
        self,
        embedder: nn.Module,
        head: Callable[..., nn.Module],
        channels: list[str],
        loss: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        age_scale: float,
        age_shift: float | None = 0.0,
        scheduler: Callable[..., object] | None = None,
        scheduler_interval: str = "epoch",
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["embedder", "head", "loss", "optimizer", "scheduler"])
        self.embedder = embedder
        self.head = head(in_features=embedder.out_features)
        self.channels = [str(m) for m in channels]
        self.loss_fn = loss
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.scheduler_interval = scheduler_interval
        self.age_scale = age_scale
        self.age_shift = 0.0 if age_shift is None else age_shift
        self.train_mae = MeanAbsoluteError()
        self.val_mae = MeanAbsoluteError()
        self.val_rmse = MeanSquaredError(squared=False)

    def scaled_age(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """``{channel: (B, 1, X, Y, Z)} -> (B,)`` on the scale the loss uses."""
        return self.head(self.embedder(inputs)).squeeze(-1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Predicted age in years."""
        return self.scaled_age(inputs) * self.age_scale + self.age_shift

    def _unpack(self, batch) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        return {m: batch[m]["data"] for m in self.channels}, batch["age"].float()

    def _shared_step(self, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(loss on the scaled age, predicted years, true years)``."""
        inputs, age = self._unpack(batch)
        pred = self.scaled_age(inputs)
        loss = self.loss_fn(pred, (age - self.age_shift) / self.age_scale)
        return loss, pred.detach() * self.age_scale + self.age_shift, age

    def training_step(self, batch, batch_idx):
        loss, years, age = self._shared_step(batch)
        self.train_mae(years, age)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=len(age), sync_dist=True)
        self.log("train/mae", self.train_mae, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, years, age = self._shared_step(batch)
        self.val_mae(years, age)
        self.val_rmse(years, age)
        self.log("val/loss", loss, prog_bar=True, on_epoch=True, batch_size=len(age), sync_dist=True)
        self.log("val/mae", self.val_mae, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val/rmse", self.val_rmse, on_step=False, on_epoch=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """``{"name", "age", "pred"}`` of the batch, ages in years."""
        inputs, age = self._unpack(batch)
        return {"name": list(batch["name"]), "age": age, "pred": self(inputs)}

    def configure_optimizers(self):
        optimizer = self.optimizer_factory(self.parameters())
        if self.scheduler_factory is None:
            return optimizer
        scheduler = self.scheduler_factory(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": self.scheduler_interval}}
