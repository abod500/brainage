"""LightningModule: batch handling, loss, metrics, optimiser and scheduler.

The network (embedder -> concatenated vector -> MLP head), loss, optimiser and scheduler are
all injected (see ``configs/model``), so changing any of them is a config change. The model
predicts the standardised age ``(age - age_mean) / age_std``; metrics are reported in years.
"""

from collections.abc import Callable

import lightning as L
import torch
from torch import nn
from torchmetrics import MeanAbsoluteError, MeanSquaredError


class BrainAgeModule(L.LightningModule):
    """Brain-age regression from a ``torchio`` batch (``batch[name]["data"]``, ``batch["age"]``).

    Args:
        embedder: module mapping ``{channel: volume}`` to ``(B, embedder.out_features)``
            (``MultiChannelEmbedder``).
        head: factory called with ``in_features`` that returns the regression head
            (``MLPHead`` as a ``_partial_`` node).
        channels: batch keys fed to the embedder, in concatenation order.
        loss: loss on the standardised age.
        optimizer: factory called with the parameters (``_partial_`` node).
        scheduler: optional factory called with the optimiser (``_partial_`` node).
        scheduler_interval: ``"epoch"`` or ``"step"``.
        age_mean, age_std: age standardisation (years).
    """

    def __init__(
        self,
        embedder: nn.Module,
        head: Callable[..., nn.Module],
        channels: list[str],
        loss: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        age_mean: float,
        age_std: float,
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
        self.age_mean = age_mean
        self.age_std = age_std
        self.train_mae = MeanAbsoluteError()
        self.val_mae = MeanAbsoluteError()
        self.val_rmse = MeanSquaredError(squared=False)

    def standardised_age(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """``{channel: (B, 1, X, Y, Z)} -> (B,)``: the prediction on the scale the loss uses."""
        return self.head(self.embedder(inputs)).squeeze(-1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Predicted age in years."""
        return self.standardised_age(inputs) * self.age_std + self.age_mean

    def _unpack(self, batch) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        return {m: batch[m]["data"] for m in self.channels}, batch["age"].float()

    def _shared_step(self, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(loss on the standardised age, predicted years, true years)``."""
        inputs, age = self._unpack(batch)
        pred = self.standardised_age(inputs)
        loss = self.loss_fn(pred, (age - self.age_mean) / self.age_std)
        return loss, pred.detach() * self.age_std + self.age_mean, age

    def training_step(self, batch, batch_idx):
        loss, years, age = self._shared_step(batch)
        self.train_mae(years, age)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=len(age))
        self.log("train/mae", self.train_mae, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, years, age = self._shared_step(batch)
        self.val_mae(years, age)
        self.val_rmse(years, age)
        self.log("val/loss", loss, prog_bar=True, on_epoch=True, batch_size=len(age))
        self.log("val/mae", self.val_mae, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val/rmse", self.val_rmse, on_step=False, on_epoch=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """``{"name": [...], "age": true years, "pred": predicted years}`` for the batch."""
        inputs, age = self._unpack(batch)
        return {"name": list(batch["name"]), "age": age, "pred": self(inputs)}

    def configure_optimizers(self):
        optimizer = self.optimizer_factory(self.parameters())
        if self.scheduler_factory is None:
            return optimizer
        scheduler = self.scheduler_factory(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": self.scheduler_interval}}
