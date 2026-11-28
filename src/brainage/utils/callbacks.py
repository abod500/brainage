"""Lightning callbacks."""

import gc

import torch
from lightning.pytorch.callbacks import Callback


class EmptyCache(Callback):
    """Run ``gc.collect()`` + ``torch.cuda.empty_cache()`` every n-th batch (0: off).

    Fights fragmentation between steps; it cannot lower the peak memory of a single step.
    """

    def __init__(self, every_n_steps: int = 0, gc: bool = True):
        self.every_n_steps = int(every_n_steps)
        self.gc = gc

    def clear(self) -> None:
        """Collect garbage (if ``gc``) and hand PyTorch's cached GPU memory back to the driver."""
        if self.gc:
            gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _batch_end(self, batch_idx: int) -> None:
        if self.every_n_steps > 0 and (batch_idx + 1) % self.every_n_steps == 0:
            self.clear()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._batch_end(batch_idx)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        self._batch_end(batch_idx)

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        self._batch_end(batch_idx)

    def on_validation_end(self, trainer, pl_module) -> None:
        if self.every_n_steps > 0:
            self.clear()


class WeightNorm(Callback):
    """Log ``train/weight_norm``, the global L2 norm of the trainable parameters, at the end of each train epoch.

    Shows what weight decay does: it stays flat or shrinks under strong decay and grows when decay is weak or off.
    """

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        norms = [p.detach().norm(2) for p in pl_module.parameters() if p.requires_grad]
        if norms:
            pl_module.log("train/weight_norm", torch.stack(norms).norm(2), on_step=False, on_epoch=True)
