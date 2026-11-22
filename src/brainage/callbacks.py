"""Lightning callbacks."""

import gc

import torch
from lightning.pytorch.callbacks import Callback


class EmptyCache(Callback):
    """Free cached GPU memory (and run the garbage collector) during training, validation and prediction.

    ``torch.cuda.empty_cache()`` hands memory that PyTorch has cached but is not using back to the
    driver. It cannot lower the peak *inside* a step (the activations of one forward/backward), so it
    does not help when a single step is too big; it helps against fragmentation and cache build-up
    between steps, and frees memory for other processes. Each call costs a little time.

    Args:
        every_n_steps: clear after every n-th batch of each loop (1: after each step); 0 disables it.
        gc: also run ``gc.collect()`` first, so dead tensors are released before the cache is emptied.
    """

    def __init__(self, every_n_steps: int = 0, gc: bool = True):
        self.every_n_steps = int(every_n_steps)
        self.gc = gc

    def clear(self) -> None:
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
