"""Learning-rate schedulers."""

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR


def warmup_cosine(
    optimizer: Optimizer,
    T_max: int,
    warmup_epochs: int = 0,
    warmup_start_factor: float = 0.01,
    eta_min: float = 0.0,
) -> LRScheduler:
    """Linear warmup from ``warmup_start_factor * lr`` then cosine decay to ``eta_min`` (SGDR, arXiv:1608.03983), ``T_max`` steps in total."""
    warmup = max(0, min(int(warmup_epochs), int(T_max) - 1))  # capped so very short runs still work
    cosine = CosineAnnealingLR(optimizer, T_max=int(T_max) - warmup, eta_min=eta_min)
    if warmup == 0:
        return cosine
    ramp = LinearLR(optimizer, start_factor=warmup_start_factor, end_factor=1.0, total_iters=warmup)
    return SequentialLR(optimizer, [ramp, cosine], milestones=[warmup])
