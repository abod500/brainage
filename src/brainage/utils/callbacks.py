"""Lightning callbacks."""

import gc
from collections import defaultdict

import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger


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


def layer_name(param_name: str) -> str:
    """Group a parameter by its layer: cut after the first index (``embedder.encoders.shared.layers.3.conv1.weight``
    -> ``shared.layers.3``), else drop the ``weight``/``bias`` suffix."""
    parts = param_name.split(".")
    digits = [i for i, p in enumerate(parts) if p.isdigit()]
    parts = parts[: digits[0] + 1] if digits else parts[:-1]
    return ".".join(parts).removeprefix("embedder.encoders.").removeprefix("embedder.")


class GradStats(Callback):
    """Every ``every_n_steps`` optimizer steps, log what moves the weights, in total and per layer (``layer_name``).

    - ``grad/norm``, ``grad_layer/<layer>``: L2 norm of the data gradient (before clipping and weight decay).
    - ``grad/l2_ratio``, ``l2_ratio_layer/<layer>``: ``||wd * w|| / ||grad||``, the size of a coupled L2 term
      (``torch.optim.Adam`` with ``weight_decay``) next to the data gradient; > 1: the decay outweighs the data.
      AdamW decouples the decay, so there it is only a reference.
    - ``grad/l2_dominated``: fraction of weights with ``|wd * w| > |grad|``. Under Adam + coupled L2 these step
      (about ``lr`` each) toward 0 whatever the data says.
    - ``update/ratio``, ``update_layer/<layer>``: ``||w_after - w_before|| / ||w_before||``, the relative step size.
    - ``update/shrink_cos``: cosine between the step and ``-w``; near 1: the step only shrinks the weights.

    Logged straight to the loggers at ``trainer.global_step``, so ``every_n_steps`` need not match
    ``log_every_n_steps``. ``every_n_steps=0``: off. ``per_layer=False``: totals only.
    """

    def __init__(self, every_n_steps: int = 10, per_layer: bool = True, eps: float = 1e-12):
        self.every_n_steps = int(every_n_steps)
        self.per_layer = per_layer
        self.eps = eps
        self._before: dict[str, torch.Tensor] | None = None
        self._step = 0

    def _log(self, trainer, logs: dict[str, torch.Tensor]) -> None:
        metrics = {k: float(v) for k, v in logs.items()}
        for logger in trainer.loggers:
            logger.log_metrics(metrics, step=self._step)

    @torch.no_grad()
    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        self._before = None
        if self.every_n_steps <= 0 or trainer.sanity_checking or trainer.global_step % self.every_n_steps:
            return
        self._step = trainer.global_step
        wd = {id(p): g.get("weight_decay", 0.0) for g in optimizer.param_groups for p in g["params"]}
        sums = defaultdict(lambda: torch.zeros(3, device=pl_module.device))  # ||grad||^2, ||wd*w||^2, n dominated
        n = 0
        for name, p in pl_module.named_parameters():
            if p.grad is None:
                continue
            g, decay = p.grad.detach().float(), wd.get(id(p), 0.0) * p.detach().float()
            s = sums[layer_name(name)]
            s[0] += g.pow(2).sum()
            s[1] += decay.pow(2).sum()
            s[2] += (decay.abs() > g.abs()).sum()
            n += g.numel()
        if not n:
            return
        total = torch.stack(list(sums.values())).sum(0)
        logs = {
            "grad/norm": total[0].sqrt(),
            "grad/l2_ratio": total[1].sqrt() / (total[0].sqrt() + self.eps),
            "grad/l2_dominated": total[2] / n,
        }
        if self.per_layer:
            for layer, s in sums.items():
                logs[f"grad_layer/{layer}"] = s[0].sqrt()
                logs[f"l2_ratio_layer/{layer}"] = s[1].sqrt() / (s[0].sqrt() + self.eps)
        self._log(trainer, logs)
        self._before = {name: p.detach().clone() for name, p in pl_module.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if self._before is None:
            return
        before, self._before = self._before, None
        sums = defaultdict(lambda: torch.zeros(2, device=pl_module.device))  # ||dw||^2, ||w||^2
        dot = torch.zeros((), device=pl_module.device)  # <dw, -w>
        for name, p in pl_module.named_parameters():
            if name not in before:
                continue
            w0 = before[name].float()
            dw = p.detach().float() - w0
            s = sums[layer_name(name)]
            s[0] += dw.pow(2).sum()
            s[1] += w0.pow(2).sum()
            dot -= (dw * w0).sum()
        total = torch.stack(list(sums.values())).sum(0)
        logs = {
            "update/ratio": total[0].sqrt() / (total[1].sqrt() + self.eps),
            "update/shrink_cos": dot / (total[0].sqrt() * total[1].sqrt() + self.eps),
        }
        if self.per_layer:
            for layer, s in sums.items():
                logs[f"update_layer/{layer}"] = s[0].sqrt() / (s[1].sqrt() + self.eps)
        self._log(trainer, logs)


class SaliencyMaps(Callback):
    """Log gradient saliency maps of the first train (augmented) and validation subjects to wandb every ``every_n_epochs`` epochs.

    Saliency = |d predicted age / d input| per channel (gradient saliency, Simonyan et al. 2014, arXiv:1312.6034), shown over the three planes through its peak voxel
    (one row per channel: image in gray, saliency on top). Does nothing without a ``WandbLogger``.
    """

    def __init__(self, every_n_epochs: int = 5, n_subjects: int = 1, percentile: float = 99.5, alpha: float = 0.5, dpi: int = 200):
        self.dpi = int(dpi)
        self.every_n_epochs = int(every_n_epochs)
        self.n_subjects = int(n_subjects)
        self.percentile = percentile
        self.alpha = alpha
        self._batches = {}

    def _active(self, trainer) -> bool:
        return (
            self.every_n_epochs > 0
            and trainer.is_global_zero
            and not trainer.sanity_checking
            and (trainer.current_epoch + 1) % self.every_n_epochs == 0
        )

    def _collect(self, split: str, trainer, batch) -> None:
        """Keep the first batches of the epoch until they hold ``n_subjects`` subjects (the batch size may be 1)."""
        kept = self._batches.setdefault(split, [])
        if sum(len(b["age"]) for b in kept) < self.n_subjects and self._active(trainer):
            kept.append(batch)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._collect("train", trainer, batch)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        self._collect("val", trainer, batch)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        batches, self._batches = self._batches, {}
        loggers = [lg for lg in trainer.loggers if isinstance(lg, WandbLogger)]
        if not loggers:
            return
        for split, kept in batches.items():
            figures = []
            for batch in kept:
                figures += self._saliency_figures(pl_module, batch, self.n_subjects - len(figures))
            for logger in loggers:
                logger.log_image(
                    f"{split}/saliency", [f for _, f in figures], caption=[t for t, _ in figures], step=trainer.global_step
                )

    def _saliency_figures(self, pl_module, batch, limit: int) -> list:
        """``[(title, image)]`` for the first ``limit`` subjects of the batch."""
        figures = []
        was_training = pl_module.training
        pl_module.eval()
        try:
            with torch.inference_mode(False), torch.enable_grad():  # validation runs under inference_mode
                inputs, age = pl_module._unpack(batch)
                n = min(limit, len(age))
                inputs = {k: v[:n].detach().clone().requires_grad_(True) for k, v in inputs.items()}
                pred = pl_module.scaled_age(inputs)
                pred.sum().backward()
                names = list(batch["name"])[:n]
                for i in range(n):
                    years = pred[i].item() * pl_module.age_scale + pl_module.age_shift
                    title = f"{names[i]}: age {age[i].item():.1f}, predicted {years:.1f}"
                    images = {k: v[i, 0].detach().cpu().numpy() for k, v in inputs.items()}
                    maps = {k: v.grad[i, 0].abs().cpu().numpy() for k, v in inputs.items()}
                    figures.append((title, self._figure(images, maps, title)))
        finally:
            pl_module.train(was_training)
            pl_module.zero_grad(set_to_none=True)
        return figures

    def _figure(self, images: dict, maps: dict, title: str):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from PIL import Image

        fig, axes = plt.subplots(len(images), 3, figsize=(12, 4 * len(images)), dpi=self.dpi, squeeze=False)
        for row, key in enumerate(images):
            image, sal = images[key], maps[key]
            sal = np.clip(sal / (np.percentile(sal, self.percentile) + 1e-12), 0, 1)
            x, y, z = np.unravel_index(sal.argmax(), sal.shape)
            planes = [(image[x], sal[x]), (image[:, y], sal[:, y]), (image[:, :, z], sal[:, :, z])]
            for col, (img, s) in enumerate(planes):
                ax = axes[row, col]
                ax.imshow(img.T, cmap="gray", origin="lower")
                ax.imshow(s.T, cmap="jet", alpha=self.alpha * (s.T > 0.05), origin="lower", vmin=0, vmax=1)
                ax.axis("off")
            axes[row, 0].set_title(key, loc="left", fontsize=9)
        fig.suptitle(title)
        fig.tight_layout()
        fig.canvas.draw()
        out = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return out
