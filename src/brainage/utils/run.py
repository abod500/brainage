"""Run setup and reporting helpers used by ``brainage.train``."""

from pathlib import Path

import lightning as L
import torch
import xarray as xr
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import DictConfig, OmegaConf

from brainage.data.datamodule import BrainDataModule, preprocessing_from_metrics


def use_preprocessing_from(cfg: DictConfig, metrics: xr.Dataset) -> None:
    """Replace ``channels`` and ``data.{crop,resol,scale_percentile}`` by the values the metrics file was made with."""
    for key, value in preprocessing_from_metrics(metrics).items():
        node, path = (cfg, key) if key == "channels" else (cfg.data, f"data.{key}")
        current = OmegaConf.to_container(node[key]) if OmegaConf.is_config(node[key]) else node[key]
        if current != value:
            print(f"{path}: {current} -> {value} (from the metrics file)")
            node[key] = value


def prepare_data(cfg: DictConfig, out: Path) -> BrainDataModule:
    """Split, channel scales and age scale (computed, or read from ``cfg.metrics``), saved before any training."""
    metrics = None
    if cfg.metrics is not None:
        metrics = torch.load(cfg.metrics, weights_only=False)
        use_preprocessing_from(cfg, metrics)
    datamodule = instantiate(cfg.data)
    if metrics is not None:
        datamodule.restore_metrics(metrics)
    datamodule.setup("fit")

    # priority: the metrics file (if made with the same age_target), then model.age_scale / age_shift, then the train set
    file_target = metrics.age_scale.attrs.get("target", "scale") if metrics is not None and "age_scale" in metrics else None
    if file_target == cfg.age_target:
        age_scale = datamodule.metrics.age_scale.item()
        age_shift = datamodule.metrics.age_shift.item() if "age_shift" in datamodule.metrics else 0.0
        if "age_shift" not in datamodule.metrics:  # metrics files from before age_shift: scale target, no shift
            datamodule.metrics = datamodule.metrics.assign(age_shift=((), 0.0, {"units": "years", "source": "fixed"}))
        for key, value in (("age_scale", age_scale), ("age_shift", age_shift)):
            if cfg.model[key] is not None and cfg.model[key] != value:
                print(f"{key} from the metrics file ({value:.3f}); config value ignored")
    else:
        if file_target is not None:
            print(f"metrics file has a {file_target!r} age target: computing {cfg.age_target!r} on its train patients")
        age_scale, age_shift = datamodule.log_age_target(cfg.age_target, cfg.model.age_scale, cfg.model.age_shift)
    cfg.model.age_scale, cfg.model.age_shift = age_scale, age_shift

    if rank_zero_only.rank == 0:  # on several GPUs every process prepares the same data; one writes the files
        datamodule.save_metrics(out / "metrics.pt")
        OmegaConf.save(OmegaConf.masked_copy(cfg, [k for k in cfg if k != "hydra"]), out / "config.yaml", resolve=True)
    return datamodule


@rank_zero_only
def print_summary(trainer: L.Trainer, out: Path) -> None:
    """Print the run folder, how far training got, the best checkpoint, the last logged metrics and the tracker link."""
    lines = [
        f"run folder: {out}",
        f"status: {trainer.state.status.value}, {trainer.current_epoch} epochs, {trainer.global_step} steps",
    ]
    best = trainer.checkpoint_callback  # the first ModelCheckpoint: the one monitoring val/mae
    if best is not None and best.best_model_path:
        score = "" if best.best_model_score is None else f" ({best.monitor} = {best.best_model_score.item():.4g})"
        lines.append(f"best checkpoint: {best.best_model_path}{score}")
    metrics = {k: v.item() for k, v in sorted(trainer.callback_metrics.items()) if v.numel() == 1}
    if metrics:
        lines.append("last logged metrics:")
        lines += [f"  {k}: {v:.4g}" for k, v in metrics.items()]
    for logger in trainer.loggers:
        if isinstance(logger, WandbLogger) and getattr(logger.experiment, "url", None):
            lines.append(f"wandb: {logger.experiment.url}")
    print("\n".join(["", "=" * 20 + " summary " + "=" * 20, *lines, "=" * 49]))


def link_checkpoints(cfg: DictConfig, out: Path) -> None:
    """With ``checkpoints_dir`` set, ``<out>/checkpoints`` becomes a symlink to ``<checkpoints_dir>/<out under runs_dir>/checkpoints``.

    The checkpoints (the large files) then live elsewhere, e.g. on /scratch; the config, metrics, logs and evals stay
    in the run folder, and everything reading ``<run>/checkpoints`` (eval, the overwrite check) follows the link.
    An existing ``checkpoints`` (folder or link) is left as it is.
    """
    link = out / "checkpoints"
    if cfg.get("checkpoints_dir") is None or link.is_symlink() or link.exists():
        return
    try:
        rel = out.resolve().relative_to(Path(cfg.runs_dir).resolve())
    except ValueError:
        rel = Path(out.name)
    target = Path(cfg.checkpoints_dir) / rel / "checkpoints"
    target.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except FileExistsError:  # another DDP rank made it first
        pass


def upload_run_files(trainer: L.Trainer, out: Path) -> None:
    """Send the config and the processed data to the trackers (rank 0 only)."""
    for logger in trainer.loggers if rank_zero_only.rank == 0 else []:
        if hasattr(logger, "log_file"):  # LitLogger
            for file in ("config.yaml", "metrics.pt"):
                logger.log_file(str(out / file))
        elif isinstance(logger, WandbLogger):
            logger.experiment.config.update(OmegaConf.to_container(OmegaConf.load(out / "config.yaml")), allow_val_change=True)
            # not config.yaml: wandb.save symlinks it into the run's files/, where wandb then writes its own
            # config.yaml through the link at the end of the run, overwriting ours (the config is uploaded just above)
            logger.experiment.save(str(out / "metrics.pt"), base_path=str(out), policy="now")


def start_run(cfg: DictConfig) -> Path:
    """Create the run folder, link the checkpoints, refuse to overwrite a trained run, seed and set the precision."""
    out = Path(HydraConfig.get().runtime.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    link_checkpoints(cfg, out)
    if not cfg.overwrite and any((out / "checkpoints").glob("*.ckpt")):
        raise FileExistsError(f"{out} already holds a trained model: pick another name or set overwrite=true")
    L.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    return out
