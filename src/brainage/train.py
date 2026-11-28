"""Train entry point (``uv run brainage name=<run> [overrides]``); writes ``<runs_dir>/<name>``."""

from pathlib import Path

import hydra
import lightning as L
import torch
import xarray as xr
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import DictConfig, OmegaConf

from brainage import CONFIG_DIR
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

    # priority: the metrics file, then model.age_scale, then the train set
    if metrics is not None and "age_scale" in metrics:
        age_scale = datamodule.metrics.age_scale.item()
        if cfg.model.age_scale is not None and cfg.model.age_scale != age_scale:
            print(f"age scale from the metrics file ({age_scale:.3f}); config value ignored")
    else:
        age_scale = datamodule.log_age_scale(cfg.model.age_scale)
    cfg.model.age_scale = age_scale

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


def train(cfg: DictConfig) -> L.Trainer | None:
    """Prepare the data, then fit; returns the trainer (``None`` if ``prepare_only``)."""
    out = Path(HydraConfig.get().runtime.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not cfg.overwrite and any((out / "checkpoints").glob("*.ckpt")):
        raise FileExistsError(f"{out} already holds a trained model: pick another name or set overwrite=true")
    L.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision(cfg.matmul_precision)

    datamodule = prepare_data(cfg, out)
    if cfg.prepare_only:
        return None

    module = instantiate(cfg.model)
    trainer = instantiate(cfg.trainer)
    for logger in trainer.loggers if rank_zero_only.rank == 0 else []:  # upload the config and processed data
        if hasattr(logger, "log_file"):  # LitLogger
            for file in ("config.yaml", "metrics.pt"):
                logger.log_file(str(out / file))
        elif isinstance(logger, WandbLogger):
            logger.experiment.config.update(OmegaConf.to_container(OmegaConf.load(out / "config.yaml")), allow_val_change=True)
            for file in ("config.yaml", "metrics.pt"):
                logger.experiment.save(str(out / file), base_path=str(out), policy="now")
    trainer.fit(module, datamodule=datamodule)
    print_summary(trainer, out)
    return trainer


@hydra.main(config_path=str(CONFIG_DIR), config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
