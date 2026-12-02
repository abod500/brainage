"""Train entry point (``uv run brainage name=<run> [overrides]``); writes ``<runs_dir>/<name>``."""

import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig

from brainage import CONFIG_DIR
from brainage.utils.run import prepare_data, start_run, upload_run_files
from brainage.utils.sweep import cli


def train(cfg: DictConfig) -> L.Trainer | None:
    """Prepare the data, then fit; returns the trainer (``None`` if ``prepare_only``)."""
    out = start_run(cfg)
    datamodule = prepare_data(cfg, out)
    if cfg.prepare_only:
        return None
    if HydraConfig.initialized():
        print("overrides:", " ".join(HydraConfig.get().overrides.task) or "(none)")
    module, trainer = instantiate(cfg.model), instantiate(cfg.trainer)
    upload_run_files(trainer, out)
    trainer.fit(module, datamodule=datamodule)
    for logger in trainer.loggers:
        if isinstance(logger, WandbLogger):
            logger.experiment.finish()  # wandb prints its own run summary and link
    return trainer


@hydra.main(config_path=str(CONFIG_DIR), config_name="train", version_base="1.3")
def hydra_main(cfg: DictConfig) -> None:
    train(cfg)


def main() -> None:
    """``uv run brainage``: Hydra, with the swept keys passed on to name the job folders (``brainage.utils.sweep``)."""
    cli(hydra_main)


if __name__ == "__main__":
    main()
