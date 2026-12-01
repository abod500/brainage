"""Train entry point (``uv run brainage name=<run> [overrides]``); writes ``<runs_dir>/<name>``."""

import hydra
import lightning as L
from hydra.utils import instantiate
from omegaconf import DictConfig

from brainage import CONFIG_DIR
from brainage.utils.run import prepare_data, print_summary, start_run, upload_run_files


def train(cfg: DictConfig) -> L.Trainer | None:
    """Prepare the data, then fit; returns the trainer (``None`` if ``prepare_only``)."""
    out = start_run(cfg)
    datamodule = prepare_data(cfg, out)
    if cfg.prepare_only:
        return None
    module, trainer = instantiate(cfg.model), instantiate(cfg.trainer)
    upload_run_files(trainer, out)
    trainer.fit(module, datamodule=datamodule)
    print_summary(trainer, out)
    return trainer


@hydra.main(config_path=str(CONFIG_DIR), config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
