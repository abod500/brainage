"""Train the brain-age model: ``python -m brainage.train name=<run> [overrides]``.

Everything is built from ``configs/train.yaml`` (datamodule, ``BrainAgeModule``, ``Trainer``)::

    uv run brainage name=prep                                      # prepare_only: process the data only
    uv run brainage name=res_all prepare_only=false                # process the data, then train
    uv run brainage name=a metrics=runs/prep/metrics.pt prepare_only=false   # train on that split/scales
    uv run brainage name=conv model/embedder=conv model/loss=huber trainer.max_epochs=50 \\
        metrics=runs/prep/metrics.pt prepare_only=false
    uv run brainage name=cv -m data=kfold data.fold=0,1,2,3,4 prepare_only=false   # runs/cv/0 ... /4

``prepare_only`` is ``true`` in ``configs/train.yaml``: unless ``prepare_only=false`` is given, the
run stops after saving ``metrics.pt`` and ``config.yaml``.

The data is processed first (split, channel intensity scales, age mean/std), or read from the
metrics file given as ``metrics=...``. The result is saved before training starts, so it never
depends on the training. ``name`` (default ``trial``) names the run folder
``<runs_dir>/<name>``:

* ``metrics.pt``: the datamodule's xarray (split tags, ages, channel intensity scales, age
  mean/std, preprocessing attributes); read by ``brainage.eval`` and by later runs;
* ``config.yaml``: the resolved config, with the age mean/std filled in (what ``brainage.eval``
  rebuilds the model from);
* ``checkpoints/``: best (by ``val/mae``) and last;
* ``logs/``: the logger files (CSV; with ``trainer/logger=lit|csv_lit`` also lightning.ai
  tracking via ``LitLogger``, which gets ``config.yaml`` and ``metrics.pt`` as files).

Data paths in the config are relative to the launch directory.
"""

from pathlib import Path

import hydra
import lightning as L
import torch
import xarray as xr
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from brainage import CONFIG_DIR
from brainage.data.datamodule import preprocessing_from_metrics


def use_preprocessing_from(cfg: DictConfig, metrics: xr.Dataset) -> None:
    """Replace the data config's channels / crop / resol / scale_percentile by the metrics file's."""
    for key, value in preprocessing_from_metrics(metrics).items():
        current = OmegaConf.to_container(cfg.data[key]) if OmegaConf.is_config(cfg.data[key]) else cfg.data[key]
        if current != value:
            print(f"data.{key}: {current} -> {value} (from the metrics file)")
            cfg.data[key] = value


def train(cfg: DictConfig) -> L.Trainer | None:
    """Process the data, save the result, then fit; returns the trainer (``None`` if ``prepare_only``)."""
    out = Path(HydraConfig.get().runtime.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not cfg.overwrite and any((out / "checkpoints").glob("*.ckpt")):
        raise FileExistsError(f"{out} already holds a trained model: pick another name or set overwrite=true")
    L.seed_everything(cfg.seed, workers=True)

    metrics = None
    if cfg.metrics is not None:
        metrics = torch.load(cfg.metrics, weights_only=False)
        use_preprocessing_from(cfg, metrics)
    datamodule = instantiate(cfg.data)
    if metrics is not None:
        datamodule.restore_metrics(metrics)
    datamodule.setup("fit")

    # The age standardisation is part of the model: from the metrics file, else the configured
    # values, else computed on the train patients (printed) when ``model.age_mean/age_std`` are null.
    if metrics is not None:
        age_mean, age_std = datamodule.metrics.age_mean.item(), datamodule.metrics.age_std.item()
        given = (cfg.model.age_mean, cfg.model.age_std)
        if any(g is not None for g in given) and given != (age_mean, age_std):
            print(f"age mean/std from the metrics file ({age_mean:.3f}, {age_std:.3f}); config values ignored")
    else:
        age_mean, age_std = datamodule.log_age_stats(cfg.model.age_mean, cfg.model.age_std)
    cfg.model.age_mean, cfg.model.age_std = age_mean, age_std

    # Everything above is the processed data: nothing in it comes from the training
    datamodule.save_metrics(out / "metrics.pt")
    OmegaConf.save(OmegaConf.masked_copy(cfg, [k for k in cfg if k != "hydra"]), out / "config.yaml", resolve=True)
    if cfg.prepare_only:
        return None

    module = instantiate(cfg.model)
    trainer = instantiate(cfg.trainer)
    for logger in trainer.loggers:  # e.g. LitLogger: keep the config and processed data with the experiment
        if hasattr(logger, "log_file"):
            for file in ("config.yaml", "metrics.pt"):
                logger.log_file(str(out / file))
    trainer.fit(module, datamodule=datamodule)
    return trainer


@hydra.main(config_path=str(CONFIG_DIR), config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
