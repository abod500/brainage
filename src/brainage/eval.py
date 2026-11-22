"""Evaluate a trained run: ``python -m brainage.eval name=<run> [overrides]``.

    uv run brainage-eval name=res_all                       # best checkpoint, validation patients
    uv run brainage-eval name=res_all checkpoint=last split=train data.batch_size=8

The run folder ``<runs_dir>/<name>`` (see ``brainage.train``) gives everything needed: the model
and data are rebuilt from its ``config.yaml``, and ``metrics.pt`` supplies the exact train/val
split, the channel intensity scales (no recomputation) and the age mean/std. ``name`` is required.

Writes ``predictions.csv`` (patient, age, pred, error) and ``results.yaml`` (n, mae, rmse, bias,
pearson r, r2; years) to ``<runs_dir>/<name>/eval_<split>/``.
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from brainage import CONFIG_DIR


def find_checkpoint(run_dir: Path, checkpoint: str) -> Path:
    """``"best"`` / ``"last"`` of the run, or a checkpoint file (absolute or under ``checkpoints/``)."""
    folder = run_dir / "checkpoints"
    if checkpoint == "last":
        path = folder / "last.ckpt"
    elif checkpoint == "best":
        found = sorted(folder.glob("best-*.ckpt"))
        if not found:
            raise FileNotFoundError(f"no best-*.ckpt in {folder}")
        path = found[-1]
    else:
        path = Path(checkpoint)
        path = path if path.is_absolute() else folder / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def regression_results(age: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Error statistics in years (``bias`` = mean of pred - age)."""
    error = pred - age
    ss_res, ss_tot = float((error**2).sum()), float(((age - age.mean()) ** 2).sum())
    return {
        "n": int(len(age)),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "bias": float(error.mean()),
        "pearson_r": float(np.corrcoef(age, pred)[0, 1]) if len(age) > 1 else float("nan"),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def evaluate(cfg: DictConfig) -> dict[str, float]:
    """Predict the ``cfg.split`` patients of run ``cfg.name`` and write the results."""
    run_dir = Path(cfg.runs_dir) / cfg.name
    for required in ("config.yaml", "metrics.pt"):
        if not (run_dir / required).is_file():
            raise FileNotFoundError(f"{run_dir / required} not found: has this run finished training?")
    run_cfg = OmegaConf.load(run_dir / "config.yaml")
    metrics = torch.load(run_dir / "metrics.pt", weights_only=False)

    data_cfg = run_cfg.data
    for key, value in cfg.data.items():
        if value is not None:
            data_cfg[key] = value
    datamodule = instantiate(data_cfg)
    datamodule.restore_metrics(metrics)
    datamodule.setup("fit")

    module = instantiate(run_cfg.model, age_mean=metrics.age_mean.item(), age_std=metrics.age_std.item())
    checkpoint = find_checkpoint(run_dir, cfg.checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    module.load_state_dict(state)
    print(f"checkpoint {checkpoint}, {cfg.split} split")

    trainer = instantiate(cfg.trainer)
    batches = trainer.predict(module, datamodule.eval_dataloader(cfg.split), return_predictions=True)
    predictions = pd.DataFrame(
        {
            "patient": [name for b in batches for name in b["name"]],
            "age": torch.cat([b["age"] for b in batches]).cpu().numpy(),
            "pred": torch.cat([b["pred"] for b in batches]).float().cpu().numpy(),
        }
    )
    predictions["error"] = predictions.pred - predictions.age
    results = regression_results(predictions.age.to_numpy(), predictions.pred.to_numpy())

    out = run_dir / f"eval_{cfg.split}"
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    OmegaConf.save(OmegaConf.create({"checkpoint": str(checkpoint), "split": cfg.split, **results}), out / "results.yaml")
    print(OmegaConf.to_yaml(OmegaConf.create(results)))
    return results


@hydra.main(config_path=str(CONFIG_DIR), config_name="eval", version_base="1.3")
def main(cfg: DictConfig) -> None:
    evaluate(cfg)


if __name__ == "__main__":
    main()
