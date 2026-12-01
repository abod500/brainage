"""Evaluate a trained run (``uv run brainage-eval name=<run> [overrides]``); writes ``<runs_dir>/<name>/eval_<split>``."""

from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    """n, MAE, RMSE, bias (mean of pred - age), Pearson r and R² in years."""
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


def parity_plot(age: np.ndarray, pred: np.ndarray, results: dict[str, float], path: Path, title: str = "") -> None:
    """Predicted vs. true age with the identity line and the headline metrics."""
    lo, hi = float(min(age.min(), pred.min())), float(max(age.max(), pred.max()))
    pad = 0.03 * (hi - lo or 1.0)
    lims = (lo - pad, hi + pad)
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    ax.scatter(age, pred, s=18, alpha=0.7, edgecolors="none")
    ax.plot(lims, lims, "k--", lw=1)
    ax.set(xlim=lims, ylim=lims, xlabel="true age (years)", ylabel="predicted age (years)", title=title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.text(
        0.96,
        0.04,
        f"n = {results['n']}\nMAE = {results['mae']:.2f}\nRMSE = {results['rmse']:.2f}\n"
        f"bias = {results['bias']:+.2f}\nr = {results['pearson_r']:.3f}\nR² = {results['r2']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"},
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(cfg: DictConfig) -> dict[str, float]:
    """Predict the ``cfg.split`` patients of run ``cfg.name`` with the run's own config, split and scales."""
    run_dir = Path(cfg.runs_dir) / str(cfg.name)  # str: hydra parses e.g. name=3 as an int
    for required in ("config.yaml", "metrics.pt"):
        if not (run_dir / required).is_file():
            raise FileNotFoundError(f"{run_dir / required} not found: has this run finished training?")
    run_cfg = OmegaConf.load(run_dir / "config.yaml")
    metrics = torch.load(run_dir / "metrics.pt", weights_only=False)
    if "age_scale" not in metrics:
        raise ValueError(f"{run_dir} was trained with the old (age - mean) / std target; evaluate it with an older checkout")

    data_cfg = run_cfg.data
    for key, value in cfg.data.items():
        if value is not None:
            data_cfg[key] = value
    datamodule = instantiate(data_cfg)
    datamodule.restore_metrics(metrics)
    datamodule.setup("fit")

    module = instantiate(
        run_cfg.model,
        age_scale=metrics.age_scale.item(),
        age_shift=metrics.age_shift.item() if "age_shift" in metrics else 0.0,  # runs from before age_shift: 0
        optimizer=None,  # not needed to predict, and keeps runs saved with since-moved schedulers loadable
        scheduler=None,
    )
    checkpoint = find_checkpoint(run_dir, cfg.checkpoint)
    module.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"])
    print(f"checkpoint {checkpoint}, {cfg.split} split")

    torch.set_float32_matmul_precision(cfg.matmul_precision)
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
    age, pred = predictions.age.to_numpy(), predictions.pred.to_numpy()
    results = regression_results(age, pred)

    out = run_dir / f"eval_{cfg.split}"
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    parity_plot(age, pred, results, out / "parity.png", f"{cfg.name} ({cfg.split})")
    OmegaConf.save(OmegaConf.create({"checkpoint": str(checkpoint), "split": cfg.split, **results}), out / "results.yaml")
    print(OmegaConf.to_yaml(OmegaConf.create(results)))
    return results


@hydra.main(config_path=str(CONFIG_DIR), config_name="eval", version_base="1.3")
def main(cfg: DictConfig) -> None:
    evaluate(cfg)


if __name__ == "__main__":
    main()
