"""Evaluate a trained run (``uv run brainage-eval name=<run> [overrides]``); writes ``<runs_dir>/<name>/eval_<split>``.

``name`` can also be a sweep folder (``name=ablation/block``, holding run folders): every run is evaluated, and
``<runs_dir>/<name>/eval_<split>`` gets one ``parity.png`` with all runs, ``results.csv`` and ``predictions.csv``.
``saliency.fraction`` (0 = off, 1 = every subject) also writes gradient saliency maps per subject to
``<eval dir>/saliency/<patient>.png``, the runs of a sweep side by side; ``saliency.frames`` picks the planes.
"""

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


def parity_plot(runs: dict[str, tuple[np.ndarray, np.ndarray, dict[str, float]]], path: Path, title: str = "") -> None:
    """Predicted vs. true age of one or several runs (``{label: (age, pred, results)}``) with the identity line.

    One run: its headline metrics in a box. Several: one colour per run, metrics in the legend.
    """
    ages = np.concatenate([a for a, _, _ in runs.values()])
    preds = np.concatenate([p for _, p, _ in runs.values()])
    lo, hi = float(min(ages.min(), preds.min())), float(max(ages.max(), preds.max()))
    pad = 0.03 * (hi - lo or 1.0)
    lims = (lo - pad, hi + pad)
    single = len(runs) == 1
    fig, ax = plt.subplots(figsize=(5, 5) if single else (7, 6), constrained_layout=True)
    colors = plt.get_cmap("tab10" if len(runs) <= 10 else "tab20")
    for i, (label, (age, pred, results)) in enumerate(runs.items()):
        legend = f"{label} (MAE {results['mae']:.2f}, r {results['pearson_r']:.2f})"
        ax.scatter(age, pred, s=18 if single else 14, alpha=0.7 if single else 0.5, edgecolors="none", color=colors(i), label=legend)
    ax.plot(lims, lims, "k--", lw=1)
    ax.set(xlim=lims, ylim=lims, xlabel="true age (years)", ylabel="predicted age (years)", title=title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    if single:
        results = next(iter(runs.values()))[2]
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
    else:
        ax.legend(loc="upper left", fontsize=7, markerscale=1.5, framealpha=0.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


def _frames(sal: np.ndarray, frames) -> tuple[int, int, int]:
    """Voxel (x, y, z) the three planes pass through: the saliency peak, the middle, or ``[fx, fy, fz]`` fractions in [0, 1]."""
    if frames == "peak":
        return tuple(int(i) for i in np.unravel_index(sal.argmax(), sal.shape))
    fractions = [0.5] * 3 if frames == "middle" else [float(f) for f in frames]
    if len(fractions) != 3 or not all(0 <= f <= 1 for f in fractions):
        raise ValueError(f"saliency.frames must be peak, middle or three fractions in [0, 1], got {frames}")
    return tuple(round(f * (n - 1)) for f, n in zip(fractions, sal.shape))


def saliency_planes(module, datamodule, split: str, cfg: DictConfig) -> dict[str, dict]:
    """Gradient saliency (|d age / d input|) of a random ``cfg.fraction`` of the ``split`` (all at 1).

    ``{patient: {"age", "pred", "channels": {channel: [(image plane, saliency plane, title)] * 3}}}``; only the three
    planes of ``cfg.frames`` are kept, saliency scaled to its ``cfg.percentile`` over the whole volume.
    """
    from torch.utils.data import Subset

    dataset = datamodule.eval_dataloader(split).dataset
    n = max(1, round(float(cfg.fraction) * len(dataset)))
    chosen = sorted(np.random.default_rng(int(cfg.seed)).choice(len(dataset), size=n, replace=False).tolist())
    loader = datamodule._loader(dataset if n == len(dataset) else Subset(dataset, chosen))
    frames = OmegaConf.to_container(cfg.frames) if OmegaConf.is_config(cfg.frames) else cfg.frames
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module.to(device).eval()
    found = {}
    for batch in loader:
        batch = _to_device(batch, device)
        with torch.inference_mode(False), torch.enable_grad():
            inputs, age = module._unpack(batch)
            inputs = {k: v.detach().clone().requires_grad_(True) for k, v in inputs.items()}
            pred = module.scaled_age(inputs)
            pred.sum().backward()
        for i, name in enumerate(batch["name"]):
            channels = {}
            for key, v in inputs.items():
                image, sal = v[i, 0].detach().cpu().numpy(), v.grad[i, 0].abs().cpu().numpy()
                sal = np.clip(sal / (np.percentile(sal, cfg.percentile) + 1e-12), 0, 1)
                x, y, z = _frames(sal, frames)
                channels[key] = [
                    (image[x], sal[x], f"{key} x={x}"),
                    (image[:, y], sal[:, y], f"{key} y={y}"),
                    (image[:, :, z], sal[:, :, z], f"{key} z={z}"),
                ]
            years = pred[i].item() * module.age_scale + module.age_shift
            found[str(name)] = {"age": age[i].item(), "pred": years, "channels": channels}
        module.zero_grad(set_to_none=True)
    module.cpu()
    return found


def plot_saliency(name: str, rows: dict[str, dict], path: Path, cfg: DictConfig) -> None:
    """One figure of a subject: a row per run (``{label: saliency_planes entry}``), three planes per channel across."""
    first = next(iter(rows.values()))
    n_cols = 3 * len(first["channels"])
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(3.2 * n_cols, 3.2 * len(rows) + 0.6), dpi=int(cfg.dpi), squeeze=False)
    for r, (label, entry) in enumerate(rows.items()):
        planes = [p for ch in entry["channels"].values() for p in ch]
        for c, (image, sal, title) in enumerate(planes):
            ax = axes[r, c]
            ax.imshow(image.T, cmap="gray", origin="lower")
            ax.imshow(sal.T, cmap="jet", alpha=cfg.alpha * (sal.T > 0.05), origin="lower", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9)
        axes[r, 0].set_ylabel(f"{label}\npred {entry['pred']:.1f}", fontsize=8)
    fig.suptitle(f"{name}: age {first['age']:.1f}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_saliency(found: dict[str, dict[str, dict]], out: Path, cfg: DictConfig) -> None:
    """``found = {run label: saliency_planes(...)}`` -> ``out/<patient>.png``, the runs side by side (one row each)."""
    out.mkdir(parents=True, exist_ok=True)
    patients = sorted({p for planes in found.values() for p in planes})
    for patient in patients:
        rows = {label: planes[patient] for label, planes in found.items() if patient in planes}
        plot_saliency(patient, rows, out / f"{patient}.png", cfg)
    print(f"{len(patients)} saliency figures -> {out}")


def sweep_runs(folder: Path) -> list[Path]:
    """Finished run folders directly under ``folder`` (the job-number symlinks of a sweep are skipped)."""
    return sorted(p for p in folder.iterdir() if p.is_dir() and not p.is_symlink() and (p / "config.yaml").is_file())


def evaluate_run(cfg: DictConfig, run_dir: Path, label: str, save_maps: bool = True):
    """``(predictions, results, saliency planes or None)``; ``save_maps``: also write this run's own saliency figures."""
    # Predict the ``cfg.split`` patients of one run with the run's own config, split and scales.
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
    parity_plot({label: (age, pred, results)}, out / "parity.png", f"{label} ({cfg.split})")
    OmegaConf.save(OmegaConf.create({"checkpoint": str(checkpoint), "split": cfg.split, **results}), out / "results.yaml")
    print(OmegaConf.to_yaml(OmegaConf.create(results)))
    planes = None
    if float(cfg.saliency.fraction) > 0:
        planes = saliency_planes(module, datamodule, cfg.split, cfg.saliency)
        if save_maps:
            save_saliency({label: planes}, out / "saliency", cfg.saliency)
    return predictions, results, planes


def evaluate(cfg: DictConfig) -> dict[str, float]:
    """Evaluate run ``cfg.name``; for a sweep folder every run in it, plotted together."""
    run_dir = Path(cfg.runs_dir) / str(cfg.name)  # str: hydra parses e.g. name=3 as an int
    if (run_dir / "config.yaml").is_file() or not run_dir.is_dir():
        return evaluate_run(cfg, run_dir, str(cfg.name))[1]
    runs = sweep_runs(run_dir)
    if not runs:
        raise FileNotFoundError(f"{run_dir} is neither a run nor a sweep folder of runs")
    print(f"sweep {run_dir}: {len(runs)} runs")
    evaluated = {}
    for path in runs:
        try:
            evaluated[path.name] = evaluate_run(cfg, path, path.name, save_maps=False)
        except FileNotFoundError as e:  # a job that has not finished
            print(f"skipping {path.name}: {e}")
    if not evaluated:
        raise FileNotFoundError(f"no finished run in {run_dir}")
    out = run_dir / f"eval_{cfg.split}"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({label: res for label, (_, res, _) in evaluated.items()}).T.rename_axis("run")
    table.to_csv(out / "results.csv")
    pd.concat([p.assign(run=label) for label, (p, _, _) in evaluated.items()]).to_csv(out / "predictions.csv", index=False)
    parity_plot(
        {label: (p.age.to_numpy(), p.pred.to_numpy(), res) for label, (p, res, _) in evaluated.items()},
        out / "parity.png",
        f"{cfg.name} ({cfg.split})",
    )
    if float(cfg.saliency.fraction) > 0:
        save_saliency({label: planes for label, (_, _, planes) in evaluated.items()}, out / "saliency", cfg.saliency)
    print(table.sort_values("mae").to_string(float_format="%.3f"))
    return table.mae.to_dict()


@hydra.main(config_path=str(CONFIG_DIR), config_name="eval", version_base="1.3")
def main(cfg: DictConfig) -> None:
    evaluate(cfg)


if __name__ == "__main__":
    main()
