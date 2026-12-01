"""Is the regression head saturating?  Two stages:

    # 1. GPU: cache embedder outputs (train + val, no augmentation) for some checkpoints of a run
    uv run python scripts/diagnose_head.py extract --run runs/res_all_5/0 --ckpt best last
    # 2. CPU: analyse the head on the cached embeddings
    uv run python scripts/diagnose_head.py analyze --run runs/res_all_5/0 --ckpt best last

For each layer (embedding, every hidden SiLU output, final output) it reports:
  * a cross-validated linear probe of age from that layer: if the probe still tells old ages apart
    (corr / slope within the old group) but the head's output doesn't, the head is throwing that information away;
  * SiLU pre-activation stats: fraction of units in the flat negative tail (|SiLU'| < 0.1) for plateau vs other samples;
  * the head's input-gradient norm d pred / d embedding: near zero = the output no longer responds to the input.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from brainage.eval import find_checkpoint


def load_module(run_dir: Path, ckpt: Path, metrics):
    cfg = OmegaConf.load(run_dir / "config.yaml")
    age_shift = metrics.age_shift.item() if "age_shift" in metrics else 0.0
    module = instantiate(cfg.model, age_scale=metrics.age_scale.item(), age_shift=age_shift, optimizer=None, scheduler=None)
    module.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
    return module.eval(), cfg


def extract(run_dir: Path, tags: list[str], out: Path):
    metrics = torch.load(run_dir / "metrics.pt", weights_only=False)
    cfg = OmegaConf.load(run_dir / "config.yaml")
    dm = instantiate(cfg.data)
    dm.restore_metrics(metrics)
    dm.setup("fit")
    dm.train_set.set_transform(dm.preprocess)  # no flips: deterministic embeddings
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for tag in tags:
        src = find_checkpoint(run_dir, tag)
        snap = out / f"{tag}.ckpt"
        shutil.copy(src, snap)  # last.ckpt is rewritten every epoch while training runs
        epoch = torch.load(snap, map_location="cpu", weights_only=False)["epoch"]
        module, _ = load_module(run_dir, snap, metrics)
        module.to(device)
        rows = {"name": [], "split": [], "age": [], "emb": [], "pred": []}
        with torch.no_grad():
            for split in ("train", "val"):
                for batch in dm.eval_dataloader(split):
                    inputs, age = module._unpack(batch)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    emb = module.embedder(inputs)
                    rows["emb"].append(emb.cpu())
                    rows["pred"].append(module.head(emb).squeeze(-1).mul(module.age_scale).add(module.age_shift).cpu())
                    rows["age"].append(age.float())
                    rows["name"] += list(batch["name"])
                    rows["split"] += [split] * len(age)
        data = {
            "name": rows["name"],
            "split": np.array(rows["split"]),
            "age": torch.cat(rows["age"]).numpy(),
            "emb": torch.cat(rows["emb"]),
            "pred": torch.cat(rows["pred"]).numpy(),
            "epoch": epoch,
            "src": str(src),
        }
        torch.save(data, out / f"emb_{tag}.pt")
        print(f"{tag}: epoch {epoch}, {len(data['age'])} subjects, emb {tuple(data['emb'].shape)} -> {out}/emb_{tag}.pt")


def cv_ridge(X: np.ndarray, y: np.ndarray, folds: int = 10, seed: int = 0) -> np.ndarray:
    """Out-of-fold ridge predictions; alpha picked by out-of-fold MAE."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(y)) % folds
    best = None
    for alpha in (1e-2, 1e-1, 1, 10, 100, 1000):
        oof = np.empty_like(y)
        for f in range(folds):
            tr, te = fold != f, fold == f
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            A = (X[tr] - mu) / sd
            A1 = np.c_[A, np.ones(len(A))]
            reg = alpha * np.eye(A1.shape[1])
            reg[-1, -1] = 0
            w = np.linalg.solve(A1.T @ A1 + reg, A1.T @ y[tr])
            oof[te] = np.c_[(X[te] - mu) / sd, np.ones(te.sum())] @ w
        mae = np.abs(oof - y).mean()
        if best is None or mae < best[0]:
            best = (mae, alpha, oof)
    return best[2], best[1]


def silu_grad(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    return s * (1 + x * (1 - s))


def analyze(run_dir: Path, tags: list[str], out: Path, old_age: float):
    metrics = torch.load(run_dir / "metrics.pt", weights_only=False)
    for tag in tags:
        d = torch.load(out / f"emb_{tag}.pt", weights_only=False)
        module, _ = load_module(run_dir, out / f"{tag}.ckpt", metrics)
        head, scale = module.head, module.age_scale
        age, emb = d["age"], d["emb"].float()

        # walk the head, keeping every hidden pre-activation and post-activation
        layers, pre, post = list(head.layers), [], []
        x = emb
        with torch.no_grad():
            for layer in layers:
                if isinstance(layer, torch.nn.Linear) and layer is not layers[-1]:
                    x = layer(x)
                    pre.append(x.clone())
                elif isinstance(layer, torch.nn.Dropout):
                    continue
                else:
                    x = layer(x)
                    if layer is not layers[-1]:
                        post.append(x.clone())
            pred = x.squeeze(-1).numpy() * scale + module.age_shift
        assert np.allclose(pred, d["pred"], atol=1e-3), "cached and recomputed predictions differ"

        # input gradient of the head, per sample, in years per unit embedding
        e = emb.clone().requires_grad_(True)
        (head(e).sum() * scale).backward()
        gnorm = e.grad.norm(dim=1).numpy()

        plateau = pred > pred.max() - 1.0
        old = age >= old_age
        print(f"\n===== {tag}: epoch {d['epoch']} ({d['src']}) =====")
        print(f"pred range {pred.min():.2f} .. {pred.max():.2f};  plateau (pred > max-1): {plateau.sum()} subjects, "
              f"true ages {age[plateau].min():.0f}..{age[plateau].max():.0f};  old (age>={old_age:.0f}): {old.sum()}")
        mae_old = np.abs(pred[old] - age[old]).mean()
        print(f"head output on old group: mean pred {pred[old].mean():.2f} vs mean age {age[old].mean():.2f} (MAE {mae_old:.2f})")

        print("\nlinear probe (10-fold CV ridge, all 350 subjects) at each stage — can that layer still order the old group?")
        print(f"{'stage':<14}{'dim':>5}{'MAE all':>9}{'MAE old':>9}{'bias old':>9}{'r old':>7}{'slope old':>10}")

        def row(name, X):
            X = np.asarray(X, dtype=np.float64)
            p, _ = cv_ridge(X, age) if X.shape[1] > 1 else (X[:, 0], None)
            slope = np.polyfit(age[old], p[old], 1)[0]
            r = np.corrcoef(age[old], p[old])[0, 1]
            print(f"{name:<14}{X.shape[1]:>5}{np.abs(p - age).mean():>9.2f}{np.abs(p[old] - age[old]).mean():>9.2f}"
                  f"{(p[old] - age[old]).mean():>+9.2f}{r:>7.2f}{slope:>10.2f}")

        row("embedding", emb.numpy())
        for i, h in enumerate(post):
            row(f"hidden {i + 1}", h.numpy())
        row("head output", pred[:, None])
        print("  (slope old: d probe / d true age within the old group; 1 = tracks age, ~0 = flat)")

        print("\nSiLU pre-activations: share of units in the flat negative tail (pre < -1.28 and |SiLU'| < 0.1)")
        print(f"{'layer':<10}{'plateau':>9}{'others':>9}{'mean pre P':>12}{'mean pre O':>12}{'dead all':>10}")
        for i, z in enumerate(pre):
            flat = ((z < -1.28) & (silu_grad(z).abs() < 0.1)).float()
            dead_all = (flat.mean(0) > 0.99).float().mean().item()  # flat for every subject
            print(f"hidden {i + 1:<3}{flat[plateau].mean():>9.2%}{flat[~plateau].mean():>9.2%}"
                  f"{z[plateau].mean():>12.2f}{z[~plateau].mean():>12.2f}{dead_all:>10.2%}")

        print(f"\nhead input-gradient norm |d pred/d emb| (years per unit): plateau median {np.median(gnorm[plateau]):.3f}, "
              f"others median {np.median(gnorm[~plateau]):.3f}, old {np.median(gnorm[old]):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("stage", choices=["extract", "analyze"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ckpt", nargs="+", default=["best", "last"])
    parser.add_argument("--old-age", type=float, default=72.0)
    args = parser.parse_args()
    out = args.run / "diag"
    out.mkdir(exist_ok=True)
    if args.stage == "extract":
        extract(args.run, args.ckpt, out)
    else:
        analyze(args.run, args.ckpt, out, args.old_age)


if __name__ == "__main__":
    main()
