"""Pool the 5-fold CV predictions of qMRI (jobs 0-4) and MPRAGE (jobs 5-9) into one table of all subjects.

Usage (from ~/brainage):  uv run python experiment/main/summarize_cv.py runs/main_cv
Writes <run dir>/summary/: pooled_predictions.csv, results_by_age.csv, parity_pooled.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/main_cv")
groups = {"qMRI": range(0, 5), "MPRAGE": range(5, 10)}
out = run_dir / "summary"
out.mkdir(exist_ok=True)

# 1. one table: patient, age, fold, pred_qMRI, pred_MPRAGE
tables = []
for name, jobs in groups.items():
    for fold, j in enumerate(jobs):
        p = pd.read_csv(run_dir / str(j) / "eval_val" / "predictions.csv")
        p = p[["patient", "age", "pred"]].rename(columns={"pred": f"pred_{name}"})
        p["fold"] = fold
        tables.append((name, p))
qmri = pd.concat([t for n, t in tables if n == "qMRI"])
mprage = pd.concat([t for n, t in tables if n == "MPRAGE"])
df = qmri.merge(mprage[["patient", "fold", "pred_MPRAGE"]], on=["patient", "fold"], validate="one_to_one")
assert len(df) == len(qmri) == len(mprage), "qMRI and MPRAGE folds do not contain the same patients"
assert df.patient.is_unique, "a patient appears in more than one validation fold"
for name in groups:
    df[f"abserr_{name}"] = (df[f"pred_{name}"] - df.age).abs()
df.to_csv(out / "pooled_predictions.csv", index=False)

# 2. pooled metrics over all subjects (each predicted once, by the model that never trained on them)
print(f"Pooled over {len(df)} subjects (each predicted once, as a held-out subject):")
for name in groups:
    e = df[f"pred_{name}"] - df.age
    r = np.corrcoef(df.age, df[f"pred_{name}"])[0, 1]
    print(f"  {name:6s} MAE {e.abs().mean():.2f} | median AE {e.abs().median():.2f} | RMSE {np.sqrt((e**2).mean()):.2f}"
          f" | bias {e.mean():+.2f} | r {r:.3f}")

# 3. paired comparison on the same subjects
d = df.abserr_qMRI - df.abserr_MPRAGE
print(f"\nPer subject, |error| qMRI - |error| MPRAGE: mean {d.mean():+.2f} y, median {d.median():+.2f} y;"
      f" qMRI closer for {(d < 0).sum()} of {len(d)} subjects")
try:
    from scipy.stats import wilcoxon
    print(f"Wilcoxon signed-rank test (paired, two-sided): p = {wilcoxon(df.abserr_qMRI, df.abserr_MPRAGE).pvalue:.4f}")
except ImportError:
    print("(scipy not installed: no Wilcoxon test)")

# 4. MAE by age group
bins = [39, 49, 59, 69, 81]
labels = ["40-49", "50-59", "60-69", "70-80"]
df["age_group"] = pd.cut(df.age, bins=bins, labels=labels)
by_age = df.groupby("age_group", observed=True).agg(
    n=("age", "size"),
    MAE_qMRI=("abserr_qMRI", "mean"),
    MAE_MPRAGE=("abserr_MPRAGE", "mean"),
    bias_qMRI=("pred_qMRI", lambda s: (s - df.loc[s.index, "age"]).mean()),
    bias_MPRAGE=("pred_MPRAGE", lambda s: (s - df.loc[s.index, "age"]).mean()),
).round(2)
by_age.to_csv(out / "results_by_age.csv")
print("\nBy age group (bias > 0: predicted too old):")
print(by_age.to_string())

# 5. pooled parity plot, both inputs side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
lo, hi = df.age.min() - 2, df.age.max() + 2
for ax, name in zip(axes, groups):
    ax.scatter(df.age, df[f"pred_{name}"], s=12, alpha=0.6, c=df.fold, cmap="tab10", vmin=0, vmax=9)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    mae = df[f"abserr_{name}"].mean()
    r = np.corrcoef(df.age, df[f"pred_{name}"])[0, 1]
    ax.set_title(f"{name}: MAE {mae:.2f} y, r = {r:.2f} (n = {len(df)})")
    ax.set_xlabel("true age (years)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal"); ax.grid(alpha=0.3)
axes[0].set_ylabel("predicted age (years)")
fig.suptitle("5-fold CV, held-out predictions (colour = fold)")
fig.tight_layout()
fig.savefig(out / "parity_pooled.png", dpi=150)
print(f"\nSaved: {out}/pooled_predictions.csv, results_by_age.csv, parity_pooled.png")
