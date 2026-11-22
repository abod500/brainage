"""Plot normalized samples from a datamodule's dataloader.

    uv run python scripts/visualize_batch.py data=random data.batch_size=4 --out batch.png
    uv run python scripts/visualize_batch.py data=kfold data.fold=1 --split val

Everything that is not ``--out`` / ``--split`` is passed to Hydra as config overrides.
One row per subject in the batch (mid axial slice of every channel, shown on the same
0..1 grey scale), plus a bottom row with the normalized foreground intensity histogram
of each channel; the dashed line marks 1.0, i.e. the train-set percentile.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
INK, MUTED, BAR = "#1f2328", "#6b7280", "#3b6ea5"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", default="batch.png")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    args, overrides = parser.parse_known_args()

    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        cfg = compose("config", overrides=overrides)
    dm = instantiate(cfg.data)
    dm.setup("fit")
    loader = dm.train_dataloader() if args.split == "train" else dm.val_dataloader()
    batch = next(iter(loader))

    channels = list(dm.channels)
    n = len(batch["name"])
    fig, axes = plt.subplots(
        n + 1, len(channels), figsize=(3.2 * len(channels), 3.0 * n + 2.6),
        gridspec_kw={"height_ratios": [1] * n + [0.7]}, layout="constrained",
    )
    for j, ch in enumerate(channels):
        vol = batch[ch]["data"][:, 0].numpy()  # (B, X, Y, Z), already normalized
        for i in range(n):
            ax = axes[i, j]
            ax.imshow(vol[i, :, :, vol.shape[3] // 2].T, cmap="gray", vmin=0, vmax=1, origin="lower")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(ch.upper(), color=INK, fontsize=12, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{batch['name'][i]}\nage {float(batch['age'][i]):.0f}", color=INK, fontsize=9)
        fg = vol[vol != 0]
        ax = axes[n, j]
        ax.hist(fg, bins=100, color=BAR, linewidth=0)
        ax.axvline(1.0, color=INK, linestyle="--", linewidth=1)
        ax.set_xlabel("normalized intensity (foreground voxels)", color=MUTED, fontsize=8)
        ax.set_yticks([])
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.text(0.98, 0.9, f"max {fg.max():.2f}", transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=8)

    scales = ", ".join(f"{c} ÷ {dm.channel_scales[c]:.3g}" for c in channels)
    fig.suptitle(f"{args.split} batch after preprocessing — {scales}", color=INK, fontsize=11)
    fig.savefig(args.out, dpi=130, facecolor="white")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
