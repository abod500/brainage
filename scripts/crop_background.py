"""Find the largest crop that removes only background (zero in every channel of every subject).

    uv run python scripts/crop_background.py --out crop.png --multiple 16 [hydra overrides]

Cropped sizes are rounded up to a multiple of ``--multiple`` by cropping less; prints the ``crop`` config line.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from tqdm import tqdm

from brainage import CONFIG_DIR

AXES = "xyz"


def foreground_mask(subject, channels) -> np.ndarray:
    """Voxels that are non-zero in any channel."""
    mask = None
    for name in channels:
        data = subject[name].data[0].numpy() != 0
        mask = data if mask is None else mask | data
    return mask


def extent(mask) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis first and last foreground index."""
    lo, hi = [], []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        present = np.flatnonzero(mask.any(axis=other))
        lo.append(present[0])
        hi.append(present[-1])
    return np.array(lo), np.array(hi)


def round_up_to_multiple(shape, margins, multiple):
    """Crop less so every cropped size is a multiple of ``multiple`` (never touches the brain)."""
    out = dict(margins)
    for axis in range(3):
        size = shape[axis] - margins[axis, 0] - margins[axis, 1]
        extra = -size % multiple
        if extra > margins[axis, 0] + margins[axis, 1]:
            raise ValueError(f"axis {AXES[axis]}: cannot reach a multiple of {multiple} within {shape[axis]}")
        back = min(extra, margins[axis, 1])
        out[axis, 1] -= back
        out[axis, 0] -= extra - back
    return out


def crop_sequence(shape, margins, order):
    """Yield ``(label, shape)`` after cropping each ``(axis, side)`` margin in turn (side 0: low index)."""
    shape = list(shape)
    for axis, side in order:
        shape[axis] -= margins[axis, side]
        yield f"{AXES[axis]} {'bottom' if side == 0 else 'top'} -{margins[axis, side]}", tuple(shape)


def plot(freq, margins, path):
    """Foreground frequency projected along each axis, with the common crop box."""
    shape = freq.shape
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained")
    for axis, ax in enumerate(axes):
        p, q = [a for a in range(3) if a != axis]
        im = ax.imshow(freq.max(axis=axis).T, origin="lower", cmap="magma", vmin=0, vmax=1)
        x0, x1 = margins[p, 0] - 0.5, shape[p] - 1 - margins[p, 1] + 0.5
        y0, y1 = margins[q, 0] - 0.5, shape[q] - 1 - margins[q, 1] + 0.5
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#e03131", linewidth=1.5)
        ax.set_xlabel(f"{AXES[p]}  (bottom {margins[p, 0]}, top {margins[p, 1]} voxels cropped)", fontsize=9)
        ax.set_ylabel(f"{AXES[q]}  (bottom {margins[q, 0]}, top {margins[q, 1]})", fontsize=9)
        ax.set_title(f"projected along {AXES[axis]}", fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.8, label="fraction of subjects with brain")
    final = tuple(shape[a] - margins[a, 0] - margins[a, 1] for a in range(3))
    fig.suptitle(f"shape {tuple(shape)} -> {final} (red box: the crop)", fontsize=12)
    fig.savefig(path, dpi=130)
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", default="crop.png")
    parser.add_argument("--multiple", type=int, default=16, help="round cropped sizes up to a multiple of this")
    args, overrides = parser.parse_known_args()
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        cfg = compose("train", overrides=overrides)
    dm = instantiate(cfg.data)
    dm.prepare_dataset()
    channels = list(dm.channels)

    shapes, lows, highs = {}, [], []
    n_counted = 0
    counts = None  # per-voxel number of subjects with brain (first shape seen only)
    for subject in tqdm(dm.subjects, desc="foreground extent"):
        subject.load()
        mask = foreground_mask(subject, channels)
        shape = mask.shape
        lo, hi = extent(mask)
        shapes[shape] = shapes.get(shape, 0) + 1
        if counts is None:
            counts = np.zeros(shape, dtype=np.uint16)
        if counts.shape == shape:
            counts += mask
            n_counted += 1
        lows.append(lo)
        highs.append(hi)
        if not dm.preload:
            subject.unload()

    print(f"\nchannels: {channels}   subjects: {len(dm.subjects)}")
    for shape, n in sorted(shapes.items(), key=lambda kv: -kv[1]):
        print(f"actual shape {shape}: {n} subjects")
    if len(shapes) > 1:
        print("WARNING: shapes differ, margins below are only valid for the most common shape")
    shape = max(shapes, key=shapes.get)

    # Largest margin that is background in every subject
    margins = {}
    for axis in range(3):
        margins[axis, 0] = int(np.min([lo[axis] for lo in lows]))
        margins[axis, 1] = int(np.min([shape[axis] - 1 - hi[axis] for hi in highs]))

    print("\nbackground margins common to all subjects (voxels):")
    for axis in range(3):
        print(f"  {AXES[axis]}: bottom {margins[axis, 0]:>3}   top {margins[axis, 1]:>3}")
    tight = tuple(shape[a] - margins[a, 0] - margins[a, 1] for a in range(3))
    margins = round_up_to_multiple(shape, margins, args.multiple)
    print(f"\ntightest crop {tight}; rounded up to multiples of {args.multiple}, margins used:")
    for axis in range(3):
        print(f"  {AXES[axis]}: bottom {margins[axis, 0]:>3}   top {margins[axis, 1]:>3}")

    sides = [(axis, side) for axis in range(3) for side in (0, 1)]
    orders = {
        "smallest margin first": sorted(sides, key=lambda s: (margins[s], s[1], s[0])),
        "bottom first": sorted(sides, key=lambda s: (s[1], s[0])),
    }
    for title, order in orders.items():
        print(f"\ncrop, {title}:")
        print(f"  {'start':<22}{shape}")
        for label, new_shape in crop_sequence(shape, margins, order):
            print(f"  {label:<22}{new_shape}")

    plot(counts / n_counted, margins, args.out)

    voxels = int(np.prod(shape))
    final = [shape[a] - margins[a, 0] - margins[a, 1] for a in range(3)]
    config_crop = [int(margins[axis, side]) for axis in range(3) for side in (0, 1)]
    print(f"\nconfig line:  crop: {config_crop}   # tio.Crop order [x_ini, x_fin, y_ini, y_fin, z_ini, z_fin]")
    print(f"\nfinal shape {tuple(final)} keeps {np.prod(final) / voxels:.1%} of the voxels")


if __name__ == "__main__":
    main()
