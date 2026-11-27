"""Exact foreground percentiles over many volumes, holding one subject in memory at a time."""

from collections.abc import Iterator, Sequence

import numpy as np
import torchio as tio
from tqdm import tqdm

N_BINS = 1 << 16


def sortable_keys(values: np.ndarray) -> np.ndarray:
    """Order-preserving uint32 keys of float32 values.

    The float-flip trick from M. Herf, "Radix Tricks" (2001), http://stereopsis.com/radix.html.
    """
    bits = values.view(np.uint32)
    return np.where(bits >> 31, ~bits, bits | np.uint32(0x80000000))


def foreground(subject: tio.Subject, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Non-zero voxels of one channel and their sortable keys."""
    values = subject[name].data.numpy().astype(np.float32, copy=False).ravel()
    values = values[values != 0]
    return values, sortable_keys(values)


def each_loaded(subjects: Sequence[tio.Subject], unload: bool, desc: str) -> Iterator[tio.Subject]:
    """Yield the subjects loaded one at a time, unloading each afterwards if ``unload``."""
    for subject in tqdm(subjects, desc=desc):
        subject.load()
        yield subject
        if unload:
            subject.unload()


def foreground_percentiles(
    subjects: Sequence[tio.Subject], channels: Sequence[str], q: float, unload: bool = True
) -> dict[str, float]:
    """``np.percentile(q)`` of each channel's pooled non-zero voxels, computed in two streaming passes.

    Pass 1 histograms the top 16 bits of the sortable keys (no value range needed); pass 2 keeps only
    the voxels in the bin(s) holding the percentile ranks and interpolates between them exactly.
    """
    counts = {name: np.zeros(N_BINS, dtype=np.int64) for name in channels}
    for subject in each_loaded(subjects, unload, "channel scales (1/2)"):
        for name in channels:
            _, keys = foreground(subject, name)
            counts[name] += np.bincount(keys >> 16, minlength=N_BINS)

    targets = {}
    for name in channels:
        total = int(counts[name].sum())
        position = q / 100 * (total - 1)
        lo = int(np.floor(position))
        hi = min(lo + 1, total - 1)
        cum = np.cumsum(counts[name])
        bins = [int(np.searchsorted(cum, rank, side="right")) for rank in (lo, hi)]
        below = int(cum[bins[0]] - counts[name][bins[0]])
        targets[name] = (bins, lo - below, hi - below, position - lo)

    kept = {name: [] for name in channels}
    for subject in each_loaded(subjects, unload, "channel scales (2/2)"):
        for name in channels:
            values, keys = foreground(subject, name)
            kept[name].append(values[np.isin(keys >> 16, targets[name][0])])

    scales = {}
    for name in channels:
        _, lo, hi, frac = targets[name]
        values = np.sort(np.concatenate(kept[name])).astype(np.float64)
        scales[name] = float(values[lo] + (values[hi] - values[lo]) * frac)
    return scales
