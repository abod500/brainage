"""Scan the dataset for subjects whose images are missing, unreadable, empty or non-finite.

Usage: python scripts/check_data.py <dataset_root> [--channels R1 MT R2s MPRAGE] [--out bad_subjects.csv]
"""

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm


def check(root: Path, patient: str, token: str) -> str:
    """Empty string if the channel is fine, else the reason it is not."""
    files = sorted(root.glob(f"*/images/{patient}/*/*_{token}.nii*"))
    if not files:
        return "missing"
    # a plain .nii next to a .nii.gz is a duplicate: check the .nii.gz, which is the one the datamodule loads
    path = next((f for f in files if f.name.endswith(".nii.gz")), files[0])
    try:
        data = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    except Exception as e:  # corrupt / truncated file
        return f"unreadable ({type(e).__name__})"
    if data.ndim != 3:
        return f"not 3D {data.shape}"
    if not np.isfinite(data).all():
        return "non-finite"
    if not (data != 0).any():
        return "empty (all zero)"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--channels", nargs="+", default=["R1", "MT", "R2s", "MPRAGE"])
    ap.add_argument("--out", default="bad_subjects.csv")
    args = ap.parse_args()
    root = Path(args.root)
    ids = pd.read_csv(root / "metadata" / "scan_metadata.csv")["anonymous_ID"].tolist()
    rows = []
    for patient in tqdm(ids):
        for token in args.channels:
            reason = check(root, patient, token)
            if reason:
                rows.append((patient, token, reason))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "channel", "problem"])
        w.writerows(rows)
    print(f"{len({r[0] for r in rows})} / {len(ids)} subjects with a problem; {len(rows)} issues -> {args.out}")
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
