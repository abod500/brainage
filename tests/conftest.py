"""Shared fixtures: a small synthetic MPM dataset."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torchio as tio

SHAPE = (12, 14, 10)  # deliberately not a multiple of anything
N_PATIENTS = 10
SUFFIX = {"r1": "R1", "mt": "MT", "r2s": "R2S"}
CHANNELS = tuple(SUFFIX)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    """``labels.csv`` plus ``MPM/images/<patient>/SCAN1/<patient>_SCAN1_<R1|MT|R2S>.nii.gz`` with a zero background."""
    root = tmp_path_factory.mktemp("mpm")
    rng = np.random.default_rng(0)
    rows = ["patient,age"]
    for i in range(N_PATIENTS):
        name = f"SUBJ_{i:02d}"
        rows.append(f"{name},{20 + 5 * i}")
        scan_dir = root / "MPM" / "images" / name / "SCAN1"
        scan_dir.mkdir(parents=True)
        brain = np.zeros(SHAPE, dtype=np.float32)
        brain[2:-2, 2:-2, 2:-2] = 1
        for ch, suffix in SUFFIX.items():
            scale = {"r1": 1000.0, "mt": 2.0, "r2s": 0.1}[ch]
            vol = brain * rng.uniform(0.1, 1.0, SHAPE).astype(np.float32) * scale
            tio.ScalarImage(tensor=torch.from_numpy(vol)[None]).save(scan_dir / f"{name}_SCAN1_{suffix}.nii.gz")
    (root / "labels.csv").write_text("\n".join(rows) + "\n")
    return root
