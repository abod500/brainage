"""LightningDataModules for the MPM brain-age dataset.

Meant to be built with Hydra (``_target_: brainage.data.datamodule.RandomBrainDataModule``)
and passed to a Lightning ``Trainer``: ``__init__`` only stores plain config values, and all
the work (loading patients/subjects, channel scales, partitioning, datasets) happens in
``setup``, which the ``Trainer`` calls.
"""
#%%
from dataclasses import dataclass
from pathlib import Path
import os

import lightning as L
import torchio as tio
import xarray as xr
from tqdm import tqdm

from torchio.data import SubjectsLoader

import numpy as np
import pandas as pd


def load_patients(label_path) -> xr.Dataset:
    """Read the label CSV (first column patient id, second age) into one entry per patient."""
    patients_df = pd.read_csv(label_path)
    id_col, age_col = patients_df.columns[:2]
    ages = patients_df.groupby(id_col, sort=True)[age_col].mean().rename("age").rename_axis("patient")
    return xr.Dataset.from_dataframe(ages.to_frame()).set_coords("age")


class ChannelScale(tio.IntensityTransform):
    """Divide each channel by a fixed, precomputed scale (``{channel name: scale}``)."""

    def __init__(self, scales: dict[str, float], **kwargs):
        super().__init__(**kwargs)
        self.scales = dict(scales)
        self.args_names = ["scales"]

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        for name, scale in self.scales.items():
            subject[name].set_data(subject[name].data / scale)
        return subject


@dataclass
class Partition:
    """Names of the patients in the train and validation sets (``fold`` for k-fold only)."""

    train: list[str]
    val: list[str]
    fold: int | None = None


class BrainDataModule(L.LightningDataModule):
    """Base datamodule: loads the subjects and builds whole-volume loaders.

    Subclasses decide how patients are split by implementing ``_partition_subjects``.
    Every argument is a plain config value, so subclasses can be created with
    ``hydra.utils.instantiate``. After ``setup``, ``self.metrics`` is an ``xarray.Dataset``
    holding the ``split`` tag per patient and the ``intensity_scale`` per channel.
    """

    def __init__(
        self,
        batch_size: int,
        data_dir: str,
        label_dir: str,
        image_dir: str,
        num_workers: int,
        channels: dict[str, str],
        resol: float,
        drop_last: bool,
        aug_check: bool,
        aug_scale: float,
        preload: bool,
        seed: int = 0,
        scale_percentile: float = 99.5,
        crop: list[int] | None = None,
        **kwargs,
    ):

        super().__init__()
        self.batch_size = batch_size
        self.data_dir = data_dir
        self.label_dir = Path(os.path.join(self.data_dir, label_dir))
        self.image_dir = Path(os.path.join(self.data_dir, image_dir))
        self.num_workers = num_workers
        self.channels = {str(name): str(token) for name, token in channels.items()}
        self.resol = resol
        self.drop_last = drop_last
        self.aug_check = aug_check
        self.aug_scale = aug_scale
        self.preload = preload
        self.seed = seed
        self.scale_percentile = scale_percentile
        self.crop = None if crop is None else tuple(int(c) for c in crop)
        self.patients_ds = None
        self.patients = None
        self.subjects = None
        self.metrics = None
        self.channel_scales = None
        self._scales_train = None  # train patients the cached channel_scales were fit on

    def prepare_dataset(self):
        self.patients_ds = load_patients(self.label_dir)
        self.patients = self.patients_ds.patient.values.tolist()
        self.subjects = []
        for patient, age in zip(self.patients, self.patients_ds.age.values):
            images = {
                name: tio.ScalarImage(self.image_dir.glob(f"{patient}*{token}*nii.gz"))
                for name, token in self.channels.items()
            }
            subject = tio.Subject(**images, name=patient, age=age)
            self.subjects.append(subject)

        if self.preload:
            for subject in tqdm(self.subjects):
                subject.load()

    def _foreground_keys(self, subject: tio.Subject, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Foreground (non-zero) voxels of one channel and their order-preserving uint32 keys."""
        values = subject[name].data.numpy().astype(np.float32, copy=False).ravel()
        values = values[values != 0]
        bits = values.view(np.uint32)
        keys = np.where(bits >> 31, ~bits, bits | np.uint32(0x80000000))
        return values, keys

    def _for_each_subject(self, subjects):
        """Yield the subjects one at a time, unloading each afterwards unless ``preload``."""
        for subject in tqdm(subjects, desc="channel scales"):
            subject.load()
            yield subject
            if not self.preload:
                subject.unload()

    def compute_channel_scales(self, subjects: list[tio.Subject]) -> dict[str, float]:
        """``scale_percentile`` of each channel's intensities over ``subjects`` (the train set).

        Computed on foreground (non-zero) voxels only, since the
        images are skull-stripped and the background would otherwise dominate. The
        result equals ``np.percentile`` of the pooled voxels but never holds more than
        one subject in memory: pass 1 histograms the voxels on the top 16 bits of their
        float32 representation (no value range needed), pass 2 keeps only the voxels in
        the bin(s) holding the percentile ranks and interpolates exactly.
        """
        n_bins = 1 << 16
        counts = {name: np.zeros(n_bins, dtype=np.int64) for name in self.channels}
        for subject in self._for_each_subject(subjects):
            for name in self.channels:
                _, keys = self._foreground_keys(subject, name)
                counts[name] += np.bincount(keys >> 16, minlength=n_bins)

        # Ranks (0-based, in the sorted pooled voxels) np.percentile interpolates between
        targets = {}
        for name in self.channels:
            total = int(counts[name].sum())
            position = self.scale_percentile / 100 * (total - 1)
            lo = int(np.floor(position))
            hi = min(lo + 1, total - 1)
            cum = np.cumsum(counts[name])
            bins = [int(np.searchsorted(cum, rank, side="right")) for rank in (lo, hi)]
            below = int(cum[bins[0]] - counts[name][bins[0]])  # voxels in bins before the first
            targets[name] = (bins, lo - below, hi - below, position - lo)

        kept = {name: [] for name in self.channels}
        for subject in self._for_each_subject(subjects):
            for name in self.channels:
                values, keys = self._foreground_keys(subject, name)
                wanted = np.isin(keys >> 16, targets[name][0])
                kept[name].append(values[wanted])

        scales = {}
        for name in self.channels:
            _, lo, hi, frac = targets[name]
            values = np.sort(np.concatenate(kept[name])).astype(np.float64)
            scales[name] = float(values[lo] + (values[hi] - values[lo]) * frac)
        return scales

    def get_preprocessing_transform(self):
        """Optional ``tio.Crop`` (``crop`` in the config), then channel-wise scaling by the
        train-set percentile (see ``compute_channel_scales``).

        The crop should only remove background, so it does not change the scales.
        """
        scale = ChannelScale(self.channel_scales)
        if self.crop is None:
            return scale
        return tio.Compose([tio.Crop(self.crop), scale])

    def get_augmentation_transform(self):
        """No augmentation by default; override in a subclass (applied when ``aug_check``)."""
        return tio.Compose([])

    def _partition_subjects(self, patients: list[str]) -> Partition:
        """Split ``patients`` (sorted names) into train and validation sets."""
        raise NotImplementedError

    def log_channel_scales(self):
        """Record the channel scales as ``intensity_scale`` (dim ``channel``) on ``self.metrics``."""
        if self.metrics is None:
            self.metrics = self.patients_ds
        scales = xr.DataArray(
            [self.channel_scales[name] for name in self.channels],
            dims="channel",
            coords={"channel": list(self.channels)},
            attrs={"percentile": self.scale_percentile},
        )
        self.metrics = self.metrics.assign(intensity_scale=scales)

    def tag_patients(self, partition: Partition):
        """Record ``partition`` as a ``split`` coordinate on ``self.metrics``."""
        if self.metrics is None:
            self.metrics = self.patients_ds
        names = self.metrics["patient"].values
        split = np.full(names.shape, "", dtype="<U5")
        split[np.isin(names, partition.train)] = "train"
        split[np.isin(names, partition.val)] = "val"
        self.metrics = self.metrics.assign_coords(split=("patient", split))
        if partition.fold is not None:
            self.metrics.attrs["fold"] = partition.fold

    def setup(self, stage=None):
        """
        Set up the datasets and data loaders (called by the ``Trainer``; safe to call again).
        """
        if self.subjects is None:
            self.prepare_dataset()
        # Split patients into training and validation sets
        partition = self._partition_subjects(sorted(self.patients))
        self.tag_patients(partition)
        by_name = {subject.name: subject for subject in self.subjects}
        train_subjects = [by_name[p] for p in partition.train]
        val_subjects = [by_name[p] for p in partition.val]

        # Channel scales are fit on the train subjects only (no validation leakage); they are
        # recomputed when the partition changes (e.g. another k-fold ``fold``), else reused.
        if self.channel_scales is None or self._scales_train != partition.train:
            self.channel_scales = self.compute_channel_scales(train_subjects)
            self._scales_train = list(partition.train)
        self.log_channel_scales()

        # Get preprocessing and augmentation transforms
        self.preprocess = self.get_preprocessing_transform()
        self.augment = self.get_augmentation_transform()

        # Combine preprocessing and augmentation if aug_check is True
        if self.aug_check:
            self.transform = tio.Compose([self.preprocess, self.augment])
        else:
            self.transform = self.preprocess

        # Whole-volume datasets (no patch sampling): each item is a full subject
        self.train_set = tio.SubjectsDataset(train_subjects, transform=self.transform)
        self.val_set = tio.SubjectsDataset(val_subjects, transform=self.transform)

    def train_dataloader(self):
        """Training loader: whole volumes, shuffled. Needs all volumes to share one shape."""
        return SubjectsLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=self.drop_last,
        )

    def val_dataloader(self):
        """Validation loader: whole volumes, fixed order."""
        return SubjectsLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
        )


class RandomBrainDataModule(BrainDataModule):
    """Random, seeded train/val split: ``1 - train_val_ratio`` of the patients are validation."""

    def __init__(self, train_val_ratio: float, **kwargs):
        super().__init__(**kwargs)
        self.train_val_ratio = train_val_ratio

    def _partition_subjects(self, patients: list[str]) -> Partition:
        n = len(patients)
        order = np.random.default_rng(self.seed).permutation(n)
        n_val = round((1 - self.train_val_ratio) * n)
        val = sorted(patients[i] for i in order[:n_val])
        train = sorted(patients[i] for i in order[n_val:])
        return Partition(train=train, val=val)


class KFoldBrainDataModule(BrainDataModule):
    """Random, seeded k-fold split: fold ``fold`` is validation, the other folds are train.

    Fold sizes differ by at most one patient.
    """

    def __init__(self, n_splits: int, fold: int, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= fold < n_splits:
            raise ValueError(f"fold must be in [0, {n_splits}), got {fold}")
        self.n_splits = n_splits
        self.fold = fold

    def _partition_subjects(self, patients: list[str]) -> Partition:
        n = len(patients)
        folds = np.empty(n, dtype=int)
        folds[np.random.default_rng(self.seed).permutation(n)] = np.arange(n) % self.n_splits
        val = [p for p, f in zip(patients, folds) if f == self.fold]
        train = [p for p, f in zip(patients, folds) if f != self.fold]
        return Partition(train=train, val=val, fold=self.fold)


#%%
if __name__=="__main__":
    from hydra.utils import instantiate

    brain = instantiate(
        {
            "_target_": "brainage.data.datamodule.RandomBrainDataModule",
            "batch_size": 4,
            "data_dir": "/home/abdalla-abdelwahed/Projects/brainage/data/",
            "label_dir": "./subject_age_distribution.csv",
            "image_dir": "MPM_skullstripped_anonymized_v3_subsample_350_unique",
            "train_val_ratio": 0.8,
            "num_workers": 1,
            "channels": {"r1": "R1", "mt": "MT", "r2s": "R2S"},
            "resol": 1.0,
            "drop_last": True,
            "aug_check": True,
            "aug_scale": 0.3,
            "preload": False,
        }
    )
    brain.prepare_dataset()
    print(brain.subjects[0].name)
# %%
