"""LightningDataModules for the MPM brain-age dataset.

Meant to be built with Hydra (``_target_: brainage.data.datamodule.RandomBrainDataModule``)
and passed to a Lightning ``Trainer``: ``__init__`` only stores plain config values, and all
the work (loading patients/subjects, channel scales, partitioning, datasets) happens in
``setup``, which the ``Trainer`` calls.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import os

import lightning as L
import torchio as tio
import xarray as xr
from tqdm import tqdm

from torchio.data import SubjectsLoader

import numpy as np
import pandas as pd
import torch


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


def preprocessing_from_metrics(metrics: xr.Dataset) -> dict:
    """The datamodule settings a metrics file was made with (config keys ``channels``, ``crop``,
    ``resol``, ``scale_percentile``), so that data built from the file is preprocessed the same way.

    ``channels`` is a list when every key is its own filename token, else a ``{key: token}`` mapping.
    """
    channels = json.loads(metrics.attrs["channels"])
    return {
        "channels": list(channels) if all(k == v for k, v in channels.items()) else channels,
        "crop": [int(c) for c in metrics.attrs["crop"]] if "crop" in metrics.attrs else None,
        "resol": float(metrics.attrs["resol"]),
        "scale_percentile": float(metrics.attrs["scale_percentile"]),
    }


class BrainDataModule(L.LightningDataModule):
    """Base datamodule: loads the subjects and builds whole-volume loaders.

    Subclasses decide how patients are split by implementing ``_partition_subjects``.
    ``channels`` is a list of filename tokens (each also the channel's key) or a ``{key: token}``
    mapping. Every argument is a plain config value, so subclasses can be created with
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
        channels: list[str] | dict[str, str],
        resol: float,
        drop_last: bool,
        aug_check: bool,
        aug_scale: float,
        preload: bool,
        seed: int = 0,
        scale_percentile: float = 99.5,
        crop: list[int] | None = None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.data_dir = data_dir
        self.label_dir = Path(os.path.join(self.data_dir, label_dir))
        self.image_dir = Path(os.path.join(self.data_dir, image_dir))
        self.num_workers = num_workers
        # name -> filename token; a plain list uses each token as its own name
        pairs = channels.items() if hasattr(channels, "items") else [(c, c) for c in channels]
        self.channels = {str(name): str(token) for name, token in pairs}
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
        self._restored_partition = None  # set by restore_metrics
        self._shape_printed = False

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
        """Optional ``tio.Crop`` (``crop``), ``tio.Resample`` to ``resol`` mm (after the crop), then
        channel-wise scaling by the train-set percentile (see ``compute_channel_scales``).

        Resampling to the voxel size the images already have leaves them unchanged; a larger
        ``resol`` downsamples (with anti-aliasing). The scales are fit on the original volumes: the
        crop only removes background and the resampling keeps the intensity range, so they do not
        depend on either.
        """
        steps = []
        if self.crop is not None:
            steps.append(tio.Crop(self.crop))
        steps.append(tio.Resample(self.resol, antialias=True))
        steps.append(ChannelScale(self.channel_scales))
        return tio.Compose(steps)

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

    def log_age_stats(self, mean: float | None = None, std: float | None = None) -> tuple[float, float]:
        """Record the age standardisation as ``age_mean`` / ``age_std`` (years) on ``self.metrics``.

        Values not given (``None``) are computed on the train patients (population std) and
        printed; the ``source`` attribute says which. Needs ``setup`` to have run.
        Returns ``(mean, std)``.
        """
        train_ages = self.metrics.age.values[self.metrics.split.values == "train"]
        computed = {"mean": float(np.mean(train_ages)), "std": float(np.std(train_ages))}
        if mean is None or std is None:
            print(f"age on {len(train_ages)} train patients: mean={computed['mean']:.3f}, std={computed['std']:.3f}")
        values = {
            "mean": computed["mean"] if mean is None else float(mean),
            "std": computed["std"] if std is None else float(std),
        }
        self.metrics = self.metrics.assign(
            age_mean=((), values["mean"], {"units": "years", "source": "train set" if mean is None else "config"}),
            age_std=((), values["std"], {"units": "years", "source": "train set" if std is None else "config"}),
        )
        return values["mean"], values["std"]

    def log_preprocessing(self):
        """Record what is needed to reproduce the preprocessing as attributes of ``self.metrics``."""
        attrs = {
            "seed": self.seed,
            "resol": self.resol,
            "scale_percentile": self.scale_percentile,
            "channels": json.dumps(self.channels),
        }
        if self.crop is not None:  # tio.Crop order [x_ini, x_fin, y_ini, y_fin, z_ini, z_fin]
            attrs["crop"] = list(self.crop)
        self.metrics.attrs.update(attrs)

    def save_metrics(self, path) -> Path:
        """Save ``self.metrics`` (the xarray) with ``torch.save``; see ``restore_metrics``."""
        path = Path(path)
        torch.save(self.metrics, path)
        return path

    def restore_metrics(self, metrics: "xr.Dataset | str | Path"):
        """Read everything from a metrics file (``metrics.pt`` of ``save_metrics``) instead of computing it.

        Call before ``setup``. The saved ``split`` tags give the train/val partition, the saved
        ``intensity_scale`` replaces the (slow) pass over the train volumes, and the saved
        dataset (including ``age_mean`` / ``age_std``) becomes ``self.metrics``, so the data is
        preprocessed exactly as when the file was made. The channels must match; see
        ``preprocessing_from_metrics`` for the other settings.
        """
        if not isinstance(metrics, xr.Dataset):
            metrics = torch.load(metrics, weights_only=False)  # our own file: a pickled xarray
        if set(metrics.channel.values) != set(self.channels):
            raise ValueError(f"saved channels {list(metrics.channel.values)} != configured {list(self.channels)}")
        patients = metrics.patient.values
        split = metrics.split.values
        self._restored_partition = Partition(
            train=sorted(str(p) for p in patients[split == "train"]),
            val=sorted(str(p) for p in patients[split == "val"]),
            fold=metrics.attrs.get("fold"),
        )
        self.channel_scales = {name: float(metrics.intensity_scale.sel(channel=name)) for name in self.channels}
        self._scales_train = list(self._restored_partition.train)
        self.metrics = metrics.copy()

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
        partition = self._restored_partition or self._partition_subjects(sorted(self.patients))
        missing = sorted(set(partition.train + partition.val) - set(self.patients))
        if missing:
            raise ValueError(f"patients of the split are not in the dataset: {missing[:5]}")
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
        if self._restored_partition is None:  # a restored file keeps the attributes it was made with
            self.log_preprocessing()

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
        self.print_input_shape()

    def print_input_shape(self) -> tuple[int, ...]:
        """Print (once) the shape and voxel size of a volume after crop -> resample -> scale.

        Loads and preprocesses the first train subject (the dataset returns a copy, so nothing stays
        in memory); every channel has this shape. Returns the spatial shape ``(X, Y, Z)``.
        """
        image = self.train_set[0][next(iter(self.channels))]  # indexing applies the transform
        shape = tuple(int(n) for n in image.spatial_shape)
        if not self._shape_printed:
            spacing = tuple(round(float(v), 3) for v in image.spacing)
            print(
                f"input after crop {self.crop} -> resample to {self.resol} mm: shape {shape} "
                f"(x {len(self.channels)} channels), voxel size {spacing} mm"
            )
            self._shape_printed = True
        return shape

    def train_dataloader(self):
        """Training loader: whole volumes, shuffled. Needs all volumes to share one shape."""
        return SubjectsLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=self.drop_last,
        )

    def eval_dataloader(self, split: str):
        """Loader over the ``"train"`` or ``"val"`` subjects: whole volumes, fixed order."""
        dataset = {"train": self.train_set, "val": self.val_set}[split]
        return SubjectsLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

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
