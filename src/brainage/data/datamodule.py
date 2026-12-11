"""LightningDataModules for the MPM brain-age dataset: whole volumes, seeded patient splits."""

import json
from dataclasses import dataclass
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
import torchio as tio
import xarray as xr
from torchio.data import SubjectsLoader
from tqdm import tqdm

from brainage.data.stats import foreground_percentiles
from brainage.data.transforms import ChannelScale, ClipMin, RoundedResample


def load_patients(label_path) -> xr.Dataset:
    """One entry per patient (mean age) from a CSV whose first two columns are patient id and age."""
    df = pd.read_csv(label_path)
    id_col, age_col = df.columns[:2]
    ages = df.groupby(id_col, sort=True)[age_col].mean().rename("age").rename_axis("patient")
    return xr.Dataset.from_dataframe(ages.to_frame()).set_coords("age")


def find_image(image_root: Path, patient: str, token: str) -> Path | None:
    """The ``<image_root>/<modality>/images/<patient>/<scan>/*_<token>.nii[.gz]`` file of a patient, if any.

    ``<modality>`` is MPM (R1, MT, R2s) or MPRAGE (the structural scan): the token alone picks the file.
    A ``.nii.gz`` is preferred over a plain ``.nii`` and the lowest scan number over the others.
    """
    files = sorted(image_root.glob(f"*/images/{patient}/*/*_{token}.nii*"), key=lambda f: (f.suffix != ".gz", str(f)))
    return files[0] if files else None


def preprocessing_from_metrics(metrics: xr.Dataset) -> dict:
    """The ``channels`` / ``crop`` / ``resol`` / ``scale_percentile`` / ``clip_min`` a metrics file was made with."""
    channels = json.loads(metrics.attrs["channels"])
    return {
        "channels": list(channels) if all(k == v for k, v in channels.items()) else channels,
        "crop": [int(c) for c in metrics.attrs["crop"]] if "crop" in metrics.attrs else None,
        "resol": float(metrics.attrs["resol"]),
        "scale_percentile": float(metrics.attrs["scale_percentile"]),
        "clip_min": json.loads(metrics.attrs["clip_min"]) if "clip_min" in metrics.attrs else None,
    }


@dataclass
class Partition:
    """Patient names of the train and validation sets (``fold`` for k-fold only)."""

    train: list[str]
    val: list[str]
    fold: int | None = None


class BrainDataModule(L.LightningDataModule):
    """Base datamodule; subclasses implement ``_partition_subjects``.

    ``channels`` is a list of filename tokens (``<image_dir>/*/images/<patient>/*/*_<token>.nii.gz``, e.g. R1, MT,
    R2s from MPM and MPRAGE for the structural scan; each also the batch key) or a ``{key: token}`` mapping.
    ``clip_min`` maps a channel key to a value its intensities are clipped up to (e.g. MT / R2s to 0).
    Patients with a missing channel file, and those in ``exclude`` / ``exclude_file``, are dropped. ``__init__`` only stores config values; ``setup`` does the work and
    leaves ``self.metrics``, an xarray with the split, channel scales and preprocessing attributes.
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
        preload: bool,
        seed: int = 0,
        scale_percentile: float = 99.5,
        crop: list[int] | None = None,
        flip_prob: float = 0.0,
        flip_axes: list[int] | int = 0,
        clip_min: dict[str, float] | None = None,
        exclude: list[str] | None = None,
        exclude_file: str | None = None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.data_dir = data_dir
        self.label_dir = Path(data_dir) / label_dir
        self.image_dir = Path(data_dir) / image_dir
        self.num_workers = num_workers
        pairs = channels.items() if hasattr(channels, "items") else [(c, c) for c in channels]
        self.channels = {str(name): str(token) for name, token in pairs}
        self.resol = resol
        self.drop_last = drop_last
        self.flip_prob = flip_prob
        self.flip_axes = flip_axes if isinstance(flip_axes, int) else tuple(flip_axes)
        self.preload = preload
        self.seed = seed
        self.scale_percentile = scale_percentile
        self.crop = None if crop is None else tuple(int(c) for c in crop)
        # only the channels in use, so one config serves any subset of channels
        self.clip_min = {str(k): float(v) for k, v in (clip_min or {}).items() if str(k) in self.channels}
        self.exclude = set(exclude or [])
        if exclude_file is not None:  # CSV from scripts/check_data.py: a ``patient`` column
            self.exclude |= set(pd.read_csv(exclude_file)["patient"])
        self.patients_ds = None
        self.patients = None
        self.subjects = None
        self.metrics = None
        self.channel_scales = None
        self._scales_train = None  # train patients the cached channel_scales were fit on
        self._restored_partition = None
        self._shape_printed = False

    def prepare_dataset(self):
        """Read the labels and build one ``tio.Subject`` per patient (loaded now only if ``preload``)."""
        patients_ds = load_patients(self.label_dir)
        keep, files = [], {}
        for patient in patients_ds.patient.values.tolist():
            if patient in self.exclude:
                continue
            found = {name: find_image(self.image_dir, patient, token) for name, token in self.channels.items()}
            if any(f is None for f in found.values()):
                print(f"dropping {patient}: no file for {[n for n, f in found.items() if f is None]}")
                continue
            keep.append(patient)
            files[patient] = found
        if len(keep) < patients_ds.sizes["patient"]:
            print(f"{len(keep)} / {patients_ds.sizes['patient']} patients kept")
        self.patients_ds = patients_ds.sel(patient=keep)
        self.patients = keep
        self.subjects = []
        for patient, age in zip(self.patients, self.patients_ds.age.values):
            images = {name: tio.ScalarImage(path) for name, path in files[patient].items()}
            self.subjects.append(tio.Subject(**images, name=patient, age=age))
        if self.preload:
            for subject in tqdm(self.subjects):
                subject.load()

    def compute_channel_scales(self, subjects: list[tio.Subject]) -> dict[str, float]:
        """``scale_percentile`` of each channel's foreground (non-zero, i.e. skull-stripped brain) voxels."""
        return foreground_percentiles(
            subjects, list(self.channels), self.scale_percentile, unload=not self.preload, clip_min=self.clip_min
        )

    def get_preprocessing_transform(self) -> tio.Compose:
        """Optional crop, resample to ``resol`` mm, clip to ``clip_min``, divide by the channel scales."""
        steps = [] if self.crop is None else [tio.Crop(self.crop)]
        steps += [RoundedResample(self.resol, antialias=True)]
        if self.clip_min:  # after the resampling, whose interpolation can bring back small negative values
            steps += [ClipMin(self.clip_min)]
        steps += [ChannelScale(self.channel_scales)]
        return tio.Compose(steps)

    def get_augmentation_transform(self) -> tio.Compose:
        """Random flip of ``flip_axes`` with probability ``flip_prob``, shared by all channels."""
        if self.flip_prob <= 0:
            return tio.Compose([])
        return tio.Compose([tio.RandomFlip(axes=self.flip_axes, flip_probability=self.flip_prob)])

    def _partition_subjects(self, patients: list[str]) -> Partition:
        """Split the sorted patient names into train and validation sets."""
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

    def log_age_target(
        self, target: str = "scale", scale: float | None = None, shift: float | None = None
    ) -> tuple[float, float]:
        """Record the age target ``(age - age_shift) / age_scale`` on ``self.metrics``; returns ``(scale, shift)``.

        ``target="scale"``: shift 0, scale the ``scale_percentile`` of the train ages (like the images);
        ``target="zscore"``: shift the mean and scale the std of the train ages. ``scale`` / ``shift`` given: used as is.
        """
        if target not in ("scale", "zscore"):
            raise ValueError(f"age_target must be 'scale' or 'zscore', not {target!r}")
        train_ages = self.metrics.age.values[self.metrics.split.values == "train"]  # train only: no val leakage
        scale_source = "config" if scale is not None else "train set"
        shift_source = "config" if shift is not None else ("fixed" if target == "scale" else "train set")
        if scale is None:
            if target == "scale":
                scale = np.percentile(train_ages, self.scale_percentile)
            else:
                scale = np.std(train_ages)
        if shift is None:
            shift = 0.0 if target == "scale" else np.mean(train_ages)
        scale, shift = float(scale), float(shift)
        print(f"age target ({target}) on {len(train_ages)} train patients: (age - {shift:.3f}) / {scale:.3f}")
        scale_attrs = {"units": "years", "source": scale_source, "target": target, "percentile": self.scale_percentile}
        shift_attrs = {"units": "years", "source": shift_source}
        self.metrics = self.metrics.drop_vars(["age_mean", "age_std"], errors="ignore")  # old metrics files
        self.metrics = self.metrics.assign(age_scale=((), scale, scale_attrs), age_shift=((), shift, shift_attrs))
        return scale, shift

    def log_preprocessing(self):
        """Record the settings needed to reproduce the preprocessing as attributes of ``self.metrics``."""
        attrs = {
            "seed": self.seed,
            "resol": self.resol,
            "scale_percentile": self.scale_percentile,
            "channels": json.dumps(self.channels),
            "clip_min": json.dumps(self.clip_min),
        }
        if self.crop is not None:
            attrs["crop"] = list(self.crop)
        self.metrics.attrs.update(attrs)

    def save_metrics(self, path) -> Path:
        """Save ``self.metrics`` with ``torch.save``."""
        path = Path(path)
        torch.save(self.metrics, path)
        return path

    def restore_metrics(self, metrics: "xr.Dataset | str | Path"):
        """Take the split, channel scales and age scale from a saved metrics file instead of computing them (call before ``setup``)."""
        if not isinstance(metrics, xr.Dataset):
            metrics = torch.load(metrics, weights_only=False)
        if set(metrics.channel.values) != set(self.channels):
            raise ValueError(f"saved channels {list(metrics.channel.values)} != configured {list(self.channels)}")
        patients, split = metrics.patient.values, metrics.split.values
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
        """Split the patients, fit the channel scales on the train set and build the datasets (idempotent)."""
        if self.subjects is None:
            self.prepare_dataset()
        partition = self._restored_partition or self._partition_subjects(sorted(self.patients))
        missing = sorted(set(partition.train + partition.val) - set(self.patients))
        if missing:
            raise ValueError(f"patients of the split are not in the dataset: {missing[:5]}")
        self.tag_patients(partition)
        by_name = {subject.name: subject for subject in self.subjects}
        train_subjects = [by_name[p] for p in partition.train]
        val_subjects = [by_name[p] for p in partition.val]

        # train subjects only (no leakage); refit only when the partition changes, e.g. another k-fold fold
        if self.channel_scales is None or self._scales_train != partition.train:
            self.channel_scales = self.compute_channel_scales(train_subjects)
            self._scales_train = list(partition.train)
        self.log_channel_scales()
        if self._restored_partition is None:
            self.log_preprocessing()

        self.preprocess = self.get_preprocessing_transform()
        self.augment = self.get_augmentation_transform()
        self.train_set = tio.SubjectsDataset(train_subjects, transform=tio.Compose([self.preprocess, self.augment]))
        self.val_set = tio.SubjectsDataset(val_subjects, transform=self.preprocess)
        self.print_input_shape()

    def print_input_shape(self) -> tuple[int, ...]:
        """Print (once) and return the spatial shape of a preprocessed volume."""
        image = self.train_set[0][next(iter(self.channels))]
        shape = tuple(int(n) for n in image.spatial_shape)
        if not self._shape_printed:
            spacing = tuple(round(float(v), 3) for v in image.spacing)
            print(
                f"input after crop {self.crop} -> resample to {self.resol} mm: shape {shape} "
                f"(x {len(self.channels)} channels), voxel size {spacing} mm"
            )
            self._shape_printed = True
        return shape

    def _loader(self, dataset: tio.SubjectsDataset, shuffle: bool = False, drop_last: bool = False) -> SubjectsLoader:
        return SubjectsLoader(
            dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers, drop_last=drop_last
        )

    def train_dataloader(self):
        return self._loader(self.train_set, shuffle=True, drop_last=self.drop_last)

    def val_dataloader(self):
        return self._loader(self.val_set)

    def eval_dataloader(self, split: str):
        """Unshuffled loader over the ``"train"`` or ``"val"`` subjects."""
        return self._loader({"train": self.train_set, "val": self.val_set}[split])


class RandomBrainDataModule(BrainDataModule):
    """Seeded random split: ``1 - train_val_ratio`` of the patients are validation."""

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
    """Seeded k-fold split: fold ``fold`` of ``n_splits`` is validation (fold sizes differ by at most one)."""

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
