"""Tests for the brain-age datamodules, on small synthetic NIfTI volumes."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torchio as tio
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from brainage import CONFIG_DIR
from brainage.data.datamodule import BrainDataModule, KFoldBrainDataModule, RandomBrainDataModule
from brainage.data.transforms import ChannelScale, RoundedResample
from conftest import CHANNELS, N_PATIENTS, SHAPE, SUFFIX


def kwargs(data_dir: Path, **extra) -> dict:
    return dict(
        batch_size=3,
        data_dir=str(data_dir),
        label_dir="labels.csv",
        image_dir="images",
        num_workers=0,
        channels=SUFFIX,
        resol=1.0,
        drop_last=False,
        preload=False,
    ) | extra


def random_dm(data_dir, **extra) -> RandomBrainDataModule:
    return RandomBrainDataModule(train_val_ratio=0.8, **kwargs(data_dir, **extra))


def kfold_dm(data_dir, fold=0, n_splits=5, **extra) -> KFoldBrainDataModule:
    return KFoldBrainDataModule(n_splits=n_splits, fold=fold, **kwargs(data_dir, **extra))


def test_init_does_no_work(data_dir):
    dm = random_dm(data_dir)
    assert dm.subjects is None and dm.metrics is None


@pytest.mark.parametrize("make", [random_dm, kfold_dm])
def test_batches_are_whole_volumes(data_dir, make):
    dm = make(data_dir)
    dm.setup("fit")
    for loader in (dm.train_dataloader(), dm.val_dataloader()):
        batch = next(iter(loader))
        for ch in CHANNELS:
            assert batch[ch]["data"].shape[1:] == (1, *SHAPE)  # the full image, not a patch
        assert batch["age"].shape[0] == batch["r1"]["data"].shape[0]


@pytest.mark.parametrize("make", [random_dm, kfold_dm])
def test_every_subject_seen_exactly_once_per_epoch(data_dir, make):
    dm = make(data_dir)
    dm.setup("fit")
    for loader, expected in ((dm.train_dataloader(), dm.train_set), (dm.val_dataloader(), dm.val_set)):
        seen = [n for batch in loader for n in batch["name"]]
        assert sorted(seen) == sorted(s.name for s in expected.dry_iter())


def test_no_patch_sampling_left(data_dir):
    dm = random_dm(data_dir)
    dm.setup("fit")
    assert not hasattr(dm, "patches_train_set") and not hasattr(dm, "sampler")


def _pooled_foreground(subjects, ch):
    return np.concatenate([s[ch].data[s[ch].data != 0].numpy() for s in subjects])


def test_channel_scale_is_train_percentile_of_foreground(data_dir):
    dm = random_dm(data_dir, scale_percentile=99.5)
    dm.setup("fit")
    train = [s for s in _load_all(dm) if s.name in set(dm.metrics["patient"].values[dm.metrics.split == "train"])]
    assert len(train) == len(dm.train_set)
    for ch in CHANNELS:
        expected = np.percentile(_pooled_foreground(train, ch), 99.5)
        assert dm.channel_scales[ch] == pytest.approx(expected, rel=1e-5)


def test_channel_scales_are_fit_on_train_subjects_only(data_dir, monkeypatch):
    dm = random_dm(data_dir)
    seen = []
    original = dm.compute_channel_scales
    monkeypatch.setattr(
        dm, "compute_channel_scales", lambda subjects: seen.append([s.name for s in subjects]) or original(subjects)
    )
    dm.setup("fit")
    train = list(dm.metrics["patient"].values[dm.metrics.split == "train"])
    assert seen == [train] and len(train) < N_PATIENTS


def test_channel_scales_follow_the_kfold_fold(data_dir):
    dm = kfold_dm(data_dir, fold=0, n_splits=5)
    dm.setup("fit")
    first = dict(dm.channel_scales)
    dm.fold = 1
    dm.setup("fit")
    train = [s for s in _load_all(dm) if s.name in set(dm.metrics["patient"].values[dm.metrics.split == "train"])]
    assert dm.metrics.attrs["fold"] == 1 and dm.channel_scales != first
    for ch in CHANNELS:
        expected = np.percentile(_pooled_foreground(train, ch), 99.5)
        assert dm.channel_scales[ch] == pytest.approx(expected, rel=1e-5)
        assert dm.metrics.intensity_scale.sel(channel=ch).item() == pytest.approx(expected, rel=1e-5)


def test_preprocessing_divides_each_channel_by_its_scale(data_dir):
    dm = random_dm(data_dir)
    dm.setup("fit")
    raw = _load_all(dm)[0]
    scaled = dm.get_preprocessing_transform()(raw)
    for ch in CHANNELS:
        torch.testing.assert_close(scaled[ch].data, raw[ch].data / dm.channel_scales[ch])
    # near 1 at the top of the range, so channels with very different units are comparable
    assert all(0.5 < scaled[ch].data.max() < 1.5 for ch in CHANNELS)


def test_metrics_hold_scales_and_split(data_dir):
    dm = kfold_dm(data_dir, fold=1, n_splits=5)
    dm.setup("fit")
    m = dm.metrics
    assert list(m.intensity_scale.channel.values) == list(CHANNELS)
    assert m.intensity_scale.attrs["percentile"] == 99.5
    for i, ch in enumerate(CHANNELS):
        assert m.intensity_scale.values[i] == pytest.approx(dm.channel_scales[ch])
    assert set(m.split.values) == {"train", "val"}
    assert m.attrs["fold"] == 1
    assert (m.split == "val").sum() == N_PATIENTS // 5


def test_setup_twice_is_idempotent(data_dir):
    dm = random_dm(data_dir)
    dm.setup("fit")
    scales, subjects = dict(dm.channel_scales), dm.subjects
    dm.setup("validate")
    assert dm.channel_scales == scales and dm.subjects is subjects


def test_random_partition(data_dir):
    dm = random_dm(data_dir, seed=3)
    names = [f"SUBJ_{i:02d}" for i in range(N_PATIENTS)]
    p = dm._partition_subjects(names)
    assert len(p.val) == 2 and sorted(p.train + p.val) == names
    assert p == random_dm(data_dir, seed=3)._partition_subjects(names)  # reproducible
    assert p != random_dm(data_dir, seed=4)._partition_subjects(names)


def test_kfold_partitions_validate_each_patient_once(data_dir):
    names = [f"SUBJ_{i:02d}" for i in range(N_PATIENTS)]
    parts = [kfold_dm(data_dir, fold=f, n_splits=3)._partition_subjects(names) for f in range(3)]
    assert sorted(sum((p.val for p in parts), [])) == names
    assert all(set(p.train).isdisjoint(p.val) and len(p.train) + len(p.val) == N_PATIENTS for p in parts)
    assert sorted(len(p.val) for p in parts) == [3, 3, 4]


def test_split_settings_come_from_train_yaml(data_dir):
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        cfg = compose("train", overrides=["seed=7", "train_val_ratio=0.5", "channels=[R1,MT]"])
    dm = instantiate(cfg.data)
    assert (dm.seed, dm.train_val_ratio, list(dm.channels)) == (7, 0.5, ["R1", "MT"])
    assert list(cfg.model.channels) == list(cfg.model.embedder.channels) == ["R1", "MT"]


def test_kfold_rejects_bad_fold(data_dir):
    with pytest.raises(ValueError):
        kfold_dm(data_dir, fold=5, n_splits=5)


def test_base_class_requires_a_partition(data_dir):
    dm = BrainDataModule(**kwargs(data_dir))
    with pytest.raises(NotImplementedError):
        dm.setup("fit")


@pytest.mark.parametrize("name, cls", [("random", RandomBrainDataModule), ("kfold", KFoldBrainDataModule)])
def test_hydra_configs_instantiate_and_load(data_dir, name, cls):
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        cfg = compose(
            "train",
            overrides=[
                f"data={name}",
                f"data.data_dir={data_dir}",
                "data.label_dir=labels.csv",
                "data.image_dir=images",
                "data.batch_size=2",
                "data.crop=null",  # the real crop does not fit the tiny synthetic volumes
                "data.resol=1.0",
            ],
        )
    dm = instantiate(cfg.data)
    assert type(dm) is cls
    dm.setup("fit")
    assert next(iter(dm.train_dataloader()))["R1"]["data"].shape == (2, 1, *SHAPE)


def _load_all(dm) -> list[tio.Subject]:
    for s in dm.subjects:
        s.load()
    return dm.subjects


def test_only_configured_channels_are_loaded(data_dir):
    dm = random_dm(data_dir, channels={"r1": "R1", "r2s": "R2S"})
    dm.setup("fit")
    for subject in dm.subjects:
        assert {k for k, v in subject.items() if isinstance(v, tio.Image)} == {"r1", "r2s"}
    assert set(dm.channel_scales) == {"r1", "r2s"}
    assert list(dm.metrics.intensity_scale.channel.values) == ["r1", "r2s"]
    batch = next(iter(dm.train_dataloader()))
    assert "mt" not in batch and batch["r1"]["data"].shape[1] == 1


def test_crop_from_config_removes_only_background(data_dir):
    # the synthetic brain fills [2:-2] on every axis, so 2 voxels per side is all background
    plain, cropped = random_dm(data_dir), random_dm(data_dir, crop=[2, 2, 2, 2, 2, 2])
    plain.setup("fit")
    cropped.setup("fit")
    assert cropped.channel_scales == plain.channel_scales  # background is excluded from the scales
    raw = _load_all(plain)[0]
    out = cropped.get_preprocessing_transform()(raw)
    expected = raw["r1"].data[:, 2:-2, 2:-2, 2:-2] / plain.channel_scales["r1"]
    torch.testing.assert_close(out["r1"].data, expected)
    batch = next(iter(cropped.train_dataloader()))
    assert batch["mt"]["data"].shape[1:] == (1, 8, 10, 6)


def test_no_crop_by_default(data_dir):
    dm = random_dm(data_dir)
    dm.setup("fit")
    assert dm.crop is None
    assert [type(t) for t in dm.preprocess.transforms] == [RoundedResample, ChannelScale]  # no Crop


def test_unknown_config_keys_are_rejected(data_dir):
    with pytest.raises(TypeError):
        random_dm(data_dir, scale_percentil=99.0)  # typo must not be silently ignored


def test_channels_can_be_a_list_of_tokens_or_a_key_to_token_mapping(data_dir):
    as_list = random_dm(data_dir, channels=["R1", "MT"])
    assert as_list.channels == {"R1": "R1", "MT": "MT"}  # the token is also the key
    as_list.setup("fit")
    batch = next(iter(as_list.train_dataloader()))
    assert "R1" in batch and "MT" in batch and "r1" not in batch

    as_map = random_dm(data_dir, channels={"t1_like": "R1", "mt": "MT"})  # key differs from the token
    as_map.setup("fit")
    batch = next(iter(as_map.train_dataloader()))
    assert batch["t1_like"]["data"].shape[1:] == (1, *SHAPE)
    assert as_map.channel_scales["t1_like"] == pytest.approx(as_list.channel_scales["R1"], rel=1e-6)


def test_resample_comes_after_the_crop_and_does_not_change_the_scales(data_dir):
    crop = [1, 1, 2, 0, 0, 2]  # (12, 14, 10) -> (10, 12, 8)
    plain, small = random_dm(data_dir, crop=crop, resol=1.0), random_dm(data_dir, crop=crop, resol=2.0)
    plain.setup("fit")
    small.setup("fit")
    assert [type(t) for t in small.preprocess.transforms] == [tio.Crop, RoundedResample, ChannelScale]
    full = next(iter(plain.train_dataloader()))["r1"]["data"]
    half = next(iter(small.train_dataloader()))["r1"]["data"]
    assert full.shape[2:] == (10, 12, 8) and half.shape[2:] == (5, 6, 4)  # crop, then 2 mm voxels
    assert small.channel_scales == plain.channel_scales  # fit on the original volumes
    assert small.train_set[0]["r1"].spacing == pytest.approx((2.0, 2.0, 2.0))


def test_resol_equal_to_the_voxel_size_leaves_the_volume_unchanged(data_dir):
    dm = random_dm(data_dir, crop=[2, 2, 2, 2, 2, 2], resol=1.0)
    dm.setup("fit")
    raw = _load_all(dm)[0]
    out = dm.get_preprocessing_transform()(raw)
    torch.testing.assert_close(out["r1"].data, raw["r1"].data[:, 2:-2, 2:-2, 2:-2] / dm.channel_scales["r1"])


def test_resampling_keeps_the_intensity_range(data_dir):
    dm = random_dm(data_dir, resol=2.0)
    dm.setup("fit")
    raw = _load_all(dm)[0]
    out = dm.get_preprocessing_transform()(raw)["r1"].data * dm.channel_scales["r1"]
    assert out.max() <= raw["r1"].data.max() * 1.0001 and out.max() > 0.5 * raw["r1"].data.max()


def test_shape_after_resampling_is_printed_once(data_dir, capsys):
    dm = random_dm(data_dir, crop=[1, 1, 2, 0, 0, 2], resol=2.0)
    dm.setup("fit")
    dm.setup("fit")  # the Trainer calls setup again
    out = capsys.readouterr().out
    assert out.count("input after crop") == 1
    assert "resample to 2.0 mm" in out and "shape (5, 6, 4)" in out and "x 3 channels" in out
    assert dm.print_input_shape() == (5, 6, 4)  # also returned, without printing again
    assert capsys.readouterr().out == ""


def test_flip_is_off_by_default(data_dir):
    dm = random_dm(data_dir)
    dm.setup("fit")
    assert len(dm.augment.transforms) == 0
    a, b = dm.train_set[0]["r1"].data, dm.train_set[0]["r1"].data
    torch.testing.assert_close(a, b)


def test_flip_changes_training_volumes_only(data_dir):
    plain = random_dm(data_dir)
    flipped = random_dm(data_dir, flip_prob=1.0, flip_axes=[2])
    for dm in (plain, flipped):
        dm.setup("fit")
    assert [type(t) for t in flipped.augment.transforms] == [tio.RandomFlip]
    for ch in CHANNELS:  # every channel is flipped along axis 2 (probability 1)
        torch.testing.assert_close(
            flipped.train_set[0][ch].data, plain.train_set[0][ch].data.flip(3)  # dim 3 = spatial axis 2
        )
        torch.testing.assert_close(flipped.val_set[0][ch].data, plain.val_set[0][ch].data)  # val untouched


def test_flip_is_random_and_shared_by_the_channels(data_dir):
    dm, base = random_dm(data_dir, flip_prob=0.5, flip_axes=[0, 1, 2]), random_dm(data_dir)
    dm.setup("fit")
    base.setup("fit")
    ref = base.train_set[0]
    patterns = set()
    for _ in range(40):
        item = dm.train_set[0]
        per_channel = {
            tuple(torch.equal(item[ch].data, ref[ch].data.flip(d)) for d in (1, 2, 3)) for ch in CHANNELS
        }
        assert len(per_channel) == 1  # one decision for all channels
        patterns |= per_channel
    assert len(patterns) > 1  # different flips occur


def test_resampling_gives_subjects_with_float_noise_in_the_voxel_size_the_same_shape():
    """A header voxel size of 0.9999999999999999 must not cost a voxel (tio.Resample floors)."""

    def image(spacing):
        affine = np.diag([*spacing, 1.0])
        return tio.Subject(r1=tio.ScalarImage(tensor=torch.rand(1, 20, 16, 12), affine=affine))

    shapes = set()
    for spacing in [(1.0, 1.0, 1.0), (1.0, 0.9999999999999999, 0.9999999999999999), (1.0, 1.0000000000000002, 1.0)]:
        out = tio.Compose([RoundedResample(2.0, antialias=True)])(image(spacing))
        shapes.add(tuple(out["r1"].shape))
        assert out["r1"].spacing == pytest.approx((2.0, 2.0, 2.0))
    assert shapes == {(1, 10, 8, 6)}
    assert tuple(tio.Resample(2.0)(image((1.0, 0.9999999999999999, 1.0)))["r1"].shape) != (1, 10, 8, 6)  # the problem
