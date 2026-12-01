"""Tests for the embedders, the model and the LightningModule (tiny random volumes)."""

import lightning as L
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Dataset

from brainage import CONFIG_DIR
from brainage.modules.blocks import GlobalPool3d, ResBlock
from brainage.modules.embedder import (
    ConvEncoder, MultiChannelEmbedder, ResEncoder, ResNetEncoder, SpatialFusionEmbedder,
)
from brainage.utils.callbacks import EmptyCache
CHANNELS = ["R1", "MT", "R2S"]  # channels of the default config
SPATIAL = (16, 16, 16)
TINY = ["model.age_scale=80.0", "model.embedder.encoder.widths=[8,16]", "model.embedder.encoder.embed_dim=12"]


def cfg_for(*overrides):
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        return compose("train", overrides=list(overrides))


class FakeBatches(Dataset):
    """Items shaped like the ``tio.SubjectsLoader`` batches: ``{name: {"data": ...}, "age": ...}``."""

    def __len__(self):
        return 6

    def __getitem__(self, i):
        item = {m: {"data": torch.randn(1, *SPATIAL)} for m in CHANNELS}
        item["age"] = torch.tensor(50.0 + i)
        item["name"] = f"SUBJ_{i}"
        return item


def test_resblock_changes_channels_and_keeps_shape():
    block = ResBlock(in_channels=8, out_channels=16, norm_num_groups=4)
    assert block(torch.randn(2, 8, 6, 6, 6)).shape == (2, 16, 6, 6, 6)
    assert isinstance(ResBlock(8, norm_num_groups=4).shortcut, torch.nn.Identity)  # out_channels=None


def test_resblock_rejects_indivisible_groups():
    with pytest.raises(ValueError, match="divisible"):
        ResBlock(in_channels=6, norm_num_groups=4)


def test_resblock_stride_two_halves_the_size_with_a_conv_shortcut():
    block = ResBlock(8, 16, norm_num_groups=4, stride=2)
    assert block(torch.randn(2, 8, 21, 14, 18)).shape == (2, 16, 11, 7, 9)  # ceil(n / 2) for odd sizes
    assert isinstance(block.shortcut, torch.nn.Conv3d) and block.shortcut.stride == (2, 2, 2)
    same = ResBlock(8, norm_num_groups=4, stride=2)  # same channels, but the skip must downsample too
    assert same(torch.randn(1, 8, *SPATIAL)).shape == (1, 8, 8, 8, 8)
    assert isinstance(same.shortcut, torch.nn.Conv3d)
    assert isinstance(ResBlock(8, 8, norm_num_groups=4, stride=1).shortcut, torch.nn.Identity)


@pytest.mark.parametrize("encoder", [ConvEncoder, ResEncoder])
def test_encoder_output_is_a_vector_for_any_size(encoder):
    enc = encoder(widths=[8, 16], embed_dim=10, norm_num_groups=4)
    for shape in ((16, 16, 16), (21, 14, 18)):  # global pooling: not tied to the volume size
        assert enc(torch.randn(2, 1, *shape)).shape == (2, 10)


@pytest.mark.parametrize("shared", [False, True])
def test_multichannel_embedder_concatenates(shared):
    emb = MultiChannelEmbedder(
        CHANNELS,
        lambda: ResEncoder(widths=[8, 16], embed_dim=10, norm_num_groups=4),
        shared=shared,
    )
    out = emb({m: torch.randn(2, 1, *SPATIAL) for m in CHANNELS})
    assert out.shape == (2, 30) == (2, emb.out_features)
    assert len(emb.encoders) == (1 if shared else 3)


@pytest.mark.parametrize("embedder", ["res", "conv"])
def test_config_builds_the_module_for_each_embedder(embedder):
    module = instantiate(cfg_for(f"model/embedder={embedder}", *TINY).model)
    assert module.channels == CHANNELS
    assert module.embedder.out_features == 3 * 12
    assert module.head.layers[0].in_features == 3 * 12
    type_name = {"res": "ResEncoder", "conv": "ConvEncoder"}[embedder]
    assert type(module.embedder.encoders["R1"]).__name__ == type_name
    batch = next(iter(DataLoader(FakeBatches(), batch_size=2)))
    assert module(module._unpack(batch)[0]).shape == (2,)


def test_config_overrides_reach_the_components():
    cfg = cfg_for(
        *TINY, "model.optimizer.lr=0.5", "model.head.hidden_dims=[7]", "model.embedder.shared=true"
    )
    module = instantiate(cfg.model)
    opt = module.configure_optimizers()["optimizer"]
    assert opt.param_groups[0]["initial_lr"] == 0.5  # base lr (the warmup starts below it)
    assert [l.out_features for l in module.head.layers if isinstance(l, torch.nn.Linear)] == [7, 1]
    assert len(module.embedder.encoders) == 1


def test_scheduler_can_be_disabled():
    module = instantiate(cfg_for(*TINY, "model.scheduler=null").model)
    assert isinstance(module.configure_optimizers(), torch.optim.Optimizer)


def test_fit_runs_and_logs_years(tmp_path):
    module = instantiate(cfg_for(*TINY, "model.scheduler.T_max=2", "model.embedder.channel_dropout=0.5").model)
    loader = DataLoader(FakeBatches(), batch_size=3)
    trainer = L.Trainer(
        max_epochs=2, accelerator="cpu", logger=False, enable_checkpointing=False,
        enable_progress_bar=False, default_root_dir=tmp_path,
    )
    trainer.fit(module, loader, loader)
    assert {"train/loss", "train/mae", "val/loss", "val/mae", "val/rmse"} <= set(trainer.callback_metrics)
    assert trainer.callback_metrics["val/mae"] > 0
    batches = trainer.predict(module, loader)
    assert torch.cat([b["pred"] for b in batches]).shape == (6,)
    assert [n for b in batches for n in b["name"]] == [f"SUBJ_{i}" for i in range(6)]
    assert torch.cat([b["age"] for b in batches]).tolist() == [50.0 + i for i in range(6)]


@pytest.mark.parametrize(
    "group, cls",
    [
        ("loss=mse", torch.nn.MSELoss),
        ("loss=huber", torch.nn.HuberLoss),
        ("optimizer=sgd", torch.optim.SGD),
        ("optimizer=adam", torch.optim.Adam),
        ("optimizer=adamw", torch.optim.AdamW),
    ],
)
def test_loss_and_optimizer_groups_swap(group, cls):
    module = instantiate(cfg_for(*TINY, f"model/{group}").model)
    name = group.split("=")[0]
    obj = module.loss_fn if name == "loss" else module.configure_optimizers()["optimizer"]
    assert type(obj) is cls


def test_scheduler_group_none_gives_constant_lr():
    cfg = cfg_for(*TINY, "model/scheduler=none")
    assert cfg.model.scheduler is None
    assert isinstance(instantiate(cfg.model).configure_optimizers(), torch.optim.Optimizer)


def test_channels_come_from_one_place():
    cfg = cfg_for(*TINY, "channels=[T1,T2]")
    assert list(cfg.channels) == list(cfg.data.channels) == list(cfg.model.channels) == list(cfg.model.embedder.channels) == ["T1", "T2"]
    assert instantiate(cfg.model).embedder.out_features == 2 * 12


def _embedder(channel_dropout, shared=False):
    return MultiChannelEmbedder(
        CHANNELS,
        lambda: ResEncoder(widths=[8, 16], embed_dim=10, norm_num_groups=4),
        shared=shared,
        channel_dropout=channel_dropout,
    )


def test_channel_dropout_mask_never_drops_every_channel():
    emb = _embedder(0.99)
    drop = emb.dropped_channels(2000)
    assert drop.shape == (2000, 3) and not drop.all(dim=1).any()
    assert drop.any(dim=1).float().mean() > 0.9  # and it does drop most of the time
    assert _embedder(0.0).dropped_channels(50).sum() == 0
    assert abs(_embedder(0.3).dropped_channels(20000).float().mean() - 0.3) < 0.03


def test_channel_dropout_zeroes_whole_volumes_in_training_only():
    emb = _embedder(0.5)
    mask = torch.tensor([[True, False, False], [True, True, False], [False, False, False], [False, True, True]])
    emb.dropped_channels = lambda n, device=None: mask
    x = {c: torch.randn(4, 1, *SPATIAL) for c in CHANNELS}

    # same weights, no dropout, fed the inputs with the masked volumes zeroed by hand
    reference = _embedder(0.0)
    reference.load_state_dict(emb.state_dict())
    masked = {c: x[c] * (~mask[:, i]).float().view(-1, 1, 1, 1, 1) for i, c in enumerate(CHANNELS)}

    emb.train()
    assert torch.allclose(emb(x), reference.eval()(masked), atol=1e-5)
    emb.eval()  # dropout is off in eval mode
    assert torch.allclose(emb(x), reference(x), atol=1e-5)


def test_channel_dropout_is_configurable_and_validated():
    module = instantiate(cfg_for(*TINY, "model.embedder.channel_dropout=0.4").model)
    assert module.embedder.channel_dropout == 0.4
    with pytest.raises(ValueError):
        _embedder(1.0)


@pytest.mark.parametrize("every, expected_train", [(0, 0), (1, 2), (2, 1)])
def test_empty_cache_callback_cadence(monkeypatch, tmp_path, every, expected_train):
    calls = []
    monkeypatch.setattr(EmptyCache, "clear", lambda self: calls.append("clear"))
    module = instantiate(cfg_for(*TINY).model)
    loader = DataLoader(FakeBatches(), batch_size=3)  # 2 batches per epoch
    trainer = L.Trainer(
        max_epochs=1, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0, default_root_dir=tmp_path,
        callbacks=[EmptyCache(every_n_steps=every)],
    )
    trainer.fit(module, loader, loader)
    # train batches + validation batches (same cadence) + once at the end of validation
    expected = 0 if every == 0 else expected_train + expected_train + 1
    assert len(calls) == expected
    calls.clear()
    trainer.predict(module, loader)
    assert len(calls) == expected_train


def test_empty_cache_really_frees_when_cuda_exists(monkeypatch):
    freed = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(1))
    EmptyCache(every_n_steps=1).clear()
    assert freed == [1]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    EmptyCache(every_n_steps=1).clear()
    assert freed == [1]  # no CUDA: nothing to do


def test_empty_cache_is_off_by_default_and_follows_the_top_level_option():
    off = cfg_for(*TINY, "trainer.max_epochs=1")
    assert off.empty_cache_every_n_steps == 0 and off.trainer.callbacks[-1].every_n_steps == 0
    on = cfg_for(*TINY, "empty_cache_every_n_steps=1")
    assert on.trainer.callbacks[-1].every_n_steps == 1 and on.trainer.callbacks[-1]._target_.endswith("EmptyCache")


FUSION = [
    "model/embedder=fusion",
    "model.age_scale=80.0",
    "model.embedder.encoder.widths=[8,16]",
    "model.embedder.embed_dim=12",
]


def _fusion(mode="concat", **kwargs):
    return SpatialFusionEmbedder(
        CHANNELS,
        lambda **kw: ResEncoder(widths=[8, 16], norm_num_groups=4, **kw),
        mode=mode,
        embed_dim=10,
        norm_num_groups=4,
        **kwargs,
    )


def test_unpooled_encoder_returns_the_feature_map_and_keeps_pooled_keys():
    enc = ResEncoder(widths=[8, 16], embed_dim=10, norm_num_groups=4, pooled=False)
    assert enc(torch.randn(2, 1, 16, 16, 16)).shape == (2, 16, 8, 8, 8) and enc.out_channels == 16
    pooled = ResEncoder(widths=[8, 16], embed_dim=10, norm_num_groups=4)
    assert set(enc.state_dict()) < set(pooled.state_dict())  # same layer indices: old checkpoints load


@pytest.mark.parametrize("mode", ["concat", "gate"])
@pytest.mark.parametrize("shared", [False, True])
def test_spatial_fusion_embedder_gives_one_vector(mode, shared):
    emb = _fusion(mode, shared=shared, fusion_width=12)
    out = emb({m: torch.randn(2, 1, *SPATIAL) for m in CHANNELS})
    assert out.shape == (2, 10) and emb.out_features == 10
    assert len(emb.encoders) == (1 if shared else 3)
    out.sum().backward()  # no unused parameters: every one gets a gradient
    assert all(p.grad is not None for p in emb.parameters())


def test_spatial_fusion_sees_the_channels_jointly():
    """Fusion happens before pooling, so the output depends on which voxels line up across channels."""
    emb = _fusion("concat").eval()
    x = {m: torch.randn(1, 1, *SPATIAL) for m in CHANNELS}
    flipped = dict(x, MT=x["MT"].flip(2))  # same intensities, different spatial alignment with R1
    assert not torch.allclose(emb(x), emb(flipped), atol=1e-4)


def test_gate_weights_sum_to_one():
    emb = _fusion("gate").eval()
    maps = torch.randn(2, 3 * 16, 4, 4, 4)
    assert torch.allclose(torch.softmax(emb.gate(maps), dim=1).sum(1), torch.ones(2, 4, 4, 4), atol=1e-5)


def test_spatial_fusion_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        _fusion("sum")


def test_spatial_fusion_channel_dropout_only_in_training():
    emb = _fusion(channel_dropout=0.5)
    mask = torch.tensor([[True, False, False], [False, True, True]])
    emb.dropped_channels = lambda n, device=None: mask
    x = {c: torch.randn(2, 1, *SPATIAL) for c in CHANNELS}
    masked = {c: x[c] * (~mask[:, i]).float().view(-1, 1, 1, 1, 1) for i, c in enumerate(CHANNELS)}
    emb.eval()
    plain = emb(x)
    emb.train()
    assert torch.allclose(emb(x), emb.eval()(masked), atol=1e-5)
    assert not torch.allclose(emb.train()(x), plain, atol=1e-5)


@pytest.mark.parametrize("mode", ["concat", "gate"])
def test_fusion_config_builds_and_fits(mode, tmp_path):
    cfg = cfg_for(*FUSION, f"model.embedder.mode={mode}", "model.scheduler.T_max=1")
    module = instantiate(cfg.model)
    assert type(module.embedder) is SpatialFusionEmbedder
    assert module.embedder.out_features == 12 == module.head.layers[0].in_features
    loader = DataLoader(FakeBatches(), batch_size=3)
    trainer = L.Trainer(
        max_epochs=1, accelerator="cpu", logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, default_root_dir=tmp_path,
    )
    trainer.fit(module, loader, loader)
    assert trainer.callback_metrics["val/mae"] > 0


def test_warmup_cosine_ramps_then_decays():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = instantiate(cfg_for(*TINY, "model.scheduler.T_max=10", "model.scheduler.warmup_epochs=3").model.scheduler)(opt)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.01)
    assert lrs[0] < lrs[1] < lrs[2] < lrs[3] == pytest.approx(1.0)  # ramp up, peak at the base lr
    assert all(a > b for a, b in zip(lrs[3:], lrs[4:]))  # then cosine decay


def test_warmup_cosine_zero_warmup_is_plain_cosine_and_short_runs_cap_warmup():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    plain = instantiate(cfg_for(*TINY, "model.scheduler.warmup_epochs=0").model.scheduler)(opt)
    assert isinstance(plain, torch.optim.lr_scheduler.CosineAnnealingLR) and opt.param_groups[0]["lr"] == 1.0
    opt = torch.optim.SGD([param], lr=1.0)
    instantiate(cfg_for(*TINY, "model.scheduler.T_max=1").model.scheduler)(opt)  # default warmup 5 > T_max


@pytest.mark.parametrize("pooling", ["avg", "max", "avgmax"])
def test_pooling_option_reaches_encoder_and_fusion(pooling):
    x = torch.randn(2, 1, 8, 8, 8)
    enc = ResEncoder(widths=[8, 16], embed_dim=10, norm_num_groups=4, pooling=pooling)
    assert enc(x).shape == (2, 10)
    cfg = cfg_for(*FUSION, f"model.embedder.pooling={pooling}")
    emb = instantiate(cfg.model.embedder)
    assert emb.tail[-1].in_features == emb.tail[0].num_channels * (2 if pooling == "avgmax" else 1)
    assert emb.tail[2].mode == pooling


def test_global_pool_values_and_validation():
    x = torch.arange(16.0).view(1, 2, 2, 2, 2)
    assert torch.equal(GlobalPool3d("max")(x).flatten(), torch.tensor([7.0, 15.0]))
    assert torch.equal(GlobalPool3d("avg")(x).flatten(), torch.tensor([3.5, 11.5]))
    assert torch.equal(GlobalPool3d("avgmax")(x).flatten(), torch.tensor([3.5, 11.5, 7.0, 15.0]))
    with pytest.raises(ValueError):
        GlobalPool3d("median")


def _resnet(**kwargs):
    return ResNetEncoder(**{"widths": [8, 16], "blocks": 1, "norm_num_groups": 4, **kwargs})


@pytest.mark.parametrize("pooling, embed_dim, expected", [("avg", None, 16), ("avgmax", None, 32), ("avg", 10, 10)])
def test_resnet_encoder_output_is_a_vector_for_any_size(pooling, embed_dim, expected):
    enc = _resnet(pooling=pooling, embed_dim=embed_dim)
    assert enc.embed_dim == expected and enc.out_channels == 16
    for shape in ((16, 16, 16), (21, 14, 18)):
        assert enc(torch.randn(2, 1, *shape)).shape == (2, expected)
    # embed_dim=None: no final linear, the pooled features are the embedding
    assert sum(isinstance(m, torch.nn.Linear) for m in enc.projection) == (0 if embed_dim is None else 1)


@pytest.mark.parametrize("blocks, counts", [(2, [2, 2]), ([1, 3], [1, 3])])
def test_resnet_encoder_stages_downsample_in_their_first_block(blocks, counts):
    enc = _resnet(blocks=blocks)
    assert [len(stage) for stage in enc.stages] == counts
    assert all(isinstance(b, ResBlock) for stage in enc.stages for b in stage)
    assert enc.stages[0][0].conv1.stride == (1, 1, 1)
    assert enc.stages[1][0].conv1.stride == (2, 2, 2) and isinstance(enc.stages[1][0].shortcut, torch.nn.Conv3d)
    assert all(b.conv1.stride == (1, 1, 1) for stage in enc.stages for b in stage[1:])


def test_resnet_stem_pool_is_optional_and_blocks_are_validated():
    assert any(isinstance(m, torch.nn.MaxPool3d) for m in _resnet().stem)
    assert not any(isinstance(m, torch.nn.MaxPool3d) for m in _resnet(stem_pool=False).stem)
    for blocks in ([1, 1, 1], [1, 0]):  # one count per width, each at least 1
        with pytest.raises(ValueError):
            _resnet(blocks=blocks)


def test_unpooled_resnet_returns_the_feature_map_and_works_in_spatial_fusion():
    enc = _resnet(pooled=False)
    out = enc(torch.randn(2, 1, *SPATIAL))
    assert out.ndim == 5 and out.shape[:2] == (2, 16) == (2, enc.out_channels)
    assert isinstance(enc.projection, torch.nn.Identity)
    no_pool = _resnet(pooled=False, stem_pool=False)(torch.randn(2, 1, *SPATIAL))
    assert no_pool.shape[2:] == tuple(2 * s for s in out.shape[2:])
    emb = SpatialFusionEmbedder(CHANNELS, lambda **kw: _resnet(**kw), embed_dim=10, norm_num_groups=4)
    assert emb({m: torch.randn(2, 1, *SPATIAL) for m in CHANNELS}).shape == (2, 10)


ENCODERS = {  # factories that accept in_channels, as early fusion needs
    "conv": lambda **kw: ConvEncoder(widths=[8, 16], embed_dim=10, norm_num_groups=4, **kw),
    "res": lambda **kw: ResEncoder(widths=[8, 16], embed_dim=10, norm_num_groups=4, **kw),
    "resnet": lambda **kw: _resnet(embed_dim=10, **kw),
}


def _early(encoder="res", channel_dropout=0.0):
    return MultiChannelEmbedder(CHANNELS, ENCODERS[encoder], fusion="early", channel_dropout=channel_dropout)


@pytest.mark.parametrize("encoder", list(ENCODERS))
def test_early_fusion_stacks_the_channels_into_one_encoder(encoder):
    emb = _early(encoder)
    assert emb.fusion == "early" and list(emb.encoders) == ["shared"]
    first_conv = next(m for m in emb.modules() if isinstance(m, torch.nn.Conv3d))
    assert first_conv.in_channels == 3
    out = emb({m: torch.randn(2, 1, *SPATIAL) for m in CHANNELS})
    assert out.shape == (2, 10) == (2, emb.out_features)


def test_early_fusion_channel_dropout_zeroes_whole_channels_in_training_only():
    emb = _early(channel_dropout=0.5)
    mask = torch.tensor([[True, False, False], [False, True, True]])
    emb.dropped_channels = lambda n, device=None: mask
    x = {c: torch.randn(2, 1, *SPATIAL) for c in CHANNELS}
    reference = _early()
    reference.load_state_dict(emb.state_dict())
    masked = {c: x[c] * (~mask[:, i]).float().view(-1, 1, 1, 1, 1) for i, c in enumerate(CHANNELS)}
    emb.train()
    assert torch.allclose(emb(x), reference.eval()(masked), atol=1e-5)
    emb.eval()  # dropout is off in eval mode
    assert torch.allclose(emb(x), reference(x), atol=1e-5)


def test_multichannel_embedder_rejects_unknown_fusion():
    with pytest.raises(ValueError, match="fusion"):
        MultiChannelEmbedder(CHANNELS, ENCODERS["res"], fusion="middle")


RESNET = [
    "model/embedder=resnet",
    "model.age_scale=80.0",
    "model.embedder.encoder.widths=[8,16]",
    "model.embedder.encoder.blocks=[1,1]",
    "model.embedder.encoder.norm_num_groups=4",
]
EARLY = "model.embedder.fusion=early"


@pytest.mark.parametrize(
    "overrides, out_features",
    [
        (RESNET, 3 * 16),  # embed_dim null: widths[-1] per channel
        ([*RESNET, EARLY], 16),
        (["model/embedder=res", *TINY, EARLY], 12),
        (["model/embedder=conv", *TINY, EARLY], 12),
    ],
)
def test_config_builds_resnet_and_early_fusion(overrides, out_features):
    module = instantiate(cfg_for(*overrides).model)
    assert module.embedder.out_features == out_features == module.head.layers[0].in_features
    assert len(module.embedder.encoders) == (1 if module.embedder.fusion == "early" else 3)
    batch = next(iter(DataLoader(FakeBatches(), batch_size=2)))
    assert module(module._unpack(batch)[0]).shape == (2,)
