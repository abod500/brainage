"""Per-channel volume encoders and the multichannel embedders built on them."""

from collections.abc import Callable, Sequence

import torch
from torch import nn

from brainage.modules.blocks import ConvBlock, GlobalPool3d, ResBlock, make_act, make_conv, make_norm, pooled_projection


def stage_strides(strides: int | Sequence[int], n_stages: int) -> list[int]:
    """Per-stage downsampling stride: an int is used for every stage after the first (which keeps stride 1)."""
    out = [1] + [int(strides)] * (n_stages - 1) if isinstance(strides, int) else [int(x) for x in strides]
    if len(out) != n_stages or min(out) < 1:
        raise ValueError(f"strides must give a stride >= 1 for each of the {n_stages} stages, got {out}")
    return out


def stage_blocks(blocks: int | Sequence[int], n_stages: int) -> list[int]:
    """Per-stage block count: an int is used for every stage."""
    out = [int(blocks)] * n_stages if isinstance(blocks, int) else [int(b) for b in blocks]
    if len(out) != n_stages or min(out) < 1:
        raise ValueError(f"blocks must give >= 1 block for each of the {n_stages} stages, got {out}")
    return out


class Encoder(nn.Module):
    """Volume ``(B, in_channels, X, Y, Z)`` -> vector ``(B, embed_dim)``: conv stem, stages joined by strided convs, pooled projection.

    One stage per entry of ``widths``, each with ``blocks`` blocks (int or one per stage). ``pooled=False``
    drops the projection and returns the feature map ``(B, widths[-1], ...)`` for ``SpatialFusionEmbedder``.
    """

    def __init__(
        self,
        block: Callable[..., nn.Module],
        in_channels: int = 1,
        widths: Sequence[int] = (16, 32, 64, 128),
        blocks: int | Sequence[int] = 1,
        strides: int | Sequence[int] = 2,
        embed_dim: int | None = None,
        norm_num_groups: int = 8,
        norm: str = "batch",
        norm_eps: float = 1e-6,
        activation: str = "SiLU",
        dropout: float = 0.0,
        pooled: bool = True,
        pooling: str = "avg",
    ):
        super().__init__()
        widths = [int(w) for w in widths]
        embed_dim = widths[-1] if embed_dim is None else int(embed_dim)  # default: the last width
        blocks = stage_blocks(blocks, len(widths))
        strides = stage_strides(strides, len(widths))
        block_kwargs = dict(norm_num_groups=norm_num_groups, norm_eps=norm_eps, activation=activation, norm=norm)
        layers: list[nn.Module] = [make_conv(in_channels, widths[0])]
        prev = widths[0]
        for i, (width, n, stride) in enumerate(zip(widths, blocks, strides)):
            if i > 0:
                layers.append(make_conv(prev, width, kernel_size=3, stride=stride))
            layers += [block(in_channels=width, out_channels=width, **block_kwargs) for _ in range(n)]
            prev = width
        if pooled:
            layers += pooled_projection(prev, embed_dim, dropout=dropout, pooling=pooling, **block_kwargs)
        self.layers = nn.Sequential(*layers)
        self.pooled = pooled
        self.embed_dim = embed_dim
        self.out_channels = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ConvEncoder(Encoder):
    """``Encoder`` made of plain ``ConvBlock``s."""

    def __init__(self, **kwargs):
        super().__init__(block=ConvBlock, **kwargs)


class ResEncoder(Encoder):
    """``Encoder`` made of ``ResBlock``s."""

    def __init__(self, **kwargs):
        super().__init__(block=ResBlock, **kwargs)


class ResNetEncoder(nn.Module):
    """ResNet-style volume encoder ``(B, in_channels, X, Y, Z) -> (B, embed_dim)`` (He et al. 2016, arXiv:1512.03385; pre-activation blocks, arXiv:1603.05027).

    Stem (conv, norm, act, optional max pool), then one stage per width whose first ``ResBlock`` downsamples
    by its stride, then the pooled projection. ``embed_dim=None`` drops the final linear: the embedding is
    the pooled features, ``widths[-1] * pool factor``. ``pooled=False`` returns the feature map instead.
    """

    def __init__(
        self,
        in_channels: int = 1,
        widths: Sequence[int] = (64, 128, 256, 512),
        blocks: int | Sequence[int] = (2, 2, 2, 2),
        strides: int | Sequence[int] = 2,
        stem_kernel: int = 7,
        stem_stride: int = 2,
        stem_pool: bool = True,
        embed_dim: int | None = None,
        norm_num_groups: int = 8,
        norm: str = "batch",
        norm_eps: float = 1e-5,
        activation: str = "ReLU",
        dropout: float = 0.0,
        pooled: bool = True,
        pooling: str = "avg",
    ):
        super().__init__()
        widths = [int(w) for w in widths]
        blocks = stage_blocks(blocks, len(widths))
        strides = stage_strides(strides, len(widths))
        block_kwargs = dict(norm_num_groups=norm_num_groups, norm_eps=norm_eps, activation=activation, norm=norm)
        stem: list[nn.Module] = [
            make_conv(in_channels, widths[0], stem_kernel, stem_stride),
            make_norm(widths[0], norm_num_groups, norm_eps, norm),
            make_act(activation),
        ]
        if stem_pool:
            stem.append(nn.MaxPool3d(3, 2, 1))
        self.stem = nn.Sequential(*stem)
        stages = []
        prev = widths[0]
        for width, n, stride in zip(widths, blocks, strides):
            stage = [ResBlock(prev, width, stride=stride, **block_kwargs)]
            stage += [ResBlock(width, width, **block_kwargs) for _ in range(n - 1)]
            stages.append(nn.Sequential(*stage))
            prev = width
        self.stages = nn.Sequential(*stages)
        if pooled:
            self.projection = nn.Sequential(
                *pooled_projection(prev, embed_dim, dropout=dropout, pooling=pooling, **block_kwargs)
            )
        else:
            self.projection = nn.Identity()
        self.pooled = pooled
        self.out_channels = prev
        self.embed_dim = prev * GlobalPool3d(pooling).factor if embed_dim is None else embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.stages(self.stem(x)))


class MultiChannelBase(nn.Module):
    """One encoder per channel (or one ``shared``) plus train-time channel dropout."""

    def __init__(
        self,
        channels: Sequence[str],
        encoder: Callable[[], nn.Module],
        shared: bool = False,
        channel_dropout: float = 0.0,
    ):
        super().__init__()
        if not 0.0 <= channel_dropout < 1.0:
            raise ValueError(f"channel_dropout must be in [0, 1), got {channel_dropout}")
        self.channels = [str(c) for c in channels]
        self.shared = shared
        self.channel_dropout = channel_dropout
        names = ["shared"] if shared else self.channels
        self.encoders = nn.ModuleDict({name: encoder() for name in names})

    def dropped_channels(self, batch_size: int, device=None) -> torch.Tensor:
        """Random ``(batch_size, n_channels)`` mask, True where a channel is zeroed; never all of a subject's."""
        n = len(self.channels)
        drop = torch.rand(batch_size, n, device=device) < self.channel_dropout
        all_dropped = drop.all(dim=1)
        if all_dropped.any():
            keep = torch.randint(n, (batch_size,), device=device)
            drop[all_dropped, keep[all_dropped]] = False
        return drop

    def apply_channel_dropout(self, inputs: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """The inputs in channel order, dropped volumes zeroed (training mode only)."""
        xs = [inputs[c] for c in self.channels]
        if not (self.training and self.channel_dropout > 0):
            return xs
        drop = self.dropped_channels(len(xs[0]), xs[0].device)
        return [x * (~drop[:, i]).to(x.dtype).view(-1, 1, 1, 1, 1) for i, x in enumerate(xs)]

    def encode(self, inputs: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """Each channel through its encoder, after channel dropout."""
        xs = self.apply_channel_dropout(inputs)
        return [self.encoders["shared" if self.shared else name](x) for name, x in zip(self.channels, xs)]


class MultiChannelEmbedder(MultiChannelBase):
    """Embed the channels ``{name: (B,1,X,Y,Z)}`` to one vector.

    ``late`` fusion: embed each channel to a vector (one encoder per channel, or one ``shared``) and
    concatenate, ``-> (B, n * embed_dim)``. ``early`` fusion: stack the channels as the input channels of a
    single encoder, ``encoder(in_channels=n)``, ``-> (B, embed_dim)``; ``shared`` is implied (and ignored).
    Channel dropout zeroes whole channels in both modes.
    """

    FUSIONS = ("late", "early")

    def __init__(
        self,
        channels: Sequence[str],
        encoder: Callable[..., Encoder],
        shared: bool = False,
        channel_dropout: float = 0.0,
        fusion: str = "late",
    ):
        if fusion not in self.FUSIONS:
            raise ValueError(f"fusion must be one of {self.FUSIONS}, got {fusion!r}")
        if fusion == "early":
            n = len(channels)
            super().__init__(channels, lambda: encoder(in_channels=n), True, channel_dropout)
        else:
            super().__init__(channels, encoder, shared, channel_dropout)
        self.fusion = fusion
        self.embed_dim = next(iter(self.encoders.values())).embed_dim
        self.out_features = self.embed_dim * (len(self.channels) if fusion == "late" else 1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.fusion == "early":
            return self.encoders["shared"](torch.cat(self.apply_channel_dropout(inputs), dim=1))
        return torch.cat(self.encode(inputs), dim=1)


class SpatialFusionEmbedder(MultiChannelBase):
    """Fuse the channels' feature maps voxel-wise before pooling, ``{name: (B,1,X,Y,Z)} -> (B, embed_dim)``.

    ``concat``: concatenation + 1x1x1 conv to ``fusion_width``. ``gate``: a 1x1x1 conv gives softmax
    weights per channel and voxel, the maps are summed with them, then a 1x1x1 conv to ``fusion_width``.
    ``fusion_blocks`` ``ResBlock``s and the pooled projection follow.
    """

    MODES = ("concat", "gate")

    def __init__(
        self,
        channels: Sequence[str],
        encoder: Callable[..., Encoder],
        mode: str = "concat",
        fusion_width: int | None = None,
        fusion_blocks: int = 1,
        embed_dim: int | None = None,
        shared: bool = False,
        channel_dropout: float = 0.0,
        dropout: float = 0.0,
        pooling: str = "avg",
        norm_num_groups: int = 8,
        norm: str = "batch",
        norm_eps: float = 1e-6,
        activation: str = "SiLU",
    ):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        super().__init__(channels, lambda: encoder(pooled=False), shared, channel_dropout)
        self.mode = mode
        width = next(iter(self.encoders.values())).out_channels
        n = len(self.channels)
        fusion_width = width if fusion_width is None else int(fusion_width)
        if mode == "concat":
            self.fuse = make_conv(n * width, fusion_width, kernel_size=1)
        else:
            self.gate = make_conv(n * width, n, kernel_size=1)
            self.fuse = nn.Identity() if width == fusion_width else make_conv(width, fusion_width, kernel_size=1)
        embed_dim = fusion_width if embed_dim is None else int(embed_dim)  # default: the fusion width
        block_kwargs = dict(norm_num_groups=norm_num_groups, norm_eps=norm_eps, activation=activation, norm=norm)
        self.blocks = nn.Sequential(*[ResBlock(fusion_width, fusion_width, **block_kwargs) for _ in range(fusion_blocks)])
        self.tail = nn.Sequential(
            *pooled_projection(fusion_width, embed_dim, dropout=dropout, pooling=pooling, **block_kwargs)
        )
        self.embed_dim = self.out_features = embed_dim

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        maps = self.encode(inputs)
        stacked = torch.cat(maps, dim=1)
        if self.mode == "concat":
            fused = self.fuse(stacked)
        else:
            weights = torch.softmax(self.gate(stacked), dim=1)
            fused = self.fuse(sum(weights[:, i : i + 1] * m for i, m in enumerate(maps)))
        return self.tail(self.blocks(fused))
