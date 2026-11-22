"""Embedding schemes: one image volume -> one vector.

Two interchangeable per-channel encoders share the same skeleton (stem, a stack of stages
joined by strided-conv downsampling, global average pool, linear projection) and differ only
in the block used inside a stage:

* ``ConvEncoder``: plain ``conv -> norm -> act`` blocks.
* ``ResEncoder``: pre-activation residual blocks (``ResBlock``).

``MultiChannelEmbedder`` runs one encoder per channel (or one shared encoder) and concatenates
the vectors. Every argument is a plain config value (``encoder`` is a ``_partial_`` Hydra node),
see ``configs/model/embedder``.
"""

from collections.abc import Callable, Sequence

import torch
from torch import nn

def make_conv(in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> nn.Conv3d:
    """``Conv3d`` with "same" padding (``kernel_size // 2``)."""
    return nn.Conv3d(in_channels, out_channels, kernel_size, stride, kernel_size // 2)


def make_act(name: str) -> nn.Module:
    """Activation from its ``torch.nn`` class name (``"SiLU"``, ``"ReLU"``, ``"GELU"``, ...)."""
    return getattr(nn, name)()


def make_norm(num_channels: int, num_groups: int, eps: float) -> nn.GroupNorm:
    """GroupNorm (no batch statistics, so it works with the small batches of 3D volumes)."""
    if num_channels % num_groups:
        raise ValueError(f"{num_channels} channels are not divisible by norm_num_groups={num_groups}")
    return nn.GroupNorm(num_groups, num_channels, eps=eps, affine=True)


class ResBlock(nn.Module):
    """Pre-activation residual block: ``x + conv(act(norm(conv(act(norm(x))))))``.

    The skip is a 1x1 conv when the channel count changes, else the identity.

    Args:
        in_channels: input channels.
        out_channels: output channels (``None``: same as ``in_channels``).
        norm_num_groups: GroupNorm groups; must divide both channel counts.
        norm_eps: GroupNorm epsilon.
        activation: ``torch.nn`` activation class name.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        norm_num_groups: int = 8,
        norm_eps: float = 1e-6,
        activation: str = "SiLU",
    ):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.norm1 = make_norm(in_channels, norm_num_groups, norm_eps)
        self.conv1 = make_conv(in_channels, out_channels)
        self.norm2 = make_norm(out_channels, norm_num_groups, norm_eps)
        self.conv2 = make_conv(out_channels, out_channels)
        self.act = make_act(activation)
        self.shortcut = (
            nn.Identity() if in_channels == out_channels else make_conv(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return self.shortcut(x) + h


class ConvBlock(nn.Module):
    """Two ``conv -> norm -> act`` layers (same interface and cost as ``ResBlock``, no skip)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        norm_num_groups: int = 8,
        norm_eps: float = 1e-6,
        activation: str = "SiLU",
    ):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.layers = nn.Sequential(
            make_conv(in_channels, out_channels),
            make_norm(out_channels, norm_num_groups, norm_eps),
            make_act(activation),
            make_conv(out_channels, out_channels),
            make_norm(out_channels, norm_num_groups, norm_eps),
            make_act(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Encoder(nn.Module):
    """Volume ``(B, in_channels, X, Y, Z)`` -> vector ``(B, embed_dim)``.

    Args:
        block: ``ConvBlock`` or ``ResBlock``.
        in_channels: channels of one input volume (1 for a single MPM map).
        widths: channels of each stage; every stage but the first starts with a stride-2 conv,
            so there are ``len(widths) - 1`` downsamplings.
        blocks_per_stage: blocks in each stage.
        embed_dim: size of the output vector.
        norm_num_groups, norm_eps, activation: see ``ResBlock``.
        dropout: dropout on the pooled features, before the projection.
    """

    def __init__(
        self,
        block: Callable[..., nn.Module],
        in_channels: int = 1,
        widths: Sequence[int] = (16, 32, 64, 128),
        blocks_per_stage: int = 1,
        embed_dim: int = 128,
        norm_num_groups: int = 8,
        norm_eps: float = 1e-6,
        activation: str = "SiLU",
        dropout: float = 0.0,
    ):
        super().__init__()
        widths = [int(w) for w in widths]
        block_kwargs = dict(norm_num_groups=norm_num_groups, norm_eps=norm_eps, activation=activation)
        layers: list[nn.Module] = [make_conv(in_channels, widths[0])]
        prev = widths[0]
        for i, width in enumerate(widths):
            if i > 0:
                layers.append(make_conv(prev, width, kernel_size=3, stride=2))
            for _ in range(blocks_per_stage):
                layers.append(block(in_channels=width, out_channels=width, **block_kwargs))
            prev = width
        layers += [
            make_norm(prev, norm_num_groups, norm_eps),
            make_act(activation),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(prev, embed_dim),
        ]
        self.layers = nn.Sequential(*layers)
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ConvEncoder(Encoder):
    """``Encoder`` made of plain conv blocks."""

    def __init__(self, **kwargs):
        super().__init__(block=ConvBlock, **kwargs)


class ResEncoder(Encoder):
    """``Encoder`` made of residual blocks."""

    def __init__(self, **kwargs):
        super().__init__(block=ResBlock, **kwargs)


class MultiChannelEmbedder(nn.Module):
    """Embed each channel to a vector and concatenate them: ``{name: (B,1,X,Y,Z)} -> (B, n * embed_dim)``.

    Args:
        channels: channel names, in concatenation order (the keys the input dict must have).
        encoder: factory (``ConvEncoder``/``ResEncoder`` as a ``_partial_`` node) called with no
            arguments to build an encoder.
        shared: use a single encoder (same weights) for all channels instead of one each.
        channel_dropout: in training mode only, probability of zeroing the whole volume of a
            channel, drawn independently per subject and channel. At least one channel is always
            kept per subject. 0 disables it.
    """

    def __init__(
        self,
        channels: Sequence[str],
        encoder: Callable[[], Encoder],
        shared: bool = False,
        channel_dropout: float = 0.0,
    ):
        super().__init__()
        if not 0.0 <= channel_dropout < 1.0:
            raise ValueError(f"channel_dropout must be in [0, 1), got {channel_dropout}")
        self.channels = [str(c) for c in channels]
        self.shared = shared
        self.channel_dropout = channel_dropout
        if shared:
            self.encoders = nn.ModuleDict({"shared": encoder()})
        else:
            self.encoders = nn.ModuleDict({c: encoder() for c in self.channels})
        self.embed_dim = next(iter(self.encoders.values())).embed_dim
        self.out_features = self.embed_dim * len(self.channels)

    def dropped_channels(self, batch_size: int, device=None) -> torch.Tensor:
        """Random ``(batch_size, n_channels)`` bool mask, True where the channel is zeroed."""
        n = len(self.channels)
        drop = torch.rand(batch_size, n, device=device) < self.channel_dropout
        all_dropped = drop.all(dim=1)
        if all_dropped.any():  # keep one random channel for those subjects
            keep = torch.randint(n, (batch_size,), device=device)
            drop[all_dropped, keep[all_dropped]] = False
        return drop

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        drop = None
        if self.training and self.channel_dropout > 0:
            drop = self.dropped_channels(len(inputs[self.channels[0]]), inputs[self.channels[0]].device)
        vectors = []
        for i, name in enumerate(self.channels):
            x = inputs[name]
            if drop is not None:
                x = x * (~drop[:, i]).to(x.dtype).view(-1, 1, 1, 1, 1)
            vectors.append(self.encoders["shared" if self.shared else name](x))
        return torch.cat(vectors, dim=1)
