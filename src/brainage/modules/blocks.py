"""3D building blocks shared by the encoders and embedders."""

import torch
from torch import nn

POOLINGS = ("avg", "max", "avgmax")
NORMS = ("batch", "group", "instance", "layer")


def make_conv(in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> nn.Conv3d:
    """``Conv3d`` with "same" padding."""
    return nn.Conv3d(in_channels, out_channels, kernel_size, stride, kernel_size // 2)


def make_act(name: str) -> nn.Module:
    """Activation from its ``torch.nn`` class name (``"SiLU"``, ``"ReLU"``, ...)."""
    return getattr(nn, name)()


def make_norm(num_channels: int, num_groups: int, eps: float, norm: str = "batch") -> nn.Module:
    """Normalization layer: ``batch`` | ``group`` | ``instance`` | ``layer`` (GroupNorm with one group).

    ``batch``: Ioffe & Szegedy 2015 (arXiv:1502.03167); ``group``: Wu & He 2018 (arXiv:1803.08494), bias-free;
    ``instance``: Ulyanov et al. 2016 (arXiv:1607.08022); ``layer``: Ba et al. 2016 (arXiv:1607.06450).
    ``num_groups`` is only used by ``group``. ``batch`` depends on batch statistics (poor at batch size 1);
    the others do not.
    """
    if norm == "batch":
        return nn.BatchNorm3d(num_channels, eps=eps)
    if norm == "instance":
        return nn.InstanceNorm3d(num_channels, eps=eps, affine=True)
    if norm == "layer":
        num_groups = 1
    elif norm != "group":
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    if num_channels % num_groups:
        raise ValueError(f"{num_channels} channels are not divisible by norm_num_groups={num_groups}")
    return nn.GroupNorm(num_groups, num_channels, eps=eps, affine=True, bias=False)


class GlobalPool3d(nn.Module):
    """Global ``avg``, ``max`` or ``avgmax`` (both, concatenated: ``factor`` 2) pooling to ``(B, C * factor, 1, 1, 1)``.

    ``avgmax`` follows timm's ``catavgmax`` pooling (timm/layers/adaptive_avgmax_pool.py).
    """

    def __init__(self, mode: str = "avg"):
        super().__init__()
        if mode not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, got {mode!r}")
        self.mode = mode
        self.factor = 2 if mode == "avgmax" else 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pools = []
        if self.mode in ("avg", "avgmax"):
            pools.append(x.mean(dim=(2, 3, 4), keepdim=True))
        if self.mode in ("max", "avgmax"):
            pools.append(x.amax(dim=(2, 3, 4), keepdim=True))
        return torch.cat(pools, dim=1)

    def extra_repr(self) -> str:
        return f"mode={self.mode}"


def pooled_projection(
    in_channels: int,
    out_features: int | None,
    norm_num_groups: int,
    norm_eps: float,
    activation: str,
    dropout: float,
    pooling: str,
    norm: str = "batch",
) -> list[nn.Module]:
    """Feature map -> vector: norm, act, global pool, flatten, dropout, linear.

    ``out_features=None`` omits the linear layer: the vector is the pooled features, ``in_channels * pool.factor``.
    """
    pool = GlobalPool3d(pooling)
    layers = [
        make_norm(in_channels, norm_num_groups, norm_eps, norm),
        make_act(activation),
        pool,
        nn.Flatten(),
        nn.Dropout(dropout),
    ]
    if out_features is not None:
        layers.append(nn.Linear(in_channels * pool.factor, out_features))
    return layers


class ResBlock(nn.Module):
    """Pre-activation residual block ``x + conv(act(norm(conv(act(norm(x))))))``, 1x1 conv skip if the shape changes.

    ``stride=2`` downsamples inside the block (strided first conv and 1x1 strided skip), as in the first block
    of a ResNet stage. Adapted from MONAI's AutoencoderKL ``AEKLResBlock`` (monai/networks/nets/autoencoderkl.py),
    itself after He et al., "Identity Mappings in Deep Residual Networks", ECCV 2016 (arXiv:1603.05027).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        norm_num_groups: int = 8,
        norm_eps: float = 1e-6,
        activation: str = "SiLU",
        stride: int = 1,
        norm: str = "batch",
    ):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.norm1 = make_norm(in_channels, norm_num_groups, norm_eps, norm)
        self.conv1 = make_conv(in_channels, out_channels, stride=stride)
        self.norm2 = make_norm(out_channels, norm_num_groups, norm_eps, norm)
        self.conv2 = make_conv(out_channels, out_channels)
        self.act = make_act(activation)
        identity = in_channels == out_channels and stride == 1
        self.shortcut = nn.Identity() if identity else make_conv(in_channels, out_channels, 1, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return self.shortcut(x) + h


class ConvBlock(nn.Module):
    """Two ``conv -> norm -> act`` layers: the same interface and cost as ``ResBlock``, without the skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        norm_num_groups: int = 8,
        norm_eps: float = 1e-6,
        activation: str = "SiLU",
        norm: str = "batch",
    ):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.layers = nn.Sequential(
            make_conv(in_channels, out_channels),
            make_norm(out_channels, norm_num_groups, norm_eps, norm),
            make_act(activation),
            make_conv(out_channels, out_channels),
            make_norm(out_channels, norm_num_groups, norm_eps, norm),
            make_act(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
