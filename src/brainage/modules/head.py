"""Regression head."""

from collections.abc import Sequence

import torch
from torch import nn

from brainage.modules.blocks import make_act


class MLPHead(nn.Module):
    """MLP ``in_features -> hidden_dims... -> out_features`` (``hidden_dims=[]``: linear regressor)."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: Sequence[int] = (256, 64),
        out_features: int = 1,
        activation: str = "SiLU",
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for dim in map(int, hidden_dims):
            layers += [nn.Linear(prev, dim), make_act(activation), nn.Dropout(dropout)]
            prev = dim
        layers.append(nn.Linear(prev, out_features))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
