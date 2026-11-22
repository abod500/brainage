"""Regression head: MLP from the concatenated embedding to a single value."""

from collections.abc import Sequence

import torch
from torch import nn


class MLPHead(nn.Module):
    """``in_features -> hidden_dims... -> out_features`` (``hidden_dims=[]`` is a linear regressor)."""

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
        for dim in hidden_dims:
            layers += [nn.Linear(prev, int(dim)), getattr(nn, activation)(), nn.Dropout(dropout)]
            prev = int(dim)
        layers.append(nn.Linear(prev, out_features))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
