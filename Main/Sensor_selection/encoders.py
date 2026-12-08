from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


class FeatureEncoder(nn.Module):
    def __init__(self, columns: dict[str, tuple[int, ...]], out_dim: int, exclude: Iterable[str] = ()):
        super().__init__()
        exclude = set(exclude)
        cols = sorted(c for name, cols in columns.items() if name not in exclude for c in cols)
        self.register_buffer("cols", torch.tensor(cols, dtype=torch.long), persistent=False)
        self.linear = nn.Linear(len(cols), out_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features.float()[:, self.cols])
