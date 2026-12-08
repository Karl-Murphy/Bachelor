from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import scatter_sum


class GatedGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0, residual: bool = True):
        super().__init__()
        assert not residual or in_dim == out_dim, "A residual layer needs in_dim == out_dim."
        self.A = nn.Linear(in_dim, out_dim)
        self.B = nn.Linear(in_dim, out_dim)
        self.C = nn.Linear(in_dim, out_dim)
        self.D = nn.Linear(in_dim, out_dim)
        self.E = nn.Linear(in_dim, out_dim)
        self.bn_node_x = nn.BatchNorm1d(out_dim)
        self.bn_edge_e = nn.BatchNorm1d(out_dim)
        self.dropout = dropout
        self.residual = residual

    def forward(self, x: torch.Tensor, e: torch.Tensor,
                edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index
        x_in, e_in = x, e

        Ax, Bx, Dx, Ex = self.A(x), self.B(x), self.D(x), self.E(x)
        Ce = self.C(e)

        e = Dx[dst] + Ex[src] + Ce
        sigma = torch.sigmoid(e)
        numerator = scatter_sum(sigma * Bx[src], dst, x.shape[0])
        denominator = scatter_sum(sigma, dst, x.shape[0])
        x = Ax + numerator / (denominator + 1e-6)

        x = F.dropout(F.relu(self.bn_node_x(x)), self.dropout, training=self.training)
        e = F.dropout(F.relu(self.bn_edge_e(e)), self.dropout, training=self.training)

        if self.residual:
            x = x_in + x
            e = e_in + e
        return x, e
