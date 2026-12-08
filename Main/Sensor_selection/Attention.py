from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import Batch, scatter_sum
from .MPNN import GatedGCNLayer


@dataclass
class ExphormerState:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch: torch.Tensor
    exp_edge_index: torch.Tensor | None = None
    exp_edge_attr: torch.Tensor | None = None
    attn_edge_index: torch.Tensor | None = None
    virt_h: torch.Tensor | None = None
    virt_edge_attr: torch.Tensor | None = None


class AttentionEdges(nn.Module):
    def __init__(self, dim_h: int, dim_edge: int, num_virt_node: int = 0):
        super().__init__()
        self.num_virt_node = num_virt_node
        self.exp_edge_attr = nn.Embedding(1, dim_edge)
        if num_virt_node > 0:
            self.virt_node_emb = nn.Embedding(num_virt_node, dim_h)
            self.virt_edge_out_emb = nn.Embedding(num_virt_node, dim_edge)
            self.virt_edge_in_emb = nn.Embedding(num_virt_node, dim_edge)

    def forward(self, batch: Batch, state: ExphormerState) -> None:
        if batch.expander_edge_index is None:
            raise ValueError("Expander edges not stored in the graphs; run Exphormer.prepare_graph on each.")
        expander = batch.expander_edge_index
        state.exp_edge_index = torch.cat([state.edge_index, expander], dim=1)
        state.exp_edge_attr = torch.cat([state.edge_attr, self.exp_edge_attr.weight.expand(expander.shape[1], -1)],
                                        dim=0)
        state.attn_edge_index = state.exp_edge_index
        if self.num_virt_node == 0:
            return

        num_node, num_graphs = state.x.shape[0], batch.num_graphs
        nodes = torch.arange(num_node, device=state.x.device)
        state.virt_h = self.virt_node_emb.weight.repeat_interleave(num_graphs, dim=0)
        virt_edges, virt_edge_attr = [], []
        for idx in range(self.num_virt_node):
            virt = num_node + idx * num_graphs + state.batch
            virt_edges += [torch.stack([nodes, virt]), torch.stack([virt, nodes])]
            virt_edge_attr += [self.virt_edge_in_emb.weight[idx].expand(num_node, -1),
                               self.virt_edge_out_emb.weight[idx].expand(num_node, -1)]
        state.attn_edge_index = torch.cat([state.exp_edge_index, *virt_edges], dim=1)
        state.virt_edge_attr = torch.cat(virt_edge_attr, dim=0)


class ExphormerAttention(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int, use_bias: bool = False,
                 dim_edge: int | None = None):
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError("hidden dimension is not dividable by the number of heads")
        self.out_dim = out_dim // num_heads
        self.num_heads = num_heads
        dim_edge = dim_edge or in_dim
        self.Q = nn.Linear(in_dim, out_dim, bias=use_bias)
        self.K = nn.Linear(in_dim, out_dim, bias=use_bias)
        self.E = nn.Linear(dim_edge, out_dim, bias=use_bias)
        self.V = nn.Linear(in_dim, out_dim, bias=use_bias)

    def forward(self, state: ExphormerState) -> tuple[torch.Tensor, torch.Tensor | None]:
        h, edge_attr = state.x, state.exp_edge_attr
        if state.virt_h is not None:
            h = torch.cat([h, state.virt_h], dim=0)
            edge_attr = torch.cat([edge_attr, state.virt_edge_attr], dim=0)

        shape = (-1, self.num_heads, self.out_dim)
        Q_h, K_h, V_h = self.Q(h).view(shape), self.K(h).view(shape), self.V(h).view(shape)
        E = self.E(edge_attr).view(shape)

        src, dst = state.attn_edge_index
        score = K_h[src] * Q_h[dst] / math.sqrt(self.out_dim)
        score = score * E
        score = torch.exp(score.sum(-1, keepdim=True).clamp(-5, 5))

        wV = scatter_sum(V_h[src] * score, dst, h.shape[0])
        Z = scatter_sum(score, dst, h.shape[0])
        h_out = (wV / (Z + 1e-6)).view(-1, self.out_dim * self.num_heads)
        num_node = state.x.shape[0]
        return h_out[:num_node], (None if state.virt_h is None else h_out[num_node:])


class LocalModel(nn.Module):
    def __init__(self, dim_h: int, dropout: float = 0.0):
        super().__init__()
        self.local_model = GatedGCNLayer(dim_h, dim_h, dropout=dropout, residual=True)
        self.norm1_local = nn.BatchNorm1d(dim_h)

    def forward(self, state: ExphormerState) -> torch.Tensor:
        h_local, state.edge_attr = self.local_model(state.x, state.edge_attr, state.edge_index)
        return self.norm1_local(h_local)


class GlobalModel(nn.Module):
    def __init__(self, dim_h: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.self_attn = ExphormerAttention(dim_h, dim_h, num_heads, use_bias=False)
        self.norm1_attn = nn.BatchNorm1d(dim_h)
        self.dropout_attn = nn.Dropout(dropout)

    def forward(self, state: ExphormerState) -> torch.Tensor:
        h_attn, virt_h = self.self_attn(state)
        if virt_h is not None:
            state.virt_h = virt_h
        return self.norm1_attn(state.x + self.dropout_attn(h_attn))


class MultiLayer(nn.Module):
    def __init__(self, dim_h: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.models = nn.ModuleList([LocalModel(dim_h, dropout), GlobalModel(dim_h, num_heads, dropout)])

        self.ff_linear1 = nn.Linear(dim_h, dim_h * 2)
        self.ff_linear2 = nn.Linear(dim_h * 2, dim_h)
        self.norm2 = nn.BatchNorm1d(dim_h)
        self.ff_dropout1 = nn.Dropout(dropout)
        self.ff_dropout2 = nn.Dropout(dropout)

    def forward(self, state: ExphormerState) -> ExphormerState:
        h = sum(model(state) for model in self.models)
        h = h + self.ff_dropout2(self.ff_linear2(self.ff_dropout1(F.relu(self.ff_linear1(h)))))
        state.x = self.norm2(h)
        return state
