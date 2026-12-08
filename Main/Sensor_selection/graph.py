from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .drift import DriftCache


@dataclass
class Graph:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor | None = None
    expander_edge_index: torch.Tensor | None = None
    hops: torch.Tensor | None = None
    transitions: torch.Tensor | None = None
    path_success: torch.Tensor | None = None
    drift: DriftCache | None = None
    extra: tuple[str, ...] = ()


@dataclass
class Batch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor | None
    batch: torch.Tensor
    num_graphs: int
    expander_edge_index: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> Batch:
        move = lambda t: None if t is None else t.to(device)
        return Batch(move(self.x), move(self.edge_index), move(self.edge_attr), move(self.batch),
                     self.num_graphs, move(self.expander_edge_index))


def collate(graphs: list[Graph]) -> Batch:
    sizes = torch.tensor([g.x.shape[0] for g in graphs])
    first_node = torch.cumsum(sizes, dim=0) - sizes

    def join(edge_indices: list[torch.Tensor]) -> torch.Tensor:
        counts = torch.tensor([e.shape[1] for e in edge_indices])
        return torch.cat(edge_indices, dim=1) + first_node.repeat_interleave(counts)

    first = graphs[0]
    return Batch(
        x=torch.cat([g.x for g in graphs]),
        edge_index=join([g.edge_index for g in graphs]),
        edge_attr=None if first.edge_attr is None else torch.cat([g.edge_attr for g in graphs]),
        batch=torch.arange(len(graphs)).repeat_interleave(sizes),
        num_graphs=len(graphs),
        expander_edge_index=(None if first.expander_edge_index is None
                             else join([g.expander_edge_index for g in graphs])),
    )


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    return src.new_zeros((dim_size, *src.shape[1:])).index_add_(0, index, src)
