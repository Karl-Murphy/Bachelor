from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn

from ..Finite_state_controller import train_options
from .Attention import AttentionEdges, ExphormerState, MultiLayer
from .encoders import FeatureEncoder
from .graph import Batch, Graph
from .drift import PURE_ACTIONS, SOLVE_DRIFTS
from .mdp_graph import EDGE_FEATURE_COLUMNS, node_feature_columns
from .transforms import add_expander_edges


@dataclass
class ExphormerConfig:
    exp_deg: int = 5
    num_virt_node: int = 1
    layers: int = 5
    n_heads: int = 4
    dim_hidden: int = 40
    dropout: float = 0.1
    layers_post_mp: int = 2
    drifts: tuple[str, ...] = SOLVE_DRIFTS
    extra_features: tuple[str, ...] = ()
    drop_features: tuple[str, ...] = ()
    drift_train: dict | None = None
    pure_actions: int = PURE_ACTIONS

    def __post_init__(self):
        if self.pure_actions < 1:
            raise ValueError(f"pure_actions must be at least 1, got {self.pure_actions}")
        node_columns = node_feature_columns(self.extra_features, self.pure_actions)
        unknown = sorted(set(self.drop_features) - set(node_columns) - set(EDGE_FEATURE_COLUMNS))
        if unknown:
            raise ValueError(f"Unknown drop_features {unknown}")

    @property
    def node_columns(self) -> dict[str, tuple[int, ...]]:
        return node_feature_columns(self.extra_features, self.pure_actions)


class Exphormer(nn.Module):
    def __init__(self, config: ExphormerConfig | None = None):
        super().__init__()
        config = config or ExphormerConfig()
        self.config = config
        dim = config.dim_hidden
        self.node_encoder = FeatureEncoder(config.node_columns, dim, config.drop_features)
        self.edge_encoder = FeatureEncoder(EDGE_FEATURE_COLUMNS, dim, config.drop_features)
        self.attention_edges = AttentionEdges(dim, dim, config.num_virt_node)
        self.layers = nn.ModuleList(MultiLayer(dim, config.n_heads, config.dropout) for _ in range(config.layers))

        head = []
        for _ in range(config.layers_post_mp - 1):
            head += [nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(config.dropout)]
        self.head = nn.Sequential(*head, nn.Linear(dim, 1))

    def forward(self, batch: Batch) -> torch.Tensor:
        return self.head(self.embed(batch)).squeeze(-1)

    def embed(self, batch: Batch) -> torch.Tensor:
        state = ExphormerState(self.node_encoder(batch.x), batch.edge_index, self.edge_encoder(batch.edge_attr),
                               batch.batch)
        self.attention_edges(batch, state)
        for layer in self.layers:
            layer(state)
        return state.x


def prepare_graph(graph: Graph, config: ExphormerConfig, seed: int | None = 0) -> Graph:
    add_expander_edges(graph, config.exp_deg, seed=seed)
    return graph


def save_model(model: Exphormer, path: str | Path, **extra) -> None:
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict(), **extra}, path)


def load_model(path: str | Path, device: str | torch.device | None = None) -> tuple[Exphormer, ExphormerConfig]:
    device = device or "cpu"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    known = {f.name for f in fields(ExphormerConfig)}
    config = ExphormerConfig(**{k: v for k, v in checkpoint["config"].items() if k in known})
    if config.drift_train is not None:
        config.drift_train = train_options(config.drift_train)
    model = Exphormer(config)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), config
