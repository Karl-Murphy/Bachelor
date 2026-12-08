from __future__ import annotations

import math

import numpy as np
import torch

from .graph import Graph


def random_hamiltonian_cycles(num_nodes: int, degree: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    senders, receivers = [], []
    for _ in range(degree):
        perm = rng.permutation(num_nodes)
        prev = np.roll(perm, 1)
        senders += [perm, prev]
        receivers += [prev, perm]
    return np.concatenate(senders), np.concatenate(receivers)


def spectral_gap(senders: np.ndarray, receivers: np.ndarray, num_nodes: int) -> float:
    A = np.zeros((num_nodes, num_nodes))
    np.add.at(A, (senders, receivers), 1.0)
    L = -A
    np.fill_diagonal(L, A.sum(axis=0))
    return float(np.linalg.eigvalsh(L)[1])


def generate_random_expander(num_nodes: int, degree: int = 5, max_num_iters: int = 100,
                             rng: np.random.Generator | None = None) -> torch.Tensor:
    rng = rng if rng is not None else np.random.default_rng()

    if num_nodes <= degree:
        degree = num_nodes - 1

    if num_nodes <= 10:
        senders, receivers = np.nonzero(~np.eye(num_nodes, dtype=bool))
    else:
        lower_bound = max(0.0, 2 * degree - 2 * math.sqrt(2 * degree - 1) - 0.1)
        best_gap = -1.0
        for _ in range(max_num_iters):
            s, r = random_hamiltonian_cycles(num_nodes, degree, rng)
            gap = spectral_gap(s, r, num_nodes)
            if gap > best_gap:
                best_gap, senders, receivers = gap, s, r
            if gap >= lower_bound:
                break

    keep = senders != receivers
    return torch.tensor(np.stack([senders[keep], receivers[keep]]), dtype=torch.long)


def add_expander_edges(graph: Graph, degree: int = 5, max_num_iters: int = 100,
                       seed: int | None = None) -> Graph:
    graph.expander_edge_index = generate_random_expander(graph.x.shape[0], degree, max_num_iters,
                                                         np.random.default_rng(seed))
    return graph
