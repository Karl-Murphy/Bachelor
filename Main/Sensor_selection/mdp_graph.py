from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

from ..Finite_state_controller import MDP, optimal_costs
from .drift import PURE_ACTIONS, SOLVE_DRIFTS, drift_cache, drift_features, drift_width
from .extra_features import DynamicContext, StaticContext, extra_columns, extra_width, fill_dynamic, static_block
from .graph import Graph

RETURN_STEPS = 10
DRIFT_START = 15 + RETURN_STEPS
EDGE_FEATURES = 8


def node_width(pure_actions: int = PURE_ACTIONS) -> int:
    return DRIFT_START + drift_width(pure_actions)


def _drift_columns(first: int, width: int = 1) -> tuple[int, ...]:
    return tuple(range(DRIFT_START + first, DRIFT_START + first + width))


def fixed_node_columns(pure_actions: int = PURE_ACTIONS) -> dict[str, tuple[int, ...]]:
    m, width = pure_actions, drift_width(pure_actions)
    columns = {
        "goal": (0,),
        "start": (1,),
        "stay": (2,),
        "sensor": (3,),
        "sensors_left_frac": (4,),
        "sensors_left": (5,),
        "spd_rel": (6,),
        "vstar_rel": (7,),
        "spd_log": (8,),
        "vstar_log": (9,),
        "sspd_rel": (10,),
        "sspd_log": (11,),
        "ht_rel": (12,),
        "ht_log": (13,),
        "no_slip": (14,),
        "return_prob": tuple(range(15, 15 + RETURN_STEPS)),
        "drift_parked": _drift_columns(0, m),
        "drift_pass": _drift_columns(m, m),
        "drift_stop_time": _drift_columns(2 * m, m),
        "drift_parked_max": _drift_columns(3 * m),
        "drift_pass_max": _drift_columns(3 * m + 1),
        **{f"{name}_{feature}": _drift_columns(3 * m + 2 + 5 * k + j)
           for k, name in enumerate(SOLVE_DRIFTS)
           for j, feature in enumerate(("occupancy",
                                        "pass",
                                        "dark_cost",
                                        "catch_gain",
                                        "cost_ratio"))},
        "turns_to_goal": _drift_columns(width - 5),
        "dist_to_next_turn": _drift_columns(width - 4),
        "dead_end": _drift_columns(width - 3),
        "dead_end_depth": _drift_columns(width - 2),
        "junction_degree": _drift_columns(width - 1),
    }
    assert sorted(c for cols in columns.values() for c in cols) == list(range(node_width(pure_actions)))
    return columns


NODE_FEATURES = node_width()
NODE_FEATURE_COLUMNS = fixed_node_columns()
EDGE_FEATURE_COLUMNS = {
    "p_forward": (0,),
    "p_backward": (1,),
    "p_min_forward": (2,),
    "p_max_forward": (3,),
    "p_min_backward": (4,),
    "p_max_backward": (5,),
    "closer": (6,),
    "closer_sensor": (7,),
}
assert sorted(c for cols in EDGE_FEATURE_COLUMNS.values() for c in cols) == list(range(EDGE_FEATURES))


def node_feature_columns(extra: Iterable[str] = (), pure_actions: int = PURE_ACTIONS) -> dict[str, tuple[int, ...]]:
    return {**fixed_node_columns(pure_actions), **extra_columns(extra, node_width(pure_actions))}


def action_transitions(mdp: dict) -> np.ndarray:
    T = np.zeros((mdp["n_actions"], mdp["n_states"], mdp["n_states"]))
    for (s, a), (next_states, probs) in mdp["transitions"].items():
        for s_next, p in zip(next_states, probs):
            T[a, s, s_next] += p
    return T


def absorbing_goals(P: np.ndarray, goals: Iterable[int]) -> np.ndarray:
    absorbing = P.copy()
    goals = list(goals)
    absorbing[goals] = 0.0
    absorbing[goals, goals] = 1.0
    return absorbing


def return_probabilities(P: np.ndarray, steps: int = RETURN_STEPS) -> np.ndarray:
    p = [np.ones(len(P))]
    Pk = np.eye(len(P))
    for _ in range(steps):
        Pk = Pk @ P
        p.append(Pk.diagonal().copy())
    f = []
    for k in range(1, steps + 1):
        f.append(p[k] - sum(f[m - 1] * p[k - m] for m in range(1, k)))
    return np.clip(np.cumsum(f, axis=0), 0.0, 1.0).T


def goal_hops(P: np.ndarray, goals: Iterable[int]) -> np.ndarray:
    hops = np.full(len(P), np.inf)
    frontier = list(goals)
    hops[frontier] = 0.0
    while frontier:
        reached = np.flatnonzero((P[:, frontier] > 0).any(axis=1) & np.isinf(hops))
        hops[reached] = hops[frontier[0]] + 1.0
        frontier = list(reached)
    return hops


def mdp_to_graph(mdp: dict, sensors: Iterable[int] | None = None, sensors_left: int = 0,
                 budget: int = 0, drifts: Iterable[str] = SOLVE_DRIFTS, extra: Iterable[str] = (),
                 drift_train: dict | None = None, pure_actions: int = PURE_ACTIONS) -> Graph:
    extra = tuple(extra)
    n = mdp["n_states"]
    T = action_transitions(mdp)
    P, P_min, P_max = T.mean(axis=0), T.min(axis=0), T.max(axis=0)
    goals = list(mdp["terminal_states"])
    spd = goal_hops(P, goals)
    connected = (P + P.T) > 0
    np.fill_diagonal(connected, False)
    src, dst = np.nonzero(connected)
    closer = np.sign(spd[src] - spd[dst])
    edge_attr = np.stack([P[src, dst], P[dst, src], P_min[src, dst], P_max[src, dst],
                          P_min[dst, src], P_max[dst, src], closer, np.zeros(len(src))], axis=1)

    moves = P > 0
    np.fill_diagonal(moves, False)
    hops = shortest_path(sparse.csr_matrix(moves), unweighted=True)
    x = np.zeros((n, node_width(pure_actions)))
    x[goals, 0] = 1.0
    x[np.asarray(mdp["initial_states"], dtype=int), 1] = 1.0
    x[:, 2] = P.diagonal()
    nongoal = np.ones(n, dtype=bool)
    nongoal[goals] = False
    v_star = optimal_costs(MDP(**mdp))
    for i, d in ((6, spd), (7, v_star)):
        mean = d[nongoal].mean() if nongoal.any() else 0.0
        x[:, i] = d / mean if mean > 0 else 0.0
        x[:, i + 2] = np.log1p(d)
    x[:, 15:DRIFT_START] = return_probabilities(absorbing_goals(P, goals))
    if extra:
        x = np.concatenate([x, static_block(extra, StaticContext(mdp, T, P, goals, spd, hops, v_star))], axis=1)
    graph = Graph(x=torch.tensor(x, dtype=torch.float32),
                  edge_index=torch.tensor(np.stack([src, dst]), dtype=torch.long),
                  edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
                  hops=torch.tensor(hops, dtype=torch.float32),
                  transitions=torch.tensor(P, dtype=torch.float64),
                  path_success=torch.tensor(path_success(P_max, hops), dtype=torch.float32),
                  drift=drift_cache(mdp, T, v_star, drifts, drift_train, pure_actions),
                  extra=extra)
    return with_sensors(graph, sensors or (), sensors_left, budget)


def with_sensors(graph: Graph, sensors: Iterable[int], sensors_left: int = 0, budget: int = 0) -> Graph:
    x = graph.x.clone()
    x[:, 3] = 0.0
    sensors = list(sensors)
    if sensors:
        x[sensors, 3] = 1.0
    x[:, 4] = sensors_left / budget if budget else 0.0
    x[:, 5] = float(sensors_left)
    x[:, 10:12] = -1.0
    x[:, 14] = -1.0
    edge_attr = graph.edge_attr
    if edge_attr is not None:
        edge_attr = edge_attr.clone()
        edge_attr[:, 7] = 0.0
    if sensors and graph.hops is not None:
        to_sensors = graph.hops[:, sensors]
        d = to_sensors.min(dim=1).values
        if edge_attr is not None:
            src, dst = graph.edge_index
            edge_attr[:, 7] = torch.nan_to_num(torch.sign(d[src] - d[dst]))
        reach = torch.isfinite(d)
        others = reach & (x[:, 3] == 0) & (x[:, 0] == 0)
        mean = d[others].mean() if others.any() else torch.tensor(0.0)
        x[reach, 10] = d[reach] / mean if mean > 0 else 0.0
        x[reach, 11] = torch.log1p(d[reach])
        if graph.path_success is not None:
            nearest = to_sensors == d[:, None]
            p = torch.where(nearest, graph.path_success[:, sensors], torch.zeros(())).max(dim=1).values
            x[reach, 14] = p[reach]
    if graph.transitions is not None:
        h = hitting_time(graph.transitions, (x[:, 0] > 0) | (x[:, 3] > 0)).to(x.dtype)
        free = h > 0
        mean = h[free].mean() if free.any() else torch.tensor(0.0)
        x[:, 12] = h / mean if mean > 0 else 0.0
        x[:, 13] = torch.log1p(h)
    fixed = x.shape[1] - extra_width(graph.extra)
    if graph.drift is not None:
        x[:, DRIFT_START:fixed] = torch.from_numpy(drift_features(graph.drift, sensors)).to(x.dtype)
    if graph.extra:
        if graph.hops is None or graph.transitions is None:
            raise ValueError("Extra features need the graph's hops and transitions")
        fill_dynamic(graph.extra, x[:, fixed:],
                     DynamicContext(x[:, :fixed], graph.hops, graph.transitions, sensors,
                                    x[:, 0] > 0, x[:, 3] > 0))
    return replace(graph, x=x, edge_attr=edge_attr)


def path_success(q: np.ndarray, hops: np.ndarray) -> np.ndarray:
    n = len(q)
    R = np.eye(n)
    us, ts = np.nonzero(q * ~np.eye(n, dtype=bool))
    finite = np.isfinite(hops)
    for k in range(1, int(hops[finite].max()) + 1 if finite.any() else 1):
        rows, cols = np.nonzero((hops[:, us] == k - 1) & (hops[:, ts] == k))
        np.maximum.at(R, (rows, ts[cols]), R[rows, us[cols]] * q[us[cols], ts[cols]])
    return R


def hitting_time(P: torch.Tensor, absorbing: torch.Tensor) -> torch.Tensor:
    h = torch.zeros(len(P), dtype=torch.float64)
    free = ~absorbing
    if free.any():
        Q = P[free][:, free].double()
        h[free] = torch.linalg.solve(torch.eye(len(Q), dtype=torch.float64) - Q, torch.ones(len(Q), dtype=torch.float64))
    return h
