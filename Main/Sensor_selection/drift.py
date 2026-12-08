from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..Finite_state_controller import evaluate_placement

PURE_ACTIONS = 4
SOLVE_DRIFTS = ("fsc", "uniform")
MAX_CONDITION = 1e12
SOLVE_FEATURES = 5
STATIC_FEATURES = 5


def pure_width(pure_actions: int = PURE_ACTIONS) -> int:
    return 3 * pure_actions + 2


def drift_width(pure_actions: int = PURE_ACTIONS) -> int:
    return pure_width(pure_actions) + SOLVE_FEATURES * len(SOLVE_DRIFTS) + STATIC_FEATURES


@dataclass
class SolveDrift:
    P: np.ndarray
    N0: np.ndarray
    rowsum: np.ndarray = field(init=False)
    colsum: np.ndarray = field(init=False)

    def __post_init__(self):
        self.rowsum, self.colsum = self.N0.sum(axis=1), self.N0.sum(axis=0)


@dataclass
class DriftCache:
    goal: np.ndarray
    T: np.ndarray
    succ: np.ndarray
    step_time: np.ndarray
    v_star: np.ndarray
    c_full: float
    solve: dict[str, SolveDrift | None]
    static: np.ndarray
    pure_actions: int = PURE_ACTIONS


def drift_cache(mdp: dict, transitions: np.ndarray, v_star: np.ndarray,
                drifts: Iterable[str] = SOLVE_DRIFTS, drift_train: dict | None = None,
                pure_actions: int = PURE_ACTIONS) -> DriftCache:
    if pure_actions < 1:
        raise ValueError(f"pure_actions must be at least 1, got {pure_actions}")
    drifts = tuple(drifts)
    unknown = set(drifts) - set(SOLVE_DRIFTS)
    if unknown:
        raise ValueError(f"Unknown drifts {sorted(unknown)}, expected some of {SOLVE_DRIFTS}")
    n_actions, n, _ = transitions.shape
    goal = np.zeros(n, dtype=bool)
    goal[list(mdp["terminal_states"])] = True
    T = np.flatnonzero(~goal)

    moves = transitions.copy()
    moves[:, np.arange(n), np.arange(n)] = 0.0
    succ = moves.argmax(axis=2)
    blocked = moves.max(axis=2) == 0.0
    succ[blocked] = np.broadcast_to(np.arange(n), succ.shape)[blocked]
    p = np.take_along_axis(transitions, succ[:, :, None], axis=2)[:, :, 0]
    step_time = np.where(p > 0.0, 1.0 / np.maximum(p, 1e-300), 0.0)

    solve = {name: _solve_drift(transitions, T, _drift_policy(name, mdp, n_actions, drift_train))
             if name in drifts else None
             for name in SOLVE_DRIFTS}
    return DriftCache(goal, T, succ, step_time, v_star, float(v_star[T].mean()), solve,
                      static_features(transitions, goal, succ), pure_actions)


def _drift_policy(name: str, mdp: dict, n_actions: int, drift_train: dict | None = None) -> np.ndarray:
    if name == "uniform":
        return np.full(n_actions, 1.0 / n_actions)
    _, fsc, _ = evaluate_placement(mdp, [], **(drift_train or {}))
    return fsc.policy(0)


def _solve_drift(transitions: np.ndarray, T: np.ndarray, x: np.ndarray) -> SolveDrift | None:
    P = np.tensordot(x, transitions, axes=1)
    M = np.eye(len(T)) - P[np.ix_(T, T)]
    with np.errstate(divide="ignore", invalid="ignore"):
        condition = np.linalg.cond(M)
    if not condition <= MAX_CONDITION:
        return None
    return SolveDrift(P, np.linalg.inv(M))


def drift_features(cache: DriftCache, sensors: Iterable[int]) -> np.ndarray:
    sensors = np.unique(np.asarray(list(sensors), dtype=int))
    sensors = sensors[~cache.goal[sensors]]
    is_sensor = np.zeros(len(cache.goal), dtype=bool)
    is_sensor[sensors] = True
    x = np.concatenate([pure_features(cache, is_sensor), solve_features(cache, sensors), cache.static], axis=1)
    x[cache.goal | is_sensor] = 0.0
    if not np.isfinite(x).all():
        raise FloatingPointError("Drift features are not finite")
    return x


def pure_features(cache: DriftCache, is_sensor: np.ndarray) -> np.ndarray:
    n_actions, n = cache.succ.shape
    T, n_T = cache.T, len(cache.T)
    stop = cache.goal | is_sensor
    rows = np.arange(n_T)
    parked, passing = np.zeros((n_actions, n)), np.zeros((n_actions, n))
    stop_time = np.zeros((n_actions, n))
    for a in range(n_actions):
        succ, step_time = cache.succ[a], cache.step_time[a]
        halt = stop | (succ == np.arange(n))
        pos, time = T.copy(), np.zeros(n_T)
        visited = np.zeros((n_T, n), dtype=bool)
        active = np.ones(n_T, dtype=bool)
        while active.any():
            visited[rows[active], pos[active]] = True
            nxt = succ[pos]
            moving = active & ~halt[pos] & ~visited[rows, nxt]
            time[moving] += step_time[pos[moving]]
            pos[moving] = nxt[moving]
            active = moving
        stuck = ~stop[pos]
        sink = succ[pos] == pos
        parked[a] = np.bincount(pos[stuck & sink], minlength=n) / n_T
        passing[a] = visited[stuck].sum(axis=0) / n_T
        stop_time[a, T] = np.log1p(time)

    m = cache.pure_actions
    out = np.zeros((n, pure_width(m)))
    k = min(n_actions, m)
    out[:, :k] = parked[:k].T
    out[:, m:m + k] = passing[:k].T
    out[:, 2 * m:2 * m + k] = stop_time[:k].T
    out[:, 3 * m] = parked.max(axis=0)
    out[:, 3 * m + 1] = passing.max(axis=0)
    return out


def solve_drift_quantities(drift: SolveDrift, T: np.ndarray, c: np.ndarray, sensors: np.ndarray) -> dict:
    n_T, sensors = len(T), np.asarray(sensors, dtype=int)
    index = np.full(len(drift.P), -1)
    index[T] = np.arange(n_T)
    s = index[sensors]
    dark = np.ones(n_T, dtype=bool)
    dark[s] = False
    d = np.flatnonzero(dark)
    D, N0 = T[d], drift.N0

    A = N0[np.ix_(d, s)]
    N0_SD = N0[np.ix_(s, d)]
    KinvB = np.linalg.solve(N0[np.ix_(s, s)], N0_SD) if len(s) and len(d) else np.zeros((len(s), len(d)))
    diag = N0[d, d] - np.einsum("ij,ji->i", A, KinvB)
    colsum = drift.colsum[d] - N0_SD.sum(axis=0) - A.sum(axis=0) @ KinvB
    e = drift.P[np.ix_(D, sensors)] @ c[sensors]
    nz = np.flatnonzero(e)
    W = drift.rowsum[d] - A.sum(axis=1) + N0[np.ix_(d, d[nz])] @ e[nz] - A @ (KinvB @ (1.0 + e))
    H = colsum / diag
    return dict(D=D, diag=diag, colsum=colsum, W=W, H=H, catch_gain=H * (W - c[D]) / n_T,
                J=float((W.sum() + c[sensors].sum()) / n_T))


def solve_features(cache: DriftCache, sensors: np.ndarray) -> np.ndarray:
    n_T = len(cache.T)
    out = np.zeros((len(cache.goal), SOLVE_FEATURES * len(SOLVE_DRIFTS)))
    for k, name in enumerate(SOLVE_DRIFTS):
        drift = cache.solve[name]
        if drift is None:
            continue
        q = solve_drift_quantities(drift, cache.T, cache.v_star, sensors)
        D, cols = q["D"], slice(SOLVE_FEATURES * k, SOLVE_FEATURES * (k + 1))
        out[D, cols] = np.stack([
            np.log1p(np.maximum(q["colsum"], 0.0) / n_T),
            np.clip(q["H"] / n_T, 0.0, 1.0),
            np.log1p(np.maximum(q["W"] - cache.v_star[D], 0.0)),
            np.log1p(np.maximum(q["catch_gain"], 0.0) / cache.c_full),
            np.full(len(D), np.log(max(q["J"] / cache.c_full, 1.0))),
        ], axis=1)
    return out


def static_features(transitions: np.ndarray, goal: np.ndarray, succ: np.ndarray) -> np.ndarray:
    n_actions, n = succ.shape
    linked = transitions.max(axis=0) > 0.0
    np.fill_diagonal(linked, False)
    linked |= linked.T
    degree = linked.sum(axis=1)

    depth = np.zeros(n)
    for tip in np.flatnonzero(degree == 1):
        path, prev, cur = [tip], -1, tip
        while True:
            nxt = next(t for t in np.flatnonzero(linked[cur]) if t != prev)
            if degree[nxt] != 2:
                break
            path.append(nxt)
            prev, cur = cur, nxt
        if degree[nxt] >= 3:
            depth[path] = np.maximum(depth[path], np.arange(len(path), 0, -1))

    moving = succ != np.arange(n)
    dist = np.where(goal, 0.0, np.inf)
    frontier = goal.copy()
    while frontier.any():
        reached = np.isinf(dist) & (frontier[succ] & moving).any(axis=0)
        dist[reached] = dist[frontier].max() + 1.0
        frontier = reached

    g = np.full((n_actions, n), np.inf)
    run = np.zeros((n_actions, n))
    turns, next_turn = np.zeros(n), np.zeros(n)
    actions = np.arange(n_actions)
    for v in sorted(np.flatnonzero(np.isfinite(dist) & ~goal), key=lambda v: (dist[v], v)):
        for a in actions:
            w = succ[a, v]
            if w == v or dist[w] != dist[v] - 1.0:
                continue
            if goal[w]:
                g[a, v], run[a, v] = 0.0, 1.0
                continue
            cost = g[:, w] + (actions != a)
            b = min(actions, key=lambda b: (cost[b], b != a, b))
            g[a, v] = cost[b]
            run[a, v] = 1.0 + run[a, w] if b == a else 1.0
        best = int(np.argmin(g[:, v]))
        turns[v], next_turn[v] = g[best, v], run[best, v]

    return np.stack([np.log1p(turns), np.log1p(next_turn), (degree == 1).astype(float), np.log1p(depth),
                     degree.astype(float)], axis=1)
