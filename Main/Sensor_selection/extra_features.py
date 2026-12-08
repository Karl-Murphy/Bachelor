from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import torch


@dataclass
class StaticContext:
    mdp: dict
    T: np.ndarray
    P: np.ndarray
    goals: list[int]
    spd: np.ndarray
    hops: np.ndarray
    v_star: np.ndarray


@dataclass
class DynamicContext:
    x: torch.Tensor
    hops: torch.Tensor
    transitions: torch.Tensor
    sensors: list[int]
    goal: torch.Tensor
    sensor: torch.Tensor


@dataclass(frozen=True)
class ExtraFeature:
    fn: Callable
    width: int = 1
    static: bool = True
    doc: str = ""


def route_load(ctx: StaticContext) -> np.ndarray:
    n = len(ctx.spd)
    nongoal = np.ones(n, dtype=bool)
    nongoal[ctx.goals] = False
    sources = np.flatnonzero(nongoal & np.isfinite(ctx.spd))
    if not len(sources):
        return np.zeros(n)
    via = ctx.hops[sources] + ctx.spd[None, :]
    on_route = np.isfinite(via) & (np.abs(via - ctx.spd[sources, None]) < 1e-9)
    return on_route.sum(axis=0) / len(sources)


def closeness_log(ctx: StaticContext) -> np.ndarray:
    h = ctx.hops.copy()
    np.fill_diagonal(h, np.inf)
    finite = np.isfinite(h)
    count = finite.sum(axis=1)
    total = np.where(finite, h, 0.0).sum(axis=1)
    return np.log1p(np.divide(total, count, out=np.zeros(len(h)), where=count > 0))


MAX_ACTIONS = 8


def optimal_signature(T: np.ndarray, v_star: np.ndarray, goals, rel_tol: float = 1e-6) -> np.ndarray:
    stuck = ~np.isfinite(v_star)
    q = 1.0 + np.einsum("asx,x->sa", T, np.where(stuck, 0.0, v_star))
    q[np.einsum("asx,x->sa", T, stuck.astype(float)) > 0] = np.inf
    best = q.min(axis=1, keepdims=True)
    sig = q <= best + rel_tol * np.maximum(1.0, np.abs(best))
    sig[stuck] = True
    sig[list(goals)] = False
    return sig


def optimal_action(ctx: StaticContext) -> np.ndarray:
    sig = optimal_signature(ctx.T, ctx.v_star, ctx.goals)
    if sig.shape[1] > MAX_ACTIONS:
        raise ValueError(f"optimal_action has {MAX_ACTIONS} columns, the map {sig.shape[1]} actions")
    out = np.zeros((len(sig), MAX_ACTIONS))
    out[:, :sig.shape[1]] = sig
    return out


def atomic_group(ctx: StaticContext) -> np.ndarray:
    sig = optimal_signature(ctx.T, ctx.v_star, ctx.goals)
    n = len(sig)
    nongoal = np.ones(n, dtype=bool)
    nongoal[ctx.goals] = False
    out = np.zeros((n, 2))
    if not nongoal.any():
        return out
    s = sig[nongoal].astype(float)
    same = (sig[nongoal][:, None, :] == sig[nongoal][None, :, :]).all(axis=2)
    weak = (s @ s.T) > 0
    out[nongoal, 0] = same.mean(axis=1)
    out[nongoal, 1] = weak.mean(axis=1)
    return out


def _capped(hops: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(hops)
    cap = (hops[finite].max() + 1) if finite.any() else torch.tensor(1.0, dtype=hops.dtype)
    return torch.where(finite, hops, cap)


def coverage_gain(ctx: DynamicContext) -> torch.Tensor:
    hops = _capped(ctx.hops.double())
    free = ~ctx.goal & ~ctx.sensor
    if ctx.sensors:
        d = hops[:, ctx.sensors].min(dim=1).values
    else:
        d = torch.full((len(hops),), float(hops.max()), dtype=hops.dtype)
    d_free = d[free]
    total = d_free.sum()
    if not free.any() or total <= 0:
        return torch.zeros(len(hops))
    gain = (d_free[:, None] - hops[free]).clamp(min=0).sum(dim=0) / total
    return torch.where(free, gain, torch.zeros(())).float()


def dist_from_sensor_log(ctx: DynamicContext) -> torch.Tensor:
    out = torch.full((len(ctx.hops),), -1.0)
    if ctx.sensors:
        d = ctx.hops[ctx.sensors].min(dim=0).values
        reach = torch.isfinite(d)
        out[reach] = torch.log1p(d[reach]).float()
    return out


EXTRA_FEATURES: dict[str, ExtraFeature] = {
    "route_load": ExtraFeature(route_load, doc="fraction of states with s on a shortest route home"),
    "closeness_log": ExtraFeature(closeness_log, doc="log(1 + mean moves from s to the other states)"),
    "optimal_action": ExtraFeature(optimal_action, width=MAX_ACTIONS,
                                   doc="per action: 1 if it is optimal in s under full observability"),
    "atomic_group": ExtraFeature(atomic_group, width=2,
                                 doc="fraction of states with s's optimal signature; fraction sharing an optimal action"),
    "coverage_gain": ExtraFeature(coverage_gain, static=False,
                                  doc="fraction of the distance to the nearest sensor a sensor on s removes"),
    "dist_from_sensor_log": ExtraFeature(dist_from_sensor_log, static=False,
                                         doc="log(1 + moves from the nearest sensor to s)"),
}


def check(names: Iterable[str]) -> tuple[str, ...]:
    names = tuple(names)
    unknown = [name for name in names if name not in EXTRA_FEATURES]
    if unknown:
        raise ValueError(f"Unknown extra features {unknown}; the candidates are {list(EXTRA_FEATURES)}")
    if len(set(names)) != len(names):
        raise ValueError(f"Extra features named twice: {names}")
    return names


def extra_width(names: Iterable[str]) -> int:
    return sum(EXTRA_FEATURES[name].width for name in check(names))


def extra_columns(names: Iterable[str], first: int) -> dict[str, tuple[int, ...]]:
    columns = {}
    for name in check(names):
        width = EXTRA_FEATURES[name].width
        columns[name] = tuple(range(first, first + width))
        first += width
    return columns


def _as_columns(values, n: int, width: int, name: str):
    values = values.reshape(n, -1) if values.ndim == 1 else values
    if values.shape != (n, width):
        raise ValueError(f"Extra feature {name} gave shape {tuple(values.shape)}, not ({n}, {width})")
    return values


def static_block(names: Iterable[str], ctx: StaticContext) -> np.ndarray:
    names = check(names)
    n = len(ctx.P)
    block = np.zeros((n, extra_width(names)))
    col = 0
    for name in names:
        feature = EXTRA_FEATURES[name]
        if feature.static:
            block[:, col:col + feature.width] = _as_columns(np.asarray(feature.fn(ctx), dtype=float), n,
                                                            feature.width, name)
        col += feature.width
    return block


def fill_dynamic(names: Iterable[str], block: torch.Tensor, ctx: DynamicContext) -> None:
    col = 0
    n = len(block)
    for name in check(names):
        feature = EXTRA_FEATURES[name]
        if not feature.static:
            block[:, col:col + feature.width] = _as_columns(feature.fn(ctx), n, feature.width, name).to(block.dtype)
        col += feature.width
