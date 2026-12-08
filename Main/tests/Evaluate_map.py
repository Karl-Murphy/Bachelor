from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[1]))

from Main.Train.Train import (FrozenNet, InputBuilder, Instance, Oracle, TrainConfig, RESULTS, find,
                              parse_instance, resolve, saved_config)
from Main.Sensor_selection import load_model


@dataclass
class Candidate:
    sensors: tuple[int, ...]
    cost: float
    r: float
    runs: int
    change: str


def find_checkpoint(path: Path | None = None) -> Path:
    if path:
        return find(path)
    checkpoints = sorted((*RESULTS.rglob("best.pt"), *RESULTS.rglob("iter_*.pt")), key=lambda p: p.stat().st_mtime)
    if not checkpoints:
        raise SystemExit("No checkpoint under Results; train one with Train.py or pass --checkpoint")
    return checkpoints[-1]


def load_checkpoint(checkpoint: Path) -> tuple[FrozenNet, TrainConfig]:
    model, arch = load_model(checkpoint)
    cfg = saved_config(torch.load(checkpoint, map_location="cpu", weights_only=True).get("train_config", {}))
    return FrozenNet(model, InputBuilder(arch, cfg.expander_seed)), cfg


def checkpoint_oracle(cfg: TrainConfig, workers: int | None = None, cache: Path | None = None) -> Oracle:
    if cache is None and cfg.oracle_cache_path:
        cache = resolve(cfg.oracle_cache_path)
    return Oracle(cache, cfg.oracle_workers if workers is None else workers, cfg.oracle_train)


def pick_probabilities(q: np.ndarray, temperature: float) -> np.ndarray:
    if not temperature > 0:
        raise ValueError(f"The temperature must be positive, not {temperature}")
    z = q / temperature
    p = np.exp(z - z[np.isfinite(z)].max())
    return p / p.sum()


def greedy_path_scores(frozen: FrozenNet, inst: Instance, B: int) -> list[np.ndarray]:
    S, scores = frozenset(), []
    for _ in range(B):
        q = frozen.scores(inst, [S], B)[0]
        scores.append(q)
        S = S | {int(np.argmax(q))}
    return scores


def auto_temperature(frozen: FrozenNet, inst: Instance, B: int, greedy_prob: float,
                     max_temperature: float = 1.0) -> float:
    scores = greedy_path_scores(frozen, inst, B)

    def p_greedy(log_t: float) -> float:
        return math.prod(float(pick_probabilities(q, math.exp(log_t)).max()) for q in scores)

    lo, hi = math.log(1e-6), math.log(max_temperature)
    if p_greedy(hi) >= greedy_prob:
        return max_temperature
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_greedy(mid) >= greedy_prob else (lo, mid)
    return math.exp(lo)


def choose_temperature(frozen: FrozenNet, inst: Instance, B: int, runs: int, temperature: float | None = None,
                       greedy_prob: float | None = None) -> float:
    if temperature:
        return temperature
    return auto_temperature(frozen, inst, B, 0.05 / runs if greedy_prob is None else greedy_prob)


def temperature_report(frozen: FrozenNet, inst: Instance, B: int, temperature: float) -> str:
    probs = [float(pick_probabilities(q, temperature).max()) for q in greedy_path_scores(frozen, inst, B)]
    return (f"T = {temperature:.4g}; p of the greedy choice at each step: {', '.join(f'{p:.2f}' for p in probs)}; "
            f"p of an entirely greedy run: {math.prod(probs):.3g}")


def sampled_runs(frozen: FrozenNet, inst: Instance, B: int, runs: int, temperature: float,
                 rng: np.random.Generator) -> list[tuple[frozenset[int], str]]:
    if not 1 <= B <= len(inst.nongoal_nodes):
        raise ValueError(f"Cannot place {B} sensors on {inst.name}, which has {len(inst.nongoal_nodes)} "
                         f"non-goal states")
    sets = [frozenset()] * (runs + 1)
    changes: list[list[str]] = [[] for _ in sets]
    for t in range(B):
        chosen = []
        for i, q in enumerate(frozen.scores(inst, sets, B)):
            order = np.argsort(-q, kind="stable")
            rank = 0
            if i:
                rank = int(np.flatnonzero(order == rng.choice(len(q), p=pick_probabilities(q, temperature)))[0])
            if rank:
                changes[i].append(f"step {t + 1}: #{rank + 1}")
            chosen.append(sets[i] | {int(order[rank])})
        sets = chosen
    return [(S, ", ".join(change) or "greedy") for S, change in zip(sets, changes)]


def rank_placements(frozen: FrozenNet, inst: Instance, B: int, oracle: Oracle, runs: int = 100,
                    temperature: float = 1.0, seed: int = 0) -> list[Candidate]:
    found: dict[frozenset[int], list[str]] = {}
    for S, change in sampled_runs(frozen, inst, B, runs, temperature, np.random.default_rng(seed)):
        found.setdefault(S, []).append(change)
    c_full = oracle.c_full(inst)
    candidates = [Candidate(tuple(sorted(S)), c_full / r if r > 0 else math.inf, r, len(changes), changes[0])
                  for (S, changes), r in zip(found.items(), oracle.rewards(inst, list(found)))]
    return sorted(candidates, key=lambda c: (c.cost, c.sensors))


def format_table(rows: list[list[str]], left: Iterable[int] = (0,)) -> str:
    left = set(left)
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(w) if i in left else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths)))
                     for row in rows)


def table(candidates: list[Candidate]) -> str:
    rows = [["#", "C(S)", "r", "runs", "found by", "sensors"]]
    rows += [[str(i + 1), f"{c.cost:.4f}", f"{c.r:.4f}", str(c.runs), c.change, " ".join(map(str, c.sensors))]
             for i, c in enumerate(candidates)]
    return format_table(rows, left=(4, 5))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate placements sampled from a network on one map.")
    parser.add_argument("map", help="the map, as Train.parse_instance reads it, e.g. maze6:random@1 or line15:center")
    parser.add_argument("--budget", type=int, default=3, help="number of sensors B")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="checkpoint from Train.py (default: the newest best.pt or iter_*.pt under Results)")
    parser.add_argument("--runs", type=int, default=100, help="sampled runs besides the greedy one")
    parser.add_argument("--temperature", type=float, default=None,
                        help="every step draws a state from softmax(scores / T): 1 the network's own "
                             "distribution, lower closer to greedy, higher more exploration "
                             "(default: 1, lowered as far as --greedy-prob needs)")
    parser.add_argument("--greedy-prob", type=float, default=None,
                        help="the default T keeps the probability of an entirely greedy run at least this "
                             "(default 0.05 / runs)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the draws")
    parser.add_argument("--workers", type=int, default=None, help="oracle processes (default: the training's)")
    args = parser.parse_args()

    checkpoint = find_checkpoint(args.checkpoint)
    frozen, cfg = load_checkpoint(checkpoint)
    inst = parse_instance(args.map)
    temperature = choose_temperature(frozen, inst, args.budget, args.runs, args.temperature, args.greedy_prob)
    print(f"{inst.name}: {args.runs} sampled runs of {checkpoint} with B = {args.budget}")
    print(temperature_report(frozen, inst, args.budget, temperature))
    with checkpoint_oracle(cfg, args.workers) as oracle:
        candidates = rank_placements(frozen, inst, args.budget, oracle, args.runs, temperature, args.seed)
        c_full = oracle.c_full(inst)

    print(table(candidates))
    greedy = next(i for i, c in enumerate(candidates) if c.change == "greedy")
    print(f"\n{len(candidates)} distinct placements; the greedy one is #{greedy + 1}. "
          f"C_full = {c_full:.4f}; oracle: {oracle.calls} runs, {oracle.hits} cache hits, {oracle.seconds:.1f}s")


if __name__ == "__main__":
    main()
