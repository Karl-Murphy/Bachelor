from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Main.tests.Evaluate_map import checkpoint_oracle, find_checkpoint, format_table, load_checkpoint
from Main.Train.Train import FrozenNet, Instance, Oracle, complete_batched, parse_instance, run_walks


@dataclass
class RolloutScore:
    step: int
    rank: int
    state: int
    sensors: tuple[int, ...]
    cost: float
    r: float
    chosen: bool = False
    repeat: bool = False


def candidate_counts(k: int, B: int, n_free: int) -> list[int]:
    if not 1 <= B <= n_free:
        raise ValueError(f"Cannot place {B} sensors on {n_free} non-goal states")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    room = [n_free - t - (t > 0) for t in range(B)]
    m = k // B
    while m < room[0] and sum(min(m + 1, n) for n in room) <= k:
        m += 1
    counts = [min(m, n) for n in room]
    left = k - sum(counts)
    for t in reversed(range(B)):
        if left and counts[t] < room[t]:
            counts[t] += 1
            left -= 1
    return counts


def rollout_walk(frozen: FrozenNet, inst: Instance, B: int, k: int, c_full: float):
    S, scores, seen, owed = frozenset(), [], {}, 0
    for step, count in enumerate(candidate_counts(k, B, len(inst.nongoal_nodes)), start=1):
        q = frozen.scores(inst, [S], B)[0]
        ranked = sorted((v for v in inst.nongoal_nodes if v not in S), key=lambda v: (-q[v], v))
        owed += count
        if not owed:
            S = S | {ranked[0]}
            continue
        tried, done = [], 0
        while owed and done < len(ranked):
            batch = ranked[done:done + owed]
            done += len(batch)
            finals = complete_batched(frozen, inst, [S | {v} for v in batch], B)
            unseen = dict.fromkeys(final for final in finals if final not in seen)
            seen.update(zip(unseen, (yield list(unseen))))
            owed -= len(unseen)
            for v, final in zip(batch, finals):
                r = seen[final]
                tried.append(RolloutScore(step, len(tried) + 1, int(v), tuple(sorted(final)),
                                          c_full / r if r > 0 else math.inf, r, repeat=final not in unseen))
                unseen.pop(final, None)
        best = tried[int(np.argmax([s.r for s in tried]))]
        best.chosen = True
        S = S | {best.state}
        scores += tried
    return S, scores


def rollout_select(frozen: FrozenNet, inst: Instance, B: int, k: int,
                   oracle: Oracle) -> tuple[frozenset[int], list[RolloutScore]]:
    return run_walks([rollout_walk(frozen, inst, B, k, oracle.c_full(inst))], [inst], oracle)[0]


def table(scores: list[RolloutScore]) -> str:
    rows = [["step", "#", "state", "C(S)", "r", "chosen", "repeat", "sensors"]]
    rows += [[str(s.step), str(s.rank), str(s.state), f"{s.cost:.4f}", f"{s.r:.4f}", "*" if s.chosen else "",
              "*" if s.repeat else "", " ".join(map(str, s.sensors))] for s in scores]
    return format_table(rows, left=(5, 6, 7))


def main() -> None:
    parser = argparse.ArgumentParser(description="Place sensors by rollout with a network and k oracle tests.")
    parser.add_argument("map", help="the map, as Train.parse_instance reads it, e.g. maze6:random@1 or line15:center")
    parser.add_argument("--budget", type=int, default=3, help="number of sensors B")
    parser.add_argument("-k", type=int, required=True, help="distinct placements to score over all the steps")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="checkpoint from Train.py (default: the newest best.pt or iter_*.pt under Results)")
    parser.add_argument("--workers", type=int, default=None, help="oracle processes (default: the training's)")
    args = parser.parse_args()

    checkpoint = find_checkpoint(args.checkpoint)
    frozen, cfg = load_checkpoint(checkpoint)
    inst = parse_instance(args.map)
    counts = candidate_counts(args.k, args.budget, len(inst.nongoal_nodes))
    print(f"{inst.name}: B = {args.budget}, k = {args.k} with {checkpoint}")
    print(f"new placements per step: {', '.join(map(str, counts))}")
    with checkpoint_oracle(cfg, args.workers) as oracle:
        S, scores = rollout_select(frozen, inst, args.budget, args.k, oracle)
        c_full = oracle.c_full(inst)

    print(table(scores))
    final = next(s for s in reversed(scores) if s.chosen)
    print(f"\nsensors {' '.join(map(str, sorted(S)))}: C(S) = {final.cost:.4f}, r = {final.r:.4f}. "
          f"{len({s.sensors for s in scores})} distinct placements of k = {args.k}, "
          f"{sum(s.repeat for s in scores)} repeats; C_full = {c_full:.4f}; oracle: {oracle.calls} runs, {oracle.hits} cache hits, {oracle.seconds:.1f}s")


if __name__ == "__main__":
    main()
