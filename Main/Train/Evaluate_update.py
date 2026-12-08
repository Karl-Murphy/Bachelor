from __future__ import annotations

import itertools
import math
import time
from collections import deque
from typing import Iterable

import numpy as np
import torch

from Main.Sensor_selection.rollout_selection import RolloutScore, rollout_walk
from Main.Train.Train import FrozenNet, InputBuilder, Instance, Oracle, Sample, greedy_rewards, mean_by_n, run_walks


def buffer_problems(buffer: Iterable[list[Sample]], n: int, rng: np.random.Generator) -> list[tuple[Instance, int]]:
    found = {(sample.inst.id, sample.B): (sample.inst, sample.B) for chunk in buffer for sample in chunk}
    problems = list(found.values())
    return [problems[i] for i in rng.permutation(len(problems))[:n]]


def reward_stats(name: str, r: np.ndarray, n_states: np.ndarray) -> dict:
    se = float(r.std(ddof=1) / math.sqrt(len(r))) if len(r) > 1 else None
    return {name: float(r.mean()), f"{name}_se": se, f"{name}_by_n": mean_by_n(r, n_states)}


def rank_stats(walks: list[list[RolloutScore]]) -> dict:
    ranks = []
    for scores in walks:
        for _, step in itertools.groupby(scores, key=lambda score: score.step):
            step = list(step)
            if len(step) > 1:
                ranks.append(next(score.rank for score in step if score.chosen))
    if not ranks:
        return dict(top1_share=None, winner_rank=None)
    return dict(top1_share=float(np.mean(np.array(ranks) == 1)), winner_rank=float(np.mean(ranks)))


def evaluate_problems(net: FrozenNet, problems: list[tuple[Instance, int]], k: int | None, oracle: Oracle) -> dict:
    maps = [inst for inst, _ in problems]
    n_states = np.array([inst.n_states for inst in maps])
    results = dict(maps=len(problems), **reward_stats("greedy_r", greedy_rewards(net, problems, oracle), n_states))
    if k:
        walks = [rollout_walk(net, inst, B, k, oracle.c_full(inst)) for inst, B in problems]
        scores = [scores for _, scores in run_walks(walks, maps, oracle)]
        top = np.array([max(score.r for score in row) for row in scores])
        results.update(reward_stats("top_r", top, n_states), k=k, **rank_stats(scores))
    return results


def evaluate_update(model, inputs: InputBuilder, buffer: deque[list[Sample]],
                    test_problems: list[tuple[Instance, int]], k: int | None, oracle: Oracle,
                    device: str | torch.device, rng: np.random.Generator) -> dict:
    start, before = time.perf_counter(), oracle.counters()["calls"]
    net = FrozenNet(model, inputs, device)
    train_problems = buffer_problems(buffer, len(test_problems), rng)
    return dict(eval_train=evaluate_problems(net, train_problems, k, oracle),
                eval_test=evaluate_problems(net, test_problems, k, oracle),
                eval_oracle_calls=oracle.counters()["calls"] - before, eval_seconds=time.perf_counter() - start)
