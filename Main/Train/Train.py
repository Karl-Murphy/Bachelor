from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import multiprocessing
import os
import queue
import re
import sqlite3
import sys
import time
import warnings
from collections import deque
from contextlib import nullcontext
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Main.Finite_state_controller import MDP, evaluate_placement, optimal_costs, train_options
from Main.Finite_state_controller import train as train_controller
from Main.maps.MDP_Generator import DELAUNAY_ACTIONS, Generator, delaunay_points
from Main.Sensor_selection import (Exphormer, ExphormerConfig, Graph, collate, mdp_to_graph, prepare_graph,
                                   save_model, with_sensors)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_CONFIG = REPO / "configs" / "config.yaml"
RESULTS = REPO / "Results"
TOPOLOGIES = ("line", "grid", "maze", "cube", "delaunay")
TOPOLOGY_ACTIONS = {"line": 2, "grid": 4, "maze": 4, "cube": 6, "delaunay": DELAUNAY_ACTIONS}
REWARD_TOLERANCE = 1e-6
MAP_SEEDS = 2**63
TRAIN_STAT = "Train_stat.jsonl"
TEST_STAT = "Test_stat.jsonl"
COMMIT_SECONDS = 30.0
MAX_IN_FLIGHT = 10_000
CONTROLLER_DEFAULTS = {name: p.default for name, p in inspect.signature(train_controller).parameters.items()
                       if p.default is not inspect.Parameter.empty}


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else HERE / path


def find(path: str | Path) -> Path:
    path = Path(path)
    return path if path.exists() else resolve(path)


def new_folder(path: Path) -> Path:
    candidate, i = path, 1
    while True:
        try:
            candidate.mkdir(parents=True)
            return candidate
        except FileExistsError:
            i += 1
            candidate = path.with_name(f"{path.name}_{i}")


def available_cpus() -> int:
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


@dataclass
class TrainConfig:
    k: int = 16
    m: int = 4
    eval_all_threshold: int = 24
    beta: float = 0.3
    tau: float = 0.5
    std_min: float = 1e-6
    episodes_per_iter: int = 64
    train_epochs: int = 4
    batch_size: int = 32
    lr: float = 3e-4
    lr_target: float | None = None
    lr_drop_start: float = 0.9
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    buffer_iters: int = 2
    iterations: int = 50
    oracle_workers: int | None = None
    oracle_cache_path: str | None = "cache/oracle.sqlite"
    test_cache_path: str | None = "cache/test_oracle.sqlite"
    oracle_train: dict = field(default_factory=dict)
    seed: int | None = 0
    instances: dict = field(default_factory=lambda: {
        "sizes": list(range(1, 11)),
        "size_weights": [0.1, 0.125, 0.15, 0.175, 0.2, 0.2, 0.175, 0.15, 0.125, 0.1],
        "goal": ["random"],
        "wall_prob": {"mean": 0.45, "std": 0.175, "min": 0.0, "max": 0.9},
        "budget_exponent": {"mean": 0.5, "std": 0.1},
    })
    model: dict = field(default_factory=dict)
    expander_seed: int | None = 0
    out_dir: str = "../../Results/rollout"
    test_seed: int = 0
    eval_every: int = 0
    eval_maps: int = 100
    eval_k: int = 25
    final_eval_maps: int = 1000
    final_eval_k: int = 100

    def __post_init__(self):
        self.oracle_train = dict(self.oracle_train or {})
        self.instances = dict(self.instances or {})
        self.model = dict(self.model or {})
        if self.seed is None or str(self.seed).lower() == "none":
            self.seed = int(np.random.default_rng().integers(2**32))
        if self.expander_seed is None or str(self.expander_seed).lower() == "none":
            self.expander_seed = self.seed
        if not 0.0 <= self.lr_drop_start <= 1.0:
            raise ValueError(f"lr_drop_start must lie in [0, 1], got {self.lr_drop_start}")
        if self.lr_target is not None and self.lr_target < 0:
            raise ValueError(f"lr_target must be 0 or more, got {self.lr_target}")
        if self.eval_every < 0:
            raise ValueError(f"eval_every must be 0 or more, got {self.eval_every}")
        for name in ("eval_maps", "eval_k", "final_eval_maps", "final_eval_k"):
            if self.eval_every and getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        unknown = set(self.model) - {f.name for f in fields(ExphormerConfig)}
        if unknown:
            raise ValueError(f"Unknown model fields: {sorted(unknown)} (see Sensor_selection.ExphormerConfig)")
        self.model.setdefault("drift_train", dict(self.oracle_train))
        if self.model.get("pure_actions") is None:
            self.model["pure_actions"] = map_actions(self.instances)
        unknown = set(self.oracle_train) - set(CONTROLLER_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown oracle_train fields: {sorted(unknown)} (see Finite_state_controller.train)")


def map_actions(instances: dict) -> int:
    topology = instances.get("topology") or "maze"
    if topology not in TOPOLOGY_ACTIONS:
        raise ValueError(f"Unknown instances.topology {topology!r}, expected one of {list(TOPOLOGY_ACTIONS)}")
    return TOPOLOGY_ACTIONS[topology]


def lr_schedule(cfg: TrainConfig, iteration: int) -> float:
    after = min(round(cfg.iterations * cfg.lr_drop_start), cfg.iterations - (cfg.lr_drop_start < 1))
    if cfg.lr_target is None or iteration <= after:
        return cfg.lr
    return cfg.lr + (cfg.lr_target - cfg.lr) * (iteration - after) / (cfg.iterations - after)


def read_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> dict:
    values = {}
    if path is not None:
        text = Path(path).read_text()
        if Path(path).suffix in (".yaml", ".yml"):
            import yaml
            values = yaml.load(text, Loader=_yaml_loader()) or {}
        else:
            values = json.loads(text)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Overrides look like name=value, got {item!r}")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        *sections, name = key.strip().split(".")
        target = values
        for section in sections:
            if not isinstance(target.get(section), dict):
                target[section] = {}
            target = target[section]
        target[name] = value
    unknown = set(values) - {f.name for f in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"Unknown config fields: {sorted(unknown)}")
    return values


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> TrainConfig:
    return TrainConfig(**read_config(path, overrides))


def saved_config(values: dict) -> TrainConfig:
    values = {key: value for key, value in values.items() if key in {f.name for f in fields(TrainConfig)}}
    model = {key: value for key, value in (values.get("model") or {}).items()
             if key in {f.name for f in fields(ExphormerConfig)}}
    if model.get("drift_train") is not None:
        model["drift_train"] = train_options(model["drift_train"])
    return TrainConfig(**{**values, "model": model, "oracle_train": train_options(values.get("oracle_train"))})


def unset_parameters(values: dict) -> list[str]:
    sections = {"model": [f.name for f in fields(ExphormerConfig)], "oracle_train": list(CONTROLLER_DEFAULTS)}
    unset = []
    for f in fields(TrainConfig):
        if f.name not in values:
            unset.append(f"{f.name} (all)" if f.name in sections else f.name)
        elif f.name in sections:
            given = values[f.name] or {}
            unset += [f"{f.name}.{name}" for name in sections[f.name] if name not in given]
    return unset


def _yaml_loader():
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_implicit_resolver("tag:yaml.org,2002:float",
                                 re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
                                 list("-+0123456789."))
    return Loader


def map_id(mdp: dict) -> str:
    canonical = json.dumps(dict(
        n_states=int(mdp["n_states"]),
        n_actions=int(mdp["n_actions"]),
        goals=sorted(int(s) for s in mdp["terminal_states"]),
        starts=sorted(int(s) for s in mdp["initial_states"]),
        transitions=[[int(s), int(a), [int(t) for t in successors], [float(p) for p in probs]]
                     for (s, a), (successors, probs) in sorted(mdp["transitions"].items())],
    ))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


@dataclass(eq=False)
class Instance:
    mdp: dict
    name: str
    topology: str
    width: int | None = None
    height: int | None = None
    depth: int | None = None
    id: str = field(init=False)
    goals: list[int] = field(init=False)
    nongoal_nodes: list[int] = field(init=False)

    def __post_init__(self):
        self.id = map_id(self.mdp)
        self.goals = sorted(int(s) for s in self.mdp["terminal_states"])
        self.nongoal_nodes = [s for s in range(self.mdp["n_states"]) if s not in self.goals]

    @property
    def n_states(self) -> int:
        return self.mdp["n_states"]

    def walls(self) -> list[tuple[int, int]] | None:
        if self.topology not in ("grid", "maze", "cube") or self.width is None:
            return None
        w, h, t = self.width, self.height, self.mdp["transitions"]
        if self.topology == "cube":
            layer = w * h
            n = layer * self.depth
            kinds = (([(s, s + 1) for s in range(n) if s % w < w - 1], 1),
                     ([(s, s + w) for s in range(n) if (s % layer) // w < h - 1], 3),
                     ([(s, s + layer) for s in range(n - layer)], 5))
            return sorted((a, b) for edges, action in kinds for a, b in edges if b not in t[a, action][0])
        right = [(s, s + 1) for s in range(w * h) if s % w < w - 1]
        down = [(s, s + w) for s in range(w * (h - 1))]
        return sorted([(a, b) for a, b in right if b not in t[a, 1][0]] + [(a, b) for a, b in down if b not in t[a, 3][0]])


def center_state(topology: str, size: int, height: int | None = None, depth: int | None = None,
                 seed: int = 0) -> int:
    if topology == "line":
        return size // 2
    if topology == "delaunay":
        return int(np.argmin(((delaunay_points(size, seed) - 0.5) ** 2).sum(axis=1)))
    height = height or size
    middle = (height // 2) * size + size // 2
    return middle + ((depth or size) // 2) * size * height if topology == "cube" else middle


def action_prob_spec(action_prob: dict | None) -> dict | None:
    if not action_prob:
        return None
    unknown = set(action_prob) - {"mean", "std", "alpha"}
    if unknown or "mean" not in action_prob or "std" not in action_prob:
        raise ValueError(f"action_prob takes mean, std and optionally alpha, got {dict(action_prob)}")
    return dict(mean=float(action_prob["mean"]), std=float(action_prob["std"]),
                alpha=float(action_prob.get("alpha", 1.0)))


def make_instance(topology: str, size: int, goal: int | str = "random", seed: int = 0,
                  wall_prob: float = 0.5, height: int | None = None, action_prob: dict | None = None,
                  depth: int | None = None) -> Instance:
    height = height or size
    action_prob = action_prob_spec(action_prob)
    if depth is not None and topology != "cube":
        raise ValueError(f"Only a cube has a depth, not a {topology}")
    if topology in ("line", "delaunay"):
        if height != size:
            raise ValueError(f"A {topology} map has no height")
    if topology == "line":
        mdp = Generator(size, 1, 2, "line", seed=seed, action_prob=action_prob)
    elif topology == "delaunay":
        mdp = Generator(size, 1, DELAUNAY_ACTIONS, "delaunay", seed=seed, wall_prob=wall_prob,
                        action_prob=action_prob)
    elif topology in ("grid", "maze"):
        mdp = Generator(size * height, 1, 4, topology, seed=seed, wall_prob=wall_prob, width=size,
                        action_prob=action_prob)
    elif topology == "cube":
        depth = depth or size
        mdp = Generator(size * height * depth, 1, 6, "cube", seed=seed, wall_prob=wall_prob, width=size,
                        action_prob=action_prob, height=height)
    else:
        raise ValueError(f"Unknown topology {topology!r}, expected one of {TOPOLOGIES}")
    if topology == "cube":
        shape = f"cube{size}" + (f"x{height}x{depth}" if not size == height == depth else "")
    else:
        shape = f"{topology}{size}" + (f"x{height}" if height != size else "")
    if goal == "center":
        goal = center_state(topology, size, height, depth, seed)
    if goal != "random":
        goal = int(goal)
        if not 0 <= goal < mdp["n_states"]:
            raise ValueError(f"Goal {goal} is not a state of {shape}")
        mdp = {**mdp, "terminal_states": frozenset({goal}),
               "initial_states": np.setdiff1d(np.arange(mdp["n_states"]), [goal])}
    (goal,) = mdp["terminal_states"]
    name = f"{shape}:{goal}"
    walled = topology in ("maze", "cube", "delaunay")
    if walled or action_prob:
        name += f"@{seed}"
    if walled and wall_prob != 0.5:
        name += f"~{wall_prob!r}"
    if action_prob:
        name += f"p{action_prob['mean']!r}s{action_prob['std']!r}a{action_prob['alpha']!r}"
    if topology == "delaunay":
        return Instance(mdp, name, topology)
    return Instance(mdp, name, topology, size, 1 if topology == "line" else height, depth)


_NUMBER = r"[0-9.eE+-]+"
INSTANCE_NAME = re.compile(rf"(?P<topology>line|grid|maze|cube|delaunay)(?P<size>\d+)(?:x(?P<height>\d+))?(?:x(?P<depth>\d+))?"
                           rf"(?::(?P<goal>center|random|\d+))?(?:@(?P<seed>\d+))?(?:~(?P<walls>{_NUMBER}))?"
                           rf"(?:p(?P<p_mean>{_NUMBER})s(?P<p_std>{_NUMBER})a(?P<p_alpha>{_NUMBER}))?")


def parse_instance(name: str, wall_prob: float = 0.5) -> Instance:
    match = INSTANCE_NAME.fullmatch(name.strip())
    if match is None:
        raise ValueError(f"Cannot read map name {name!r}; expected e.g. line15:center, grid5:random@2, "
                         f"maze7:12@4, maze5x8:12@4~0.31, maze5x8:12@4~0.31p0.8s0.1a1.0 or cube3:13@2")
    g = match.groupdict()
    if g["depth"] and g["topology"] != "cube":
        raise ValueError(f"Cannot read map name {name!r}: only a cube has a third size (WxHxD)")
    if g["topology"] in ("line", "delaunay") and g["height"]:
        raise ValueError(f"Cannot read map name {name!r}: a {g['topology']} map has one size, its number of states")
    if g["topology"] == "cube" and g["height"] and not g["depth"]:
        raise ValueError(f"Cannot read map name {name!r}: a cube is named cubeN or cubeWxHxD")
    goal = g["goal"] or "random"
    action_prob = (dict(mean=float(g["p_mean"]), std=float(g["p_std"]), alpha=float(g["p_alpha"]))
                   if g["p_mean"] else None)
    return make_instance(g["topology"], int(g["size"]), goal if goal in ("center", "random") else int(goal),
                         int(g["seed"] or 0), float(g["walls"]) if g["walls"] else wall_prob,
                         int(g["height"]) if g["height"] else None, action_prob,
                         int(g["depth"]) if g["depth"] else None)


class InstanceSampler:
    KEYS = {"sizes", "size_weights", "goal", "wall_prob", "budget_exponent", "action_prob", "topology"}
    MAP_TOPOLOGIES = ("maze", "cube", "delaunay")

    def __init__(self, spec: dict, rng: np.random.Generator):
        unknown = set(spec) - self.KEYS
        if unknown:
            raise ValueError(f"Unknown instances fields {sorted(unknown)}: the maps are mazes or cubes, described by "
                             f"{sorted(self.KEYS)} (see configs/config.yaml)")
        self.topology = spec.get("topology") or "maze"
        if self.topology not in self.MAP_TOPOLOGIES:
            raise ValueError(f"instances.topology must be one of {self.MAP_TOPOLOGIES}, got {self.topology!r}")
        self.sizes = [int(s) for s in spec.get("sizes", range(1, 11))]
        weights = np.asarray(spec.get("size_weights") or [1.0] * len(self.sizes), dtype=float)
        if len(weights) != len(self.sizes) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("size_weights needs one weight >= 0 per size, not all 0")
        if min(self.sizes) < 1 or max(s for s, w in zip(self.sizes, weights) if w > 0) < 2:
            raise ValueError("The sizes must be at least 1, and some size of weight > 0 at least 2")
        self.size_p = weights / weights.sum()
        self.goals = list(spec.get("goal", ["random"]))
        self.wall_prob = {"mean": 0.45, "std": 0.175, "min": 0.0, "max": 0.9, **spec.get("wall_prob", {})}
        self.budget_exponent = {"mean": 0.5, "std": 0.1, **spec.get("budget_exponent", {})}
        self.action_prob = action_prob_spec(spec.get("action_prob"))
        self.rng = rng

    def draw_map(self) -> Instance:
        dims = 3 if self.topology == "cube" else 2
        shape = (1,) * dims
        while math.prod(shape) < 2:
            shape = tuple(self.sizes[i] for i in self.rng.choice(len(self.sizes), size=dims, p=self.size_p))
        w, h = shape[:2]
        goal = self.goals[int(self.rng.integers(len(self.goals)))]
        walls = self.wall_prob
        wall_prob = round(float(np.clip(self.rng.normal(walls["mean"], walls["std"]), walls["min"], walls["max"])), 4)
        seed = int(self.rng.integers(MAP_SEEDS))
        if self.topology == "delaunay":
            return make_instance("delaunay", w * h, goal, seed, wall_prob, action_prob=self.action_prob)
        return make_instance(self.topology, w, goal, seed, wall_prob, h, self.action_prob,
                             shape[2] if self.topology == "cube" else None)

    def draw_budget(self, inst: Instance) -> int:
        e = self.rng.normal(self.budget_exponent["mean"], self.budget_exponent["std"])
        return int(np.clip(round(inst.n_states ** e), 1, len(inst.nongoal_nodes)))

    def sample(self) -> tuple[Instance, int]:
        inst = self.draw_map()
        return inst, self.draw_budget(inst)


def fsc_cost(mdp: dict, sensors: tuple[int, ...], train_kwargs: dict) -> float:
    return float(evaluate_placement(mdp, list(sensors), **train_kwargs)[0])


def full_observability_cost(mdp: dict) -> float:
    return float(optimal_costs(MDP(**mdp))[np.asarray(mdp["initial_states"], dtype=int)].mean())


def reward(c_full: float, cost: float, name: str = "") -> float:
    if not 0.0 < cost < math.inf:
        if cost != math.inf:
            warnings.warn(f"Invalid oracle cost {cost}{' on ' + name if name else ''}; r set to 0",
                          RuntimeWarning)
        return 0.0
    r = c_full / cost
    if r > 1.0 + REWARD_TOLERANCE:
        warnings.warn(f"Oracle inconsistency{' on ' + name if name else ''}: a cost below C_full; "
                      f"r clipped to 1", RuntimeWarning)
    return min(r, 1.0)


MAP_ID_BITS = 64


def placement_key(inst: Instance, S: Iterable[int]) -> int:
    mask = 0
    for v in S:
        mask |= 1 << int(v)
    return mask << MAP_ID_BITS | int(inst.id, 16)


def decode_placement(key: int) -> tuple[str, tuple[int, ...]]:
    mask = key >> MAP_ID_BITS
    return f"{key & ((1 << MAP_ID_BITS) - 1):016x}", tuple(v for v in range(mask.bit_length()) if mask >> v & 1)


MAPS_TABLE = ("CREATE TABLE IF NOT EXISTS maps (id TEXT PRIMARY KEY, name TEXT, topology TEXT, width INTEGER, "
              "height INTEGER, n_states INTEGER, goals TEXT, walls TEXT)")


def map_row(inst: Instance) -> tuple:
    walls = inst.walls()
    return (inst.id, inst.name, inst.topology, inst.width, inst.height, inst.n_states,
            json.dumps(inst.goals), None if walls is None else json.dumps(walls, separators=(",", ":")))


class Oracle:
    def __init__(self, cache_path: str | Path | None = None, workers: int | None = None,
                 train_kwargs: dict | None = None, cost_fn=fsc_cost, c_full_fn=full_observability_cost,
                 test_cache_path: str | Path | None = None):
        self.cost_fn, self.c_full_fn = cost_fn, c_full_fn
        self.train_kwargs = dict(train_kwargs or {})
        self.workers = max(available_cpus() - 1, 1) if workers is None else workers
        if sys.platform == "win32":
            self.workers = min(self.workers, 61)
        settings = {key: value for key, value in self.train_kwargs.items()
                    if not (key in CONTROLLER_DEFAULTS and value == CONTROLLER_DEFAULTS[key])}
        self.namespace = json.dumps([getattr(cost_fn, "__qualname__", type(cost_fn).__qualname__), settings],
                                    sort_keys=True)
        self.calls = self.hits = self.clipped = 0
        self.seconds = 0.0
        self.scores: dict[int, float] = {}
        self._loaded: set[str] = set()
        self._saved: set[str] = set()
        self._pending_maps: list[tuple] = []
        self._pending_costs: list[tuple] = []
        self._c_full: dict[str, float] = {}
        self._pool: ProcessPoolExecutor | None = None
        self._running: dict[int, tuple[Future, tuple[Instance, tuple[int, ...]]]] = {}
        self._queued: dict[int, tuple[Instance, tuple[int, ...]]] = {}
        self._finished: queue.SimpleQueue[int] = queue.SimpleQueue()
        self._last_commit = time.monotonic()
        self._db = None if cache_path is None else self._open(cache_path)
        self._test_db = None if test_cache_path is None else self._open(test_cache_path)
        self._test_maps: set[str] = set()

    @staticmethod
    def _open(path: str | Path) -> sqlite3.Connection:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(path), timeout=120)
        if db.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
            db.execute("PRAGMA journal_mode=DELETE")
        db.execute("CREATE TABLE IF NOT EXISTS costs (namespace TEXT, instance TEXT, sensors TEXT, "
                   "cost REAL, PRIMARY KEY (namespace, instance, sensors))")
        db.execute(MAPS_TABLE)
        db.commit()
        return db

    def set_test_maps(self, maps: Iterable[Instance]) -> None:
        if self._test_db is not None:
            self._test_maps.update(inst.id for inst in maps)

    def __enter__(self) -> Oracle:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None
            self._running.clear()
            self._queued.clear()
        self.flush()
        if self._pending_costs:
            warnings.warn(f"{len(self._pending_costs)} oracle costs could not be written to the cache and are lost",
                          RuntimeWarning)
        for db in (self._db, self._test_db):
            if db is not None:
                db.close()
        self._db = self._test_db = None

    def counters(self) -> dict:
        return dict(calls=self.calls, hits=self.hits, seconds=self.seconds, clipped=self.clipped)

    def c_full(self, inst: Instance) -> float:
        if inst.id not in self._c_full:
            c_full = float(self.c_full_fn(inst.mdp))
            if not 0.0 < c_full < math.inf:
                raise ValueError(f"C_full of {inst.name} is {c_full}; it must be finite and positive")
            self._c_full[inst.id] = c_full
        return self._c_full[inst.id]

    def rewards(self, inst: Instance, sets: Iterable[Iterable[int]]) -> list[float]:
        keys = self.request([(inst, S) for S in sets])
        while any(key not in self.scores for key in keys):
            self.wait()
        self.flush()
        return [self.scores[key] for key in keys]

    def request(self, queries: list[tuple[Instance, Iterable[int]]]) -> list[int]:
        queries = [(inst, frozenset(int(v) for v in S)) for inst, S in queries]
        keys = [placement_key(inst, S) for inst, S in queries]
        for inst in {inst.id: inst for inst, _ in queries}.values():
            self._load(inst)
        missing: dict[int, tuple[Instance, tuple[int, ...]]] = {}
        for key, (inst, S) in zip(keys, queries):
            if key not in self.scores and key not in self._running and key not in self._queued and key not in missing:
                missing[key] = (inst, tuple(sorted(S)))
        self.hits += len(set(keys)) - len(missing)
        self.calls += len(missing)
        order = sorted(missing.items(), key=lambda item: -item[1][0].n_states)
        if self.workers == 0:
            start = time.perf_counter()
            values = [self.cost_fn(inst.mdp, sensors, self.train_kwargs) for _, (inst, sensors) in order]
            self.seconds += time.perf_counter() - start
            self._store(order, values)
            return keys
        if self._pool is None and order:
            self._pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
        self._queued.update(order)
        self._submit()
        return keys

    def _submit(self) -> None:
        while self._queued and len(self._running) < MAX_IN_FLIGHT:
            key = next(iter(self._queued))
            inst, sensors = self._queued.pop(key)
            future = self._pool.submit(self.cost_fn, inst.mdp, sensors, self.train_kwargs)
            self._running[key] = (future, (inst, sensors))
            future.add_done_callback(lambda _, key=key: self._finished.put(key))

    def wait(self) -> list[int]:
        if not self._running:
            raise RuntimeError("The oracle has nothing running to wait for")
        start = time.perf_counter()
        keys = [self._finished.get()]
        self.seconds += time.perf_counter() - start
        while True:
            try:
                keys.append(self._finished.get_nowait())
            except queue.Empty:
                break
        items = [(key, self._running.pop(key)) for key in keys]
        self._submit()
        self._store([(key, item) for key, (_, item) in items], [future.result() for _, (future, _) in items])
        return keys

    def pending(self) -> int:
        return len(self._running) + len(self._queued)

    def flush(self) -> None:
        maps_left, costs_left = [], []
        for db in (self._db, self._test_db):
            maps = [row for row in self._pending_maps if self._file_of(row[0]) is db]
            costs = [row for row in self._pending_costs if self._file_of(row[1]) is db]
            if db is None or not (maps or costs):
                continue
            try:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.executemany("INSERT OR IGNORE INTO maps VALUES (?, ?, ?, ?, ?, ?, ?, ?)", maps)
                    db.executemany("INSERT OR REPLACE INTO costs VALUES (?, ?, ?, ?)", costs)
            except sqlite3.DatabaseError as e:
                warnings.warn(f"Oracle cache not written ({e}); {len(costs)} costs kept for the next flush",
                              RuntimeWarning)
                maps_left += maps
                costs_left += costs
        self._pending_maps, self._pending_costs = maps_left, costs_left
        self._last_commit = time.monotonic()

    def _file_of(self, map_id: str) -> sqlite3.Connection | None:
        return self._test_db if map_id in self._test_maps else self._db

    def _load(self, inst: Instance) -> None:
        if inst.id in self._loaded:
            return
        self._loaded.add(inst.id)
        try:
            rows = [row for db in {self._db, self._file_of(inst.id)} - {None}
                    for row in db.execute("SELECT sensors, cost FROM costs WHERE namespace = ? AND instance = ?",
                                          (self.namespace, inst.id)).fetchall()]
        except sqlite3.DatabaseError as e:
            warnings.warn(f"Oracle cache not read for {inst.name} ({e}); its placements are scored anew",
                          RuntimeWarning)
            return
        if rows:
            c_full = self.c_full(inst)
        for sensors, cost in rows:
            r = min(c_full / cost, 1.0) if cost is not None and 0.0 < cost < math.inf else 0.0
            self.scores[placement_key(inst, (int(v) for v in sensors.split(",") if v))] = r

    def _store(self, items: list[tuple[int, tuple[Instance, tuple[int, ...]]]], values: list[float]) -> None:
        rows = []
        for (key, (inst, sensors)), cost in zip(items, values):
            cost = float(cost)
            if math.isnan(cost):
                warnings.warn(f"The oracle returned nan for sensors {sensors}; counted as inf", RuntimeWarning)
                cost = math.inf
            c_full = self.c_full(inst)
            self.clipped += bool(0.0 < cost < math.inf and c_full / cost > 1.0 + REWARD_TOLERANCE)
            self.scores[key] = reward(c_full, cost, inst.name)
            rows.append((self.namespace, inst.id, ",".join(map(str, sensors)),
                         cost if math.isfinite(cost) else None))
        if self._db is not None or self._test_db is not None:
            new_maps = {inst.id: inst for _, (inst, _) in items if inst.id not in self._saved}
            self._saved.update(new_maps)
            self._pending_maps += [map_row(inst) for inst in new_maps.values()]
            self._pending_costs += rows
            if time.monotonic() - self._last_commit > COMMIT_SECONDS:
                self.flush()


class InputBuilder:
    def __init__(self, config: ExphormerConfig, seed: int | None = 0):
        self.config = config
        self.seed = seed
        self.graphs: dict[str, Graph] = {}

    def graph(self, inst: Instance) -> Graph:
        if inst.id not in self.graphs:
            self.graphs[inst.id] = prepare_graph(mdp_to_graph(inst.mdp, drifts=self.config.drifts,
                                                              extra=self.config.extra_features,
                                                              drift_train=self.config.drift_train,
                                                              pure_actions=self.config.pure_actions), self.config,
                                                 self.seed)
        return self.graphs[inst.id]

    def __call__(self, inst: Instance, S: Iterable[int], B: int) -> Graph:
        S = list(S)
        return with_sensors(self.graph(inst), S, B - len(S), B)

    def forget(self, keep: Iterable[str]) -> None:
        keep = set(keep)
        self.graphs = {instance: graph for instance, graph in self.graphs.items() if instance in keep}


class FrozenNet:
    def __init__(self, model: Exphormer, inputs: InputBuilder, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.model = copy.deepcopy(model).to(self.device).eval()
        self.inputs = inputs
        self.memo: dict[tuple[str, int, frozenset[int]], np.ndarray] = {}
        self.forward_passes = self.graphs_scored = 0

    @torch.no_grad()
    def scores(self, inst: Instance, states: list[Iterable[int]], B: int) -> list[np.ndarray]:
        keys = [(inst.id, B, frozenset(S)) for S in states]
        missing = [key for key in dict.fromkeys(keys) if key not in self.memo]
        if missing:
            graphs = [self.inputs(inst, S, B) for _, _, S in missing]
            q = self.model(collate(graphs).to(self.device)).double().cpu().numpy().reshape(len(missing), inst.n_states)
            if not np.all(np.isfinite(q)):
                raise FloatingPointError(f"The network's scores on {inst.name} are not finite")
            q[:, inst.goals] = -np.inf
            for row, key in zip(q, missing):
                row[list(key[2])] = -np.inf
                self.memo[key] = row
            self.forward_passes += 1
            self.graphs_scored += len(missing)
        return [self.memo[key] for key in keys]


def complete_batched(frozen: FrozenNet, inst: Instance, sets: list[Iterable[int]], B: int) -> list[frozenset[int]]:
    sets = [frozenset(S) for S in sets]
    if len({len(S) for S in sets}) > 1:
        raise ValueError("complete_batched needs sets of one size")
    if sets and not len(sets[0]) <= B <= len(inst.nongoal_nodes):
        raise ValueError(f"Cannot complete {len(sets[0])} sensors to {B} on {inst.name}, which has "
                         f"{len(inst.nongoal_nodes)} non-goal states")
    while sets and len(sets[0]) < B:
        sets = [S | {int(np.argmax(q))} for S, q in zip(sets, frozen.scores(inst, sets, B))]
    return sets


def complete(frozen: FrozenNet, inst: Instance, S: Iterable[int], B: int) -> frozenset[int]:
    return complete_batched(frozen, inst, [S], B)[0]


@dataclass
class Sample:
    inst: Instance
    S: frozenset[int]
    B: int
    cands: list[int]
    Q: np.ndarray


def collect_episodes(frozen: FrozenNet, problems: list[tuple[Instance, int]], cfg: TrainConfig, oracle: Oracle,
                     rngs: list[np.random.Generator]) -> list[tuple[list[Sample], dict]]:
    walks = [walk_episode(frozen, inst, B, cfg, rng) for (inst, B), rng in zip(problems, rngs)]
    return run_walks(walks, [inst for inst, _ in problems], oracle)


def run_walks(walks: list, maps: list[Instance], oracle: Oracle) -> list:
    results: list = [None] * len(walks)
    asked: dict[int, list[int]] = {}
    blocked: dict[int, set[int]] = {}
    waiters: dict[int, list[int]] = {}
    ready: deque[int] = deque()

    def advance(i: int, rewards: list[float] | None) -> None:
        try:
            sets = walks[i].send(rewards)
        except StopIteration as done:
            results[i] = done.value
            return
        asked[i] = oracle.request([(maps[i], S) for S in sets])
        running = {key for key in asked[i] if key not in oracle.scores}
        if not running:
            ready.append(i)
            return
        blocked[i] = running
        for key in running:
            waiters.setdefault(key, []).append(i)

    for i in sorted(range(len(walks)), key=lambda i: -maps[i].n_states):
        advance(i, None)
    while ready or blocked:
        if not ready:
            for key in oracle.wait():
                for i in waiters.pop(key, ()):
                    blocked[i].discard(key)
                    if not blocked[i]:
                        del blocked[i]
                        ready.append(i)
            continue
        i = ready.popleft()
        advance(i, [oracle.scores[key] for key in asked.pop(i)])
    oracle.flush()
    return results


def walk_episode(frozen: FrozenNet, inst: Instance, B: int, cfg: TrainConfig, rng: np.random.Generator):
    S = frozenset()
    samples = []
    stats = dict(greedy_r=None, best_r=-math.inf, best_set=None, step_max_q=[])
    for t in range(B):
        q = frozen.scores(inst, [S], B)[0]
        free = [v for v in inst.nongoal_nodes if v not in S]
        top1 = int(np.argmax(q))
        if len(free) <= cfg.eval_all_threshold:
            cands = free
        else:
            ranked = sorted(free, key=lambda v: (-q[v], v))
            rest = ranked[cfg.k:]
            extra = rng.choice(len(rest), size=min(cfg.m, len(rest)), replace=False)
            cands = ranked[:cfg.k] + sorted(rest[i] for i in extra)
        assert top1 in cands, "the network's own choice must be a candidate"

        finals = complete_batched(frozen, inst, [S | {v} for v in cands], B)
        Q = np.array((yield finals))
        if t == 0:
            stats["greedy_r"] = float(Q[cands.index(top1)])
        best = int(np.argmax(Q))
        if Q[best] > stats["best_r"]:
            stats["best_r"], stats["best_set"] = float(Q[best]), finals[best]
        stats["step_max_q"].append(float(Q.max()))
        samples.append(Sample(inst, S, B, list(cands), Q))

        if rng.random() < cfg.beta:
            v_next = top1
        else:
            v_next = cands[int(rng.choice(np.flatnonzero(Q == Q.max())))]
        S = S | {v_next}

    (traj_r,) = yield [S]
    stats["traj_set"] = S
    stats["traj_r"] = traj_r
    if stats["traj_r"] > stats["best_r"]:
        stats["best_r"], stats["best_set"] = stats["traj_r"], S
    return samples, stats


def target_distribution(Q: np.ndarray, tau: float, std_min: float) -> np.ndarray | None:
    Q = np.asarray(Q, dtype=np.float64)
    std = Q.std()
    if not std >= std_min:
        return None
    z = (Q - Q.mean()) / (std + 1e-8) / tau
    p = np.exp(z - z.max())
    return p / p.sum()


def listwise_loss(model: Exphormer, inputs: InputBuilder, batch: list[tuple[Sample, np.ndarray]],
                  device: str | torch.device) -> torch.Tensor:
    graphs = [inputs(sample.inst, sample.S, sample.B) for sample, _ in batch]
    width = max(len(sample.cands) for sample, _ in batch)
    index = np.zeros((len(batch), width), dtype=np.int64)
    target = np.zeros((len(batch), width), dtype=np.float32)
    valid = np.zeros((len(batch), width), dtype=bool)
    offset = 0
    for row, ((sample, p), graph) in enumerate(zip(batch, graphs)):
        k = len(sample.cands)
        index[row, :k] = offset + np.asarray(sample.cands)
        target[row, :k] = p
        valid[row, :k] = True
        offset += graph.x.shape[0]
    index, target, valid = (torch.from_numpy(a).to(device) for a in (index, target, valid))

    q = model(collate(graphs).to(device))
    log_p = F.log_softmax(q[index].masked_fill(~valid, -math.inf), dim=1)
    loss = -(target * log_p.masked_fill(~valid, 0.0)).sum(dim=1).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("The loss is not finite")
    return loss


@torch.no_grad()
def evaluate(model: Exphormer, inputs: InputBuilder, usable: list[tuple[Sample, np.ndarray]],
             device: str | torch.device, batch_size: int = 256) -> tuple[float, float]:
    model.eval()
    loss = agree = 0.0
    for start in range(0, len(usable), batch_size):
        chunk = usable[start:start + batch_size]
        graphs = [inputs(sample.inst, sample.S, sample.B) for sample, _ in chunk]
        q = model(collate(graphs).to(device)).double().cpu().numpy()
        offset = 0
        for (sample, p), graph in zip(chunk, graphs):
            qc = q[offset + np.asarray(sample.cands)]
            log_p = qc - qc.max() - np.log(np.exp(qc - qc.max()).sum())
            loss -= float(p @ log_p)
            agree += bool(sample.Q[int(np.argmax(qc))] >= sample.Q.max())
            offset += graph.x.shape[0]
    return loss / len(usable), agree / len(usable)


N_BINS = [(2, 16), (16, 36), (36, 64), (64, None)]


def mean_by_n(values: np.ndarray, n: np.ndarray) -> dict[str, float | None]:
    means = {}
    for lo, hi in N_BINS:
        mask = (n >= lo) & (n < (hi or np.inf))
        means[f"{lo}-{hi - 1}" if hi else f"{lo}+"] = float(values[mask].mean()) if mask.any() else None
    return means


def greedy_rewards(frozen: FrozenNet, problems: list[tuple[Instance, int]], oracle: Oracle) -> np.ndarray:
    keys = oracle.request([(inst, complete(frozen, inst, frozenset(), B)) for inst, B in problems])
    while any(key not in oracle.scores for key in keys):
        oracle.wait()
    oracle.flush()
    return np.array([oracle.scores[key] for key in keys])


def fit(model: Exphormer, optimizer: torch.optim.Optimizer, inputs: InputBuilder,
        usable: list[tuple[Sample, np.ndarray]], cfg: TrainConfig, rng: np.random.Generator,
        device: str | torch.device) -> float | None:
    model.train()
    losses = []
    for _ in range(cfg.train_epochs):
        losses = []
        order = rng.permutation(len(usable))
        for i in range(0, len(order), cfg.batch_size):
            batch = [usable[j] for j in order[i:i + cfg.batch_size]]
            loss = listwise_loss(model, inputs, batch, device)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            losses.append((loss.item(), len(batch)))
    return sum(value * n for value, n in losses) / sum(n for _, n in losses) if losses else None


def entropy(p: np.ndarray) -> float:
    return float(-(p * np.log(np.where(p > 0, p, 1.0))).sum())


def ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def format_metrics(m: dict) -> str:
    def f(key: str, spec: str = ".3f") -> str:
        return "-" if m.get(key) is None else format(m[key], spec)
    line = (f"iter {m['iteration']:3d} | lr {f('lr', '.1e')} | r greedy {f('greedy_r')} traj {f('traj_r')} best {f('best_r')} "
            f"improved {f('improvement_rate', '.2f')} | loss {f('loss')} H(p) {f('entropy', '.2f')} "
            f"skipped {f('skipped', '.2f')} top-1 {f('agreement', '.2f')} | held-out loss {f('heldout_loss')} "
            f"top-1 {f('heldout_agreement', '.2f')} | oracle {m['oracle_calls']} runs, "
            f"hit rate {f('hit_rate', '.2f')}, {m['oracle_seconds']:.1f}s | {m['seconds']:.1f}s")
    if m.get("clipped"):
        line += f" | {m['clipped']} r clipped"
    return line


def format_test_stats(iteration: int, stats: dict) -> str:
    def both(key: str) -> str:
        return "/".join("-" if side[key] is None else format(side[key], ".3f")
                        for side in (stats["eval_train"], stats["eval_test"]))
    line = (f"test {iteration:3d} | {stats['eval_test']['maps']} maps train/test greedy r {both('greedy_r')} "
            f"se {both('greedy_r_se')}")
    if "top_r" in stats["eval_test"]:
        line += (f" | top-{stats['eval_test']['k']} r {both('top_r')} se {both('top_r_se')} "
                 f"top-1 {both('top1_share')} winner rank {both('winner_rank')}")
    return line + f" | {stats['eval_oracle_calls']} runs, {stats['eval_seconds']:.1f}s"


def train(cfg: TrainConfig, oracle: Oracle | None = None, verbose: bool = True) -> tuple[Exphormer, list[dict]]:
    out_dir = resolve(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng_maps, rng_walks, rng_batches = (np.random.default_rng(seq)
                                        for seq in np.random.SeedSequence(cfg.seed).spawn(3))
    torch.manual_seed(cfg.seed)
    arch = ExphormerConfig(**cfg.model)
    model = Exphormer(arch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                  fused=device.type == "cuda")
    inputs = InputBuilder(arch, cfg.expander_seed)
    sampler = InstanceSampler(cfg.instances, rng_maps)
    eval_sampler = InstanceSampler(cfg.instances, np.random.default_rng(cfg.test_seed))
    eval_problems = ([eval_sampler.sample() for _ in range(max(cfg.eval_maps, cfg.final_eval_maps))]
                     if cfg.eval_every else [])
    buffer: deque[list[Sample]] = deque(maxlen=cfg.buffer_iters)
    best: dict[tuple[str, int], dict] = {}
    history = []
    (out_dir / TRAIN_STAT).write_text("")
    if eval_problems:
        (out_dir / TEST_STAT).write_text("")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    best_greedy = -np.inf
    if oracle is None:
        context = Oracle(resolve(cfg.oracle_cache_path) if cfg.oracle_cache_path else None, cfg.oracle_workers,
                         cfg.oracle_train, test_cache_path=resolve(cfg.test_cache_path) if cfg.test_cache_path else None)
    else:
        context = nullcontext(oracle)
    with context as oracle:
        oracle.set_test_maps(inst for inst, _ in eval_problems)
        if verbose:
            print(f"training and collecting on {device}, {oracle.workers} oracle workers, "
                  f"seed {cfg.seed}, expander seed {cfg.expander_seed}, writing to {out_dir}", flush=True)
        for it in range(1, cfg.iterations + 1):
            start, before = time.perf_counter(), oracle.counters()

            frozen = FrozenNet(model, inputs, device)
            new, episodes = [], []
            problems = [sampler.sample() for _ in range(cfg.episodes_per_iter)]
            for (inst, B), (samples, stats) in zip(problems, collect_episodes(
                    frozen, problems, cfg, oracle, rng_walks.spawn(len(problems)))):
                new += samples
                episodes.append(stats)
                key = (inst.id, B)
                if key not in best or stats["best_r"] > best[key]["best_r"]:
                    best[key] = dict(map=inst.name, id=inst.id, B=B, best_r=stats["best_r"],
                                     best_set=sorted(stats["best_set"]))
            buffer.append(new)
            inputs.forget({sample.inst.id for chunk in buffer for sample in chunk}
                          | {inst.id for inst, _ in eval_problems})
            collected = time.perf_counter()

            data = [sample for chunk in buffer for sample in chunk]
            targets = [target_distribution(sample.Q, cfg.tau, cfg.std_min) for sample in data]
            usable = [(sample, p) for sample, p in zip(data, targets) if p is not None]
            first_new = len(data) - len(new)
            fresh = [(sample, p) for sample, p in zip(data[first_new:], targets[first_new:]) if p is not None]
            heldout_loss, heldout_agreement = evaluate(model, inputs, fresh, device) if fresh else (None, None)
            lr = lr_schedule(cfg, it)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = fit(model, optimizer, inputs, usable, cfg, rng_batches, device)
            buffer_loss, agreement = evaluate(model, inputs, usable, device) if usable else (None, None)
            trained = time.perf_counter()

            after = oracle.counters()
            calls, hits = after["calls"] - before["calls"], after["hits"] - before["hits"]
            greedy = np.array([e["greedy_r"] for e in episodes])
            traj = np.array([e["traj_r"] for e in episodes])
            metrics = dict(
                iteration=it,
                lr=lr,
                greedy_r=float(greedy.mean()),
                greedy_r_by_n=mean_by_n(greedy, np.array([inst.n_states for inst, _ in problems])),
                traj_r=float(traj.mean()),
                best_r=float(np.mean([e["best_r"] for e in episodes])),
                improvement_rate=float(np.mean(traj > greedy + 1e-9)),
                samples=len(new),
                buffer=len(data),
                skipped=1.0 - len(usable) / len(data) if data else None,
                loss=loss,
                buffer_loss=buffer_loss,
                heldout_loss=heldout_loss,
                entropy=float(np.mean([entropy(p) for _, p in usable])) if usable else None,
                agreement=agreement,
                heldout_agreement=heldout_agreement,
                oracle_calls=calls,
                oracle_hits=hits,
                hit_rate=ratio(hits, calls + hits),
                hit_rate_total=ratio(after["hits"], after["calls"] + after["hits"]),
                oracle_seconds=after["seconds"] - before["seconds"],
                clipped=after["clipped"] - before["clipped"],
                forward_passes=frozen.forward_passes,
                collect_seconds=collected - start,
                train_seconds=trained - collected,
            )
            metrics["seconds"] = time.perf_counter() - start

            stats = {}
            if eval_problems:
                from Main.Train.Evaluate_update import evaluate_update
                last = it == cfg.iterations
                n_maps, k = (cfg.final_eval_maps, cfg.final_eval_k) if last else (cfg.eval_maps, cfg.eval_k)
                stats.update(evaluate_update(model, inputs, buffer, eval_problems[:n_maps],
                                             k if last or it % cfg.eval_every == 0 else None, oracle, device,
                                             np.random.default_rng([cfg.test_seed, it])))
            if metrics["greedy_r"] > best_greedy:
                best_greedy = metrics["greedy_r"]
                save_model(frozen.model, out_dir / "best.pt", iteration=it - 1, greedy_r=best_greedy,
                           seed=cfg.seed, train_config=asdict(cfg))
            save_model(model, out_dir / "last.pt", iteration=it, seed=cfg.seed, train_config=asdict(cfg))
            with open(out_dir / TRAIN_STAT, "a") as f:
                f.write(json.dumps(metrics) + "\n")
            if stats:
                with open(out_dir / TEST_STAT, "a") as f:
                    f.write(json.dumps(dict(iteration=it, **stats)) + "\n")
            (out_dir / "best_sets.json").write_text(json.dumps(list(best.values()), indent=1))
            history.append(metrics)
            if verbose:
                print(format_metrics(metrics), flush=True)
                if stats:
                    print(format_test_stats(it, stats), flush=True)
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sensor-placing Exphormer by rollout policy iteration.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="YAML or JSON file of the parameters (default: configs/config.yaml, which lists and "
                             "explains every one), from the working directory or this folder")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="override parameters, values as JSON, e.g. iterations=3 lr=1e-4 model.dim_hidden=64 "
                             "instances.sizes=[2,3,4]")
    parser.add_argument("--eval_epoch", type=int, default=None, metavar="N",
                        help="run Evaluate_update.py after every iteration, with its rollout walks every N "
                             "iterations and after the last; 0: never (default: eval_every of the config)")
    parser.add_argument("--name", help="the folder under Results to write to (e.g. --name run1 writes to "
                                       "Results/run1, or run1_2, ... if that exists); default: the config "
                                       "file's name, or the config's out_dir if it sets one")
    args = parser.parse_args()
    if args.eval_epoch is not None and args.eval_epoch < 0:
        parser.error("--eval_epoch must be 0 or more")
    path = find(args.config)
    if not path.exists():
        parser.error(f"no config file {args.config}")
    values = read_config(path, args.set)
    if args.eval_epoch is not None:
        values["eval_every"] = args.eval_epoch
    if args.name:
        out_dir = RESULTS / args.name
    elif "out_dir" in values:
        out_dir = resolve(values["out_dir"])
    else:
        out_dir = RESULTS / path.stem
    values["out_dir"] = str(new_folder(out_dir))
    unset = unset_parameters(values)
    if unset:
        print(f"{path.name} leaves {len(unset)} parameters at the defaults in the code (configs/config.yaml "
              f"lists them all): {', '.join(unset)}", flush=True)
    train(TrainConfig(**values))


if __name__ == "__main__":
    main()
