from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO))

from Main.Finite_state_controller import evaluate_placement
from Main.maps.benchmark_maps import load_config
from Main.Sensor_selection.rollout_selection import rollout_walk
from Main.tests.Evaluate_map import format_table, load_checkpoint
from Main.Train.Train import FrozenNet, InputBuilder, Instance, Oracle, complete, find, run_walks

CONFIGS = REPO / "benchmark" / "dynamic_solvers" / "configs"
DEFAULT_CONFIGS = (CONFIGS / "Pos-SSP-config.csv", CONFIGS / "PD-SSP-config.csv")
DEFAULT_RUN = REPO / "Results" / "grp_maze_maximum_s0"
TOPOLOGY = {"L": "line", "G": "grid", "M": "maze"}
TOLERANCE = 1e-9
TIMEOUT = "t.o."
F = Fraction
PAPER_TIMES = {
    ("L(61)", "<=", F(31)): (TIMEOUT, 0.3819),
    ("L(61)", "<=", F(31, 2)): (17.894, 0.0215),
    ("L(61)", "<", F(31, 2)): (30.198, 0.0107),
    ("G(6)", "<=", F(360, 35)): (TIMEOUT, TIMEOUT),
    ("G(6)", "<=", F(180, 35)): (16.671, 0.1831),
    ("G(6)", "<", F(180, 35)): (30.204, 0.0102),
    ("M(15)", "<=", F(868, 35)): (TIMEOUT, TIMEOUT),
    ("M(15)", "<=", F(434, 35)): (19.067, 3.4164),
    ("M(15)", "<", F(434, 35)): (30.463, 0.0099),
    ("L(193)", "<=", F(97)): (TIMEOUT, 0.0206),
    ("L(193)", "<=", F(97, 2)): (20.530, 0.0208),
    ("L(193)", "<", F(97, 2)): (30.412, 0.0184),
    ("G(15)", "<=", F(3150, 112)): (TIMEOUT, 0.0415),
    ("G(15)", "<=", F(3150, 224)): (20.204, 0.0413),
    ("G(15)", "<", F(3150, 224)): (30.804, 0.0375),
    ("M(49)", "<=", F(9912, 120)): (TIMEOUT, 0.0226),
    ("M(49)", "<=", F(4956, 120)): (20.35, 0.0213),
    ("M(49)", "<", F(4956, 120)): (30.333, 0.0197),
}


def paper_name(name: str) -> str:
    return name.split("x")[0] + ")" if "x" in name else name


def strategies(config: Path) -> str:
    with open(config, newline="") as f:
        values = {row["deterministic"].strip().lower() for row in csv.DictReader(f)}
    if len(values) != 1:
        raise ValueError(f"{config} mixes deterministic and randomised rows")
    return "deterministic" if values == {"true"} else "randomised"


def meets(cost: float, op: str, tau: Fraction) -> bool:
    tol = TOLERANCE * float(tau)
    return cost <= float(tau) + tol if op == "<=" else cost < float(tau) - tol


def fresh(frozen: FrozenNet) -> FrozenNet:
    return FrozenNet(frozen.model, InputBuilder(frozen.inputs.config, frozen.inputs.seed))


def cost_of(r: float, c_full: float) -> float:
    return c_full / r if r > 0 else math.inf


def greedy(frozen: FrozenNet, inst: Instance, B: int, oracle: Oracle) -> dict:
    net, seconds = fresh(frozen), oracle.seconds
    start = time.perf_counter()
    net.inputs.graph(inst)
    features = time.perf_counter() - start
    S = complete(net, inst, frozenset(), B)
    network = time.perf_counter() - start
    (r,) = oracle.rewards(inst, [S])
    total = time.perf_counter() - start
    return dict(sensors=sorted(S), cost=cost_of(r, oracle.c_full(inst)), r=r, seconds=total,
                features_seconds=features, network_seconds=network, oracle_seconds=oracle.seconds - seconds,
                placements=1)


def best_of_k(frozen: FrozenNet, inst: Instance, B: int, k: int, oracle: Oracle) -> dict:
    net, calls, seconds = fresh(frozen), oracle.calls, oracle.seconds
    start = time.perf_counter()
    _, scores = run_walks([rollout_walk(net, inst, B, k, oracle.c_full(inst))], [inst], oracle)[0]
    total = time.perf_counter() - start
    best = next(s for s in reversed(scores) if s.chosen)
    oracle_seconds = oracle.seconds - seconds
    return dict(sensors=list(best.sensors), cost=best.cost, r=best.r, seconds=total,
                network_seconds=total - oracle_seconds, oracle_seconds=oracle_seconds,
                placements=oracle.calls - calls)


def controller(mdp: dict, sensors: list[int], train_kwargs: dict) -> dict:
    cost, fsc, _ = evaluate_placement(mdp, sorted(sensors), **train_kwargs)
    nodes = np.flatnonzero(np.isfinite(fsc.values))
    policies = {int(n): fsc.policy(n) for n in nodes}
    return dict(cost=float(cost), deterministic=all(p.max() > 1 - TOLERANCE for p in policies.values()),
                actions={n: [int(p.argmax()), float(p.max())] for n, p in policies.items()})


def benchmark(frozen: FrozenNet, config: Path, k: int, workers: int, train_kwargs: dict) -> list[dict]:
    rows = []
    with Oracle(None, 0, train_kwargs) as greedy_oracle, Oracle(None, workers, train_kwargs) as walk_oracle:
        for instance in load_config(config):
            if instance["variant"] != "ssp":
                continue
            name, B = instance["name"], instance["budget"]
            inst = Instance(instance["mdp"], name, TOPOLOGY[name[0]])
            c_full = greedy_oracle.c_full(inst)
            walk_oracle.c_full(inst)
            print(f"{paper_name(name)}: {inst.n_states} states, B = {B}, C_full = {c_full:.6g}", flush=True)
            g = greedy(frozen, inst, B, greedy_oracle)
            print(f"  greedy     C(S) = {g['cost']:.6g}, r = {g['r']:.4f}, {g['seconds']:.2f}s", flush=True)
            b = best_of_k(frozen, inst, B, k, walk_oracle)
            print(f"  best-of-{k}  C(S) = {b['cost']:.6g}, r = {b['r']:.4f}, {b['seconds']:.2f}s, "
                  f"{b['placements']} placements", flush=True)
            b["controller"] = controller(inst.mdp, b["sensors"], train_kwargs)
            thresholds = []
            for op, tau in instance["thresholds"]:
                original, current = PAPER_TIMES.get((paper_name(name), op, tau), (None, None))
                thresholds.append(dict(op=op, tau=str(tau), tau_value=float(tau), paper_original_seconds=original,
                                       paper_current_seconds=current, greedy_met=meets(g["cost"], op, tau),
                                       best_met=meets(b["cost"], op, tau)))
            rows.append(dict(config=config.name, strategies=strategies(config), name=name,
                             paper_name=paper_name(name), n_states=inst.n_states, budget=B, goal=instance["goal"],
                             c_full=c_full, thresholds=thresholds, greedy=g, best_of_k=b))
    return rows


def seconds(value) -> str:
    return "" if value is None else value if isinstance(value, str) else f"{value:.4g}"


def outcome(met: bool, method: dict) -> str:
    return f"{method['seconds']:.3g}" if met else "not met"


def csv_rows(rows: list[dict], k: int) -> list[dict]:
    return [dict(table=row["config"], strategies=row["strategies"], model=row["paper_name"],
                 n_states=row["n_states"], budget=row["budget"], threshold=f"{t['op']} {t['tau']}",
                 paper_original_s=seconds(t["paper_original_seconds"]),
                 paper_current_s=seconds(t["paper_current_seconds"]),
                 greedy_cost=row["greedy"]["cost"], greedy_r=row["greedy"]["r"], greedy_met=t["greedy_met"],
                 greedy_s=row["greedy"]["seconds"], best_cost=row["best_of_k"]["cost"], best_r=row["best_of_k"]["r"],
                 best_met=t["best_met"], best_s=row["best_of_k"]["seconds"], k=k,
                 best_placements=row["best_of_k"]["placements"],
                 best_deterministic=row["best_of_k"]["controller"]["deterministic"])
            for row in rows for t in row["thresholds"]]


def report(rows: list[dict], k: int) -> str:
    out = []
    for config in dict.fromkeys(row["config"] for row in rows):
        part = [row for row in rows if row["config"] == config]
        lines = [["Model", "Thresh.", "B", "[19] s", "Current s", "greedy C(S)", "greedy", f"best-of-{k} C(S)",
                  f"best-of-{k}", "det."]]
        for row in part:
            g, b = row["greedy"], row["best_of_k"]
            for t in row["thresholds"]:
                lines.append([row["paper_name"], f"{t['op']} {t['tau']}", str(row["budget"]),
                              seconds(t["paper_original_seconds"]), seconds(t["paper_current_seconds"]),
                              f"{g['cost']:.4f}", outcome(t["greedy_met"], g), f"{b['cost']:.4f}",
                              outcome(t["best_met"], b), "yes" if b["controller"]["deterministic"] else "no"])
        out.append(f"SSP - {part[0]['strategies']} strategies ({config}); times in seconds, "
                   f"\"not met\" where C(S) misses the threshold\n" + format_table(lines, left=(0, 1)))
    return "\n\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a trained network on the paper's SSP benchmark.")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="run folder (default: grp_maze_maximum_s0)")
    parser.add_argument("--checkpoint", default="best.pt", help="checkpoint in the run folder")
    parser.add_argument("--configs", type=Path, nargs="+", default=list(DEFAULT_CONFIGS),
                        help="the authors' config CSVs (default: Pos-SSP-config.csv and PD-SSP-config.csv)")
    parser.add_argument("-k", type=int, default=100, help="distinct placements of the best-of-k walk")
    parser.add_argument("--workers", type=int, default=0,
                        help="oracle processes for best-of-k (default 0: in this process, one core)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: the run folder)")
    args = parser.parse_args()

    run = find(args.run)
    torch.set_num_threads(1)
    frozen, cfg = load_checkpoint(run / args.checkpoint)
    rows = []
    for config in args.configs:
        rows += benchmark(frozen, find(config), args.k, args.workers, cfg.oracle_train)

    out = args.out or run
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"paper_benchmark_k{args.k}"
    meta = dict(checkpoint=str(run / args.checkpoint), k=args.k, workers=args.workers,
                threads=torch.get_num_threads(), oracle_train=cfg.oracle_train, tolerance=TOLERANCE,
                configs=[str(c) for c in args.configs])
    stem.with_suffix(".json").write_text(json.dumps(dict(**meta, instances=rows), indent=1))
    table = csv_rows(rows, args.k)
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("\n" + report(rows, args.k))
    print(f"\nWrote {stem.with_suffix('.json')} and {stem.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
