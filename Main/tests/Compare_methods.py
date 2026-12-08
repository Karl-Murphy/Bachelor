from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[1]))

from Main.Sensor_selection.rollout_selection import rollout_walk
from Main.tests.Evaluate_map import choose_temperature, format_table, load_checkpoint, sampled_runs
from Main.tests.Evaluate_runs import (environment, feature_set, find_runs, random_placements,
                                      test_problems)
from Main.Train.Train import (RESULTS, FrozenNet, Oracle, complete, fsc_cost, mean_by_n, placement_key,
                              resolve, run_walks)

CHUNK = 25
NETWORK_ROUNDS = 20
TIE = 1e-9
METHODS = (("random_r", "random placement"), ("random_best_r", "best of {random} random"),
           ("greedy_r", "network greedy"), ("rollout_r", "network rollout, k = {k}"),
           ("opt_r", "best of {samples} (optimum estimate)"))
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"random_r": "#2a78d6", "random_best_r": "#eb6834", "greedy_r": "#1baf7a", "rollout_r": "#eda100",
          "opt_r": MUTED}
MARKERS = {"random_r": "o", "random_best_r": "s", "greedy_r": "D", "rollout_r": "^", "opt_r": "|"}


def stem(args: argparse.Namespace) -> str:
    return f"compare_methods_m{args.maps}_k{args.k}_n{args.samples}"


def timed(walk, clock: list[float]):
    sent = None
    while True:
        start = time.perf_counter()
        try:
            sets = walk.send(sent)
        except StopIteration as done:
            clock[0] += time.perf_counter() - start
            return done.value
        clock[0] += time.perf_counter() - start
        sent = yield sets


def network_part(frozen: FrozenNet, inst, B: int, part: set, want: int, temperatures: list[str],
                 rng: np.random.Generator) -> set:
    if len(part) >= want:
        return part
    Ts = [choose_temperature(frozen, inst, B, want) if t == "auto" else float(t) for t in temperatures]
    for round_ in range(NETWORK_ROUNDS):
        need = want - len(part)
        if need <= 0:
            break
        for S, _ in sampled_runs(frozen, inst, B, need, Ts[round_ % len(Ts)], rng):
            if len(part) < want:
                part.add(S)
    return part


def random_part(inst, B: int, part: set, taken: set, want: int, rng: np.random.Generator) -> set:
    nodes = np.asarray(inst.nongoal_nodes)
    part = {S for S in part if S not in taken}
    for _ in range(100 * want + 1000):
        if len(part) >= want:
            break
        S = frozenset(int(v) for v in rng.choice(nodes, B, replace=False))
        if S not in taken:
            part.add(S)
    return part


def score_chunk(frozen: FrozenNet, part: list[tuple[int, object, int]], oracle: Oracle, cfg,
                args: argparse.Namespace, oracle_every: int) -> list[dict]:
    maps = [inst for _, inst, _ in part]
    n_net = round(args.network_share * args.samples)

    frozen.memo.clear()
    frozen.inputs.forget([])
    greedy, features_s, greedy_s = [], [], []
    for _, inst, B in part:
        start = time.perf_counter()
        frozen.inputs.graph(inst)
        middle = time.perf_counter()
        greedy.append(complete(frozen, inst, frozenset(), B))
        features_s.append(middle - start)
        greedy_s.append(time.perf_counter() - middle)

    randoms = [random_placements(inst, B, args.random, args.seed) for _, inst, B in part]
    exhaustive = [set(frozenset(c) for c in itertools.combinations(inst.nongoal_nodes, B))
                  if math.comb(len(inst.nongoal_nodes), B) <= args.samples else None for _, inst, B in part]
    keys = oracle.request([(inst, S) for inst, g, rand, every in zip(maps, greedy, randoms, exhaustive)
                           for S in [g, *rand, *(every or ())]])

    frozen.memo.clear()
    clocks = [[0.0] for _ in part]
    walks = run_walks([timed(rollout_walk(frozen, inst, B, args.k, oracle.c_full(inst)), clock)
                       for (_, inst, B), clock in zip(part, clocks)], maps, oracle)

    pools = []
    for (index, inst, B), g, rand, every, (_, scores) in zip(part, greedy, randoms, exhaustive, walks):
        if every is not None:
            pools.append(dict(all=every))
            continue
        rng = np.random.default_rng([args.seed, int(inst.id, 16), B, 1])
        net = network_part(frozen, inst, B, {g} | {frozenset(s.sensors) for s in scores}, n_net,
                           args.temperatures, rng)
        pools.append(dict(network=net, pool_random=random_part(inst, B, set(rand), net, args.samples - len(net), rng)))
    keys += oracle.request([(inst, S) for inst, pool in zip(maps, pools) for S in set().union(*pool.values())])

    oracle_s = {}
    for (index, inst, B), g in zip(part, greedy):
        if oracle_every and index % oracle_every == 0:
            start = time.perf_counter()
            fsc_cost(inst.mdp, tuple(sorted(g)), cfg.oracle_train)
            oracle_s[index] = time.perf_counter() - start

    while any(key not in oracle.scores for key in keys):
        oracle.wait()
    oracle.flush()
    frozen.memo.clear()

    rows = []
    for i, ((index, inst, B), g, rand, (_, scores), pool) in enumerate(zip(part, greedy, randoms, walks, pools)):
        r = lambda S, inst=inst: oracle.scores[placement_key(inst, S)]
        r_random = [r(S) for S in rand]
        best_walk = max(scores, key=lambda s: s.r)
        sources = dict(greedy=[g], rollout=[frozenset(s.sensors) for s in scores], random=rand,
                       **{name: list(sets) for name, sets in pool.items()})
        best = {name: max(sets, key=r) for name, sets in sources.items() if sets}
        opt = max(best.values(), key=r)
        opt_r = r(opt)
        row = dict(index=index, map=inst.name, id=inst.id, n_states=inst.n_states, B=B,
                   c_full=oracle.c_full(inst),
                   random_r=float(np.mean(r_random)), random_first_r=r_random[0], random_best_r=max(r_random),
                   greedy_r=r(g), rollout_r=best_walk.r, opt_r=opt_r,
                   opt_exact="all" in pool, opt_found_by=sorted(name for name, S in best.items() if r(S) >= opt_r - TIE),
                   rollout_scored=len({s.sensors for s in scores}),
                   pool=len(set().union(*sources.values())),
                   pool_network=len(pool.get("network", ())), pool_random=len(pool.get("pool_random", ())),
                   greedy_sensors=sorted(g), rollout_sensors=list(best_walk.sensors), opt_sensors=sorted(opt),
                   features_s=features_s[i], greedy_net_s=greedy_s[i], rollout_net_s=clocks[i][0])
        if index in oracle_s:
            row["oracle_s"] = oracle_s[index]
        rows.append(row)
    return rows


def score_run(run: Path, args: argparse.Namespace, oracles: dict, stack: ExitStack) -> None:
    checkpoint = run / f"{args.checkpoint}.pt"
    if not checkpoint.exists():
        print(f"{run.name}: no {checkpoint.name}, skipped", flush=True)
        return
    frozen, cfg = load_checkpoint(checkpoint)
    frozen = FrozenNet(frozen.model, frozen.inputs, args.device)
    iteration = torch.load(checkpoint, map_location="cpu", weights_only=True).get("iteration")
    problems = test_problems(cfg, args.maps)
    mine = [(i, inst, B) for i, (inst, B) in enumerate(problems) if i % args.shards == args.shard - 1]

    path = run / f"{stem(args)}.part{args.shard}of{args.shards}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                done.add(json.loads(line)["index"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [p for p in mine if p[0] not in done]
    env = environment(cfg.instances)
    meta = dict(run=run.name, checkpoint=checkpoint.name, iteration=iteration, environment=env,
                features=feature_set(run.name, env), test_seed=cfg.test_seed, maps=args.maps, k=args.k,
                random=args.random, samples=args.samples, network_share=args.network_share,
                temperatures=args.temperatures, seed=args.seed, oracle_train=cfg.oracle_train,
                device=str(frozen.device), gpu=torch.cuda.get_device_name(0) if frozen.device.type == "cuda" else None)
    meta_path = run / f"{stem(args)}.meta.json"
    tmp = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, meta_path)
    print(f"{run.name}: {checkpoint.name} (iteration {iteration}), {env}, shard {args.shard}/{args.shards}: "
          f"{len(mine)} of {len(problems)} maps, {len(mine) - len(todo)} done already; network on {meta['device']}"
          f"{' (' + meta['gpu'] + ')' if meta['gpu'] else ''}", flush=True)
    if not todo:
        return

    cache = args.cache or (resolve(cfg.test_cache_path) if cfg.test_cache_path else None)
    key = (str(cache), json.dumps(cfg.oracle_train, sort_keys=True))
    if key not in oracles:
        oracles[key] = stack.enter_context(Oracle(cache, args.workers, cfg.oracle_train))
    oracle = oracles[key]

    _, inst, B = todo[0]
    complete(frozen, inst, frozenset(), B)
    oracle_every = max(args.maps // args.time_oracle, 1) if args.time_oracle else 0
    start, scored = time.perf_counter(), 0
    for first in range(0, len(todo), CHUNK):
        rows = score_chunk(frozen, todo[first:first + CHUNK], oracle, cfg, args, oracle_every)
        with open(path, "a") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        scored += len(rows)
        print(f"  {len(mine) - len(todo) + scored}/{len(mine)} maps; this chunk: "
              + ", ".join(f"{name} {np.mean([row[name] for row in rows]):.4f}" for name, _ in METHODS)
              + f"; oracle {oracle.calls} runs, {oracle.hits} hits; {time.perf_counter() - start:.0f}s", flush=True)


def read_run(run: Path, args: argparse.Namespace) -> tuple[dict, list[dict]] | None:
    meta_path = run / f"{stem(args)}.meta.json"
    if not meta_path.exists():
        return None
    rows = {}
    for path in sorted(run.glob(f"{stem(args)}.part*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[row["index"]] = row
    return json.loads(meta_path.read_text()), [rows[i] for i in sorted(rows)]


def stat(x: np.ndarray) -> tuple[float, float | None]:
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None)


def summarize(meta: dict, rows: list[dict]) -> dict:
    n = np.array([row["n_states"] for row in rows])
    opt = np.array([row["opt_r"] for row in rows])
    out = dict(run=meta["run"], environment=meta["environment"], features=meta["features"],
               iteration=meta["iteration"], device=meta["device"], gpu=meta.get("gpu"), maps=len(rows),
               maps_asked=meta["maps"], k=meta["k"], random=meta["random"], samples=meta["samples"],
               opt_exact_share=float(np.mean([row["opt_exact"] for row in rows])),
               pool_mean=float(np.mean([row["pool"] for row in rows])))
    for name, _ in METHODS:
        r = np.array([row[name] for row in rows])
        out[name], out[f"{name}_se"] = stat(r)
        out[f"{name}_by_n"] = mean_by_n(r, n)
        if name != "opt_r":
            frac = np.where(opt > 0, r / np.where(opt > 0, opt, 1), 1.0)
            out[f"{name}_of_opt"], out[f"{name}_of_opt_se"] = stat(frac)
            out[f"{name}_hits_opt"] = float(np.mean(r >= opt - TIE))
    for source in ("greedy", "rollout", "random", "network", "pool_random", "all"):
        out[f"opt_by_{source}"] = float(np.mean([source in row["opt_found_by"] for row in rows]))
    for name in ("features_s", "greedy_net_s", "rollout_net_s", "oracle_s"):
        t = np.array([row[name] for row in rows if name in row])
        out[f"{name}_mean"] = float(t.mean()) if len(t) else None
        out[f"{name}_median"] = float(np.median(t)) if len(t) else None
        out[f"{name}_max"] = float(t.max()) if len(t) else None
    oracle_mean, features = out["oracle_s_mean"], out["features_s_mean"]
    if oracle_mean is not None:
        out["greedy_total_s"] = features + out["greedy_net_s_mean"] + oracle_mean
        out["rollout_total_s"] = (features + out["rollout_net_s_mean"]
                                  + float(np.mean([row["rollout_scored"] for row in rows])) * oracle_mean)
        out["random_best_total_s"] = meta["random"] * oracle_mean
    return out


def table(lines: list[dict]) -> str:
    def f(x, spec=".4f") -> str:
        return "-" if x is None else format(x, spec)

    rows = [["environment", "features", "maps", "random", f"best {lines[0]['random']} rnd", "greedy",
             f"rollout k={lines[0]['k']}", f"opt est (exact)", "greedy/opt", "rollout/opt", "rollout=opt",
             "features ms", "greedy net ms", "rollout net ms", "oracle ms"]]
    for s in lines:
        rows.append([s["environment"], s["features"], str(s["maps"]), *(f(s[name]) for name, _ in METHODS[:4]),
                     f"{s['opt_r']:.4f} ({s['opt_exact_share']:.0%})", f(s["greedy_r_of_opt"]),
                     f(s["rollout_r_of_opt"]), f(s["rollout_r_hits_opt"], ".0%"),
                     *(f(s[f"{name}_mean"] and 1000 * s[f"{name}_mean"], ".1f")
                       for name in ("features_s", "greedy_net_s", "rollout_net_s", "oracle_s"))])
    return format_table(rows, left=(0, 1))


def plot(lines: list[dict], labels: dict) -> plt.Figure:
    cols = min(3, len(lines))
    nrows = math.ceil(len(lines) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(5.0 * cols, 0.9 + 2.6 * nrows), squeeze=False, sharex=True)
    names = [name for name, _ in METHODS]
    y = np.arange(len(names))[::-1]
    for ax, s in zip(axes.ravel(), lines):
        for yi, name in zip(y, names):
            mean, se = s[name], s[f"{name}_se"] or 0.0
            ax.plot([mean - 1.96 * se, mean + 1.96 * se], [yi, yi], color=COLORS[name], lw=2, solid_capstyle="round",
                    zorder=2)
            ax.plot(mean, yi, MARKERS[name], ms=14 if name == "opt_r" else 9, mew=2.5 if name == "opt_r" else 2,
                    color=COLORS[name], mec=COLORS[name] if name == "opt_r" else SURFACE, zorder=3)
            ax.annotate(f"{mean:.3f}", (mean, yi), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8, color=MUTED)
        ax.set_yticks(y, [labels[name] for name in names], fontsize=8.5)
        ax.set_ylim(-0.6, len(names) - 0.2)
        ax.set_title(f"{s['environment'].replace('_', ' ')}  ({s['features']}, {s['maps']} maps)", fontsize=10,
                     loc="left", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK)
        ax.tick_params(axis="y", length=0)
    for ax in axes.ravel()[len(lines):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("mean r = C_full / C(S), 95% interval", fontsize=9, color=INK)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare random, network and best-of-many placements on the "
                                                 "test maps of trained runs, and time the network.")
    parser.add_argument("runs", nargs="*", help="run folders (globs allowed); default: those under --results")
    parser.add_argument("--results", type=Path, default=RESULTS, help="folder of the runs when none are named")
    parser.add_argument("--prefix", default="", help="with --results: only the runs whose name starts with this")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--maps", type=int, default=1000, help="test maps")
    parser.add_argument("-k", type=int, default=50, help="placements of the rollout walk")
    parser.add_argument("--random", type=int, default=50, help="random placements per map")
    parser.add_argument("--samples", type=int, default=1000, help="distinct placements of the optimum estimate")
    parser.add_argument("--network-share", type=float, default=0.8, help="the network's share of --samples")
    parser.add_argument("--temperatures", nargs="+", default=["auto", "1", "2"],
                        help="temperatures of the network's draws, in turn; auto: Evaluate_map's per-map T")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random placements and the draws")
    parser.add_argument("--shard", type=int, default=1, help="score every --shards'th map from this one (from 1)")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--time-oracle", type=int, default=100,
                        help="maps on which one controller is timed in this process (0: none)")
    parser.add_argument("--workers", type=int, default=None, help="oracle processes (default: every core but one)")
    parser.add_argument("--cache", type=Path, default=None, help="oracle cache file (default: the run's test cache)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summary", action="store_true", help="score nothing; compare the runs' rows")
    parser.add_argument("--out", type=Path, default=None, help="folder of the summary (default: compare_methods "
                                                               "next to the run folders)")
    args = parser.parse_args()
    if not 1 <= args.shard <= args.shards:
        raise SystemExit(f"--shard must lie in [1, {args.shards}]")
    if not 0 <= args.network_share <= 1:
        raise SystemExit("--network-share must lie in [0, 1]")

    runs = find_runs(args.runs, args.results, args.prefix)
    if not runs:
        raise SystemExit("No run folders (with a config.json) found")
    if not args.summary:
        with ExitStack() as stack:
            oracles: dict = {}
            for run in runs:
                score_run(run, args, oracles, stack)
        if args.shards > 1:
            return

    lines = []
    for run in runs:
        found = read_run(run, args)
        if not found or not found[1]:
            print(f"{run.name}: no rows of {stem(args)}", flush=True)
            continue
        meta, rows = found
        if len(rows) < meta["maps"]:
            print(f"{run.name}: only {len(rows)} of {meta['maps']} maps scored so far", flush=True)
        lines.append(summarize(meta, rows))
    if not lines:
        raise SystemExit("Nothing to compare")
    labels = {name: label.format(random=args.random, k=args.k, samples=args.samples) for name, label in METHODS}
    print(f"\n{args.checkpoint}.pt; mean r = C_full / C(S) per method; x/opt: mean of r / opt_r; times per map\n"
          f"{table(lines)}")
    out = args.out or runs[0].resolve().parent / "compare_methods"
    out.mkdir(parents=True, exist_ok=True)
    path = out / stem(args)
    flat = [{key: value for key, value in line.items() if not key.endswith("_by_n")} for line in lines]
    with open(f"{path}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for line in flat for key in line)))
        writer.writeheader()
        writer.writerows(flat)
    Path(f"{path}.json").write_text(json.dumps(dict(checkpoint=args.checkpoint, methods=labels, runs=lines), indent=1))
    plot(lines, labels).savefig(f"{path}.png", dpi=150, facecolor=SURFACE)
    print(f"\nwritten to {path}.csv, .json and .png")


if __name__ == "__main__":
    main()
