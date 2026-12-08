from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[1]))

from Main.Sensor_selection.rollout_selection import rollout_walk
from Main.tests.Evaluate_map import format_table, load_checkpoint
from Main.Train.Evaluate_update import rank_stats, reward_stats
from Main.Train.Train import (RESULTS, FrozenNet, Instance, InstanceSampler, Oracle, TrainConfig,
                              complete, placement_key, resolve, run_walks)

FEATURE_ORDER = ("minimum", "basic", "extensive", "drift", "atomic", "maximum")
CHUNK = 100
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
GREEDY, TOP = "#2a78d6", "#eb6834"


def test_problems(cfg: TrainConfig, n: int) -> list[tuple[Instance, int]]:
    sampler = InstanceSampler(cfg.instances, np.random.default_rng(cfg.test_seed))
    return [sampler.sample() for _ in range(n)]


def random_placements(inst: Instance, B: int, n: int, seed: int) -> list[frozenset[int]]:
    rng = np.random.default_rng([seed, int(inst.id, 16), B])
    return [frozenset(int(v) for v in rng.choice(inst.nongoal_nodes, B, replace=False)) for _ in range(n)]


def evaluate_problems(frozen: FrozenNet, problems: list[tuple[Instance, int]], oracle: Oracle, k: int = 100,
                      n_random: int = 20, seed: int = 0, verbose: bool = False) -> tuple[list[dict], dict]:
    rows, walk_scores, start = [], [], time.perf_counter()
    for first in range(0, len(problems), CHUNK):
        part = problems[first:first + CHUNK]
        maps = [inst for inst, _ in part]
        greedy = [complete(frozen, inst, frozenset(), B) for inst, B in part]
        randoms = [random_placements(inst, B, n_random, seed) for inst, B in part]
        keys = oracle.request([(inst, S) for inst, g, rand in zip(maps, greedy, randoms) for S in [g, *rand]])
        walks = (run_walks([rollout_walk(frozen, inst, B, k, oracle.c_full(inst)) for inst, B in part], maps, oracle)
                 if k else [None] * len(part))
        while any(key not in oracle.scores for key in keys):
            oracle.wait()
        oracle.flush()
        for (inst, B), g, rand, walk in zip(part, greedy, randoms, walks):
            r_random = [oracle.scores[placement_key(inst, S)] for S in rand]
            row = dict(map=inst.name, id=inst.id, n_states=inst.n_states, B=B,
                       greedy_r=oracle.scores[placement_key(inst, g)], greedy_sensors=sorted(g))
            if walk is not None:
                best = max(walk[1], key=lambda score: score.r)
                row.update(top_r=best.r, top_sensors=list(best.sensors),
                           top_scored=len({score.sensors for score in walk[1]}))
                walk_scores.append(walk[1])
            if rand:
                row.update(random_r=float(np.mean(r_random)), random_best_r=float(max(r_random)))
            rows.append(row)
        if verbose:
            print(f"  {len(rows)}/{len(problems)} maps, greedy r {np.mean([row['greedy_r'] for row in rows]):.4f}, "
                  f"oracle {oracle.calls} runs and {oracle.hits} cache hits, {time.perf_counter() - start:.0f}s",
                  flush=True)
    return rows, rank_stats(walk_scores) if walk_scores else {}


def summarize(rows: list[dict], ranks: dict | None = None, k: int | None = None) -> dict:
    n_states = np.array([row["n_states"] for row in rows])
    out = dict(maps=len(rows))
    for name in ("greedy_r", "top_r", "random_r", "random_best_r"):
        if name in rows[0]:
            out.update(reward_stats(name, np.array([row[name] for row in rows]), n_states))
    if "top_r" in rows[0]:
        out.update(k=k, **(ranks or {}))
    return out


def environment(instances: dict) -> str:
    return ("slippery_" if instances.get("action_prob") else "") + (instances.get("topology") or "maze")


def feature_set(run: str, env: str) -> str:
    name = re.sub(r"_s\d+$", "", run).removeprefix("grp_").removeprefix(env + "_")
    return name or run


def find_runs(paths: list[str], results: Path, prefix: str) -> list[Path]:
    if paths:
        found = [Path(match) for pattern in paths for match in (sorted(glob.glob(pattern)) or [pattern])]
    else:
        found = sorted(p for p in results.glob(prefix + "*"))
    return [p for p in found if p.is_dir() and (p / "config.json").exists()]


def result_path(run: Path, stem: str, maps: int, k: int) -> Path:
    return run / f"eval_{stem}_m{maps}_k{k}.json"


def evaluate_run(run: Path, args: argparse.Namespace, oracles: dict, stack: ExitStack) -> dict | None:
    checkpoint = run / f"{args.checkpoint}.pt"
    path = result_path(run, args.checkpoint, args.maps, args.k)
    if path.exists() and not args.force:
        print(f"{run.name}: read from {path.name}", flush=True)
        return json.loads(path.read_text())
    if args.summary_only or not checkpoint.exists():
        print(f"{run.name}: no {path.name if args.summary_only else checkpoint.name}, skipped", flush=True)
        return None

    loaded, cfg = load_checkpoint(checkpoint)
    iteration = torch.load(checkpoint, map_location="cpu", weights_only=True).get("iteration")
    frozen = FrozenNet(loaded.model, loaded.inputs, args.device)
    problems = test_problems(cfg, args.maps)
    cache = args.cache or (resolve(cfg.test_cache_path) if cfg.test_cache_path else None)
    key = (str(cache), json.dumps(cfg.oracle_train, sort_keys=True))
    if key not in oracles:
        oracles[key] = stack.enter_context(Oracle(cache, args.workers, cfg.oracle_train))
    oracle = oracles[key]
    env = environment(cfg.instances)
    print(f"{run.name}: {checkpoint.name} (iteration {iteration}) on {len(problems)} {env} test maps, k = {args.k}, "
          f"{args.random} random placements; oracle cache {cache}", flush=True)
    start, before = time.perf_counter(), oracle.counters()
    rows, ranks = evaluate_problems(frozen, problems, oracle, args.k, args.random, args.seed, verbose=True)
    after = oracle.counters()
    result = dict(run=run.name, checkpoint=checkpoint.name, iteration=iteration, environment=env,
                  features=feature_set(run.name, env), test_seed=cfg.test_seed, instances=cfg.instances,
                  oracle_train=cfg.oracle_train, k=args.k, random=args.random, seed=args.seed,
                  summary=summarize(rows, ranks, args.k), oracle_calls=after["calls"] - before["calls"],
                  seconds=round(time.perf_counter() - start, 1), rows=rows)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, path)
    return result


def paired(rows: list[dict], base: list[dict], key: str) -> dict | None:
    other = {(row["id"], row["B"]): row[key] for row in base if key in row}
    d = np.array([row[key] - other[row["id"], row["B"]] for row in rows
                  if key in row and (row["id"], row["B"]) in other])
    if len(d) < 2:
        return None
    nonzero = d[np.abs(d) > 1e-12]
    p = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) >= 10 else None
    return dict(n=int(len(d)), mean=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(len(d))), p=p,
                wins=int(np.sum(d > 1e-12)), losses=int(np.sum(d < -1e-12)))


def feature_rank(name: str) -> tuple:
    return (FEATURE_ORDER.index(name), "") if name in FEATURE_ORDER else (len(FEATURE_ORDER), name)


def compare(results: list[dict], baseline: str) -> list[dict]:
    lines = []
    for env in sorted({r["environment"] for r in results}):
        group = sorted((r for r in results if r["environment"] == env), key=lambda r: (feature_rank(r["features"]), r["run"]))
        base = next((r for r in group if r["features"] == baseline), None)
        for r in group:
            s = r["summary"]
            line = dict(environment=env, features=r["features"], run=r["run"], checkpoint=r["checkpoint"],
                        iteration=r["iteration"], maps=s["maps"], k=s.get("k"),
                        **{key: s.get(key) for key in ("greedy_r", "greedy_r_se", "top_r", "top_r_se", "random_r",
                                                       "random_best_r", "top1_share", "winner_rank")})
            for key in ("greedy_r", "top_r"):
                d = paired(r["rows"], base["rows"], key) if base is not None and r is not base else None
                line.update({f"d_{key}": d and d["mean"], f"d_{key}_se": d and d["se"], f"d_{key}_p": d and d["p"],
                             f"d_{key}_wins": d and d["wins"], f"d_{key}_losses": d and d["losses"]})
                line["paired_maps"] = d["n"] if d else line.get("paired_maps")
            lines.append(line)
    return lines


def table(lines: list[dict], baseline: str) -> str:
    def f(x, spec=".4f") -> str:
        return "-" if x is None else format(x, spec)

    def change(line: dict, key: str) -> list[str]:
        if line[f"d_{key}"] is None:
            return ["-", "-", "-"]
        p = line[f"d_{key}_p"]
        return [f"{line[f'd_{key}']:+.4f}", f"{line[f'd_{key}_se']:.4f}", "-" if p is None else f"{p:.2g}"]

    rows = [["environment", "features", "iter", "maps", "greedy r", "top r", "random r", "random best",
             f"greedy - {baseline}", "+-", "p", f"top - {baseline}", "+-", "p"]]
    for line in lines:
        rows.append([line["environment"], line["features"], f(line["iteration"], "d"), str(line["maps"]),
                     f(line["greedy_r"]), f(line["top_r"]), f(line["random_r"]), f(line["random_best_r"]),
                     *change(line, "greedy_r"), *change(line, "top_r")])
    return format_table(rows, left=(0, 1))


def plot(title: str, lines: list[dict]) -> plt.Figure:
    envs = list(dict.fromkeys(line["environment"] for line in lines))
    cols = min(3, len(envs))
    rows = math.ceil(len(envs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 1.1 + 2.9 * rows), squeeze=False)
    has_top = any(line["top_r"] is not None for line in lines)
    for ax, env in zip(axes.ravel(), envs):
        group = [line for line in lines if line["environment"] == env]
        y = np.arange(len(group))[::-1]
        for yi, line in zip(y, group):
            if line["top_r"] is not None:
                ax.plot([line["greedy_r"], line["top_r"]], [yi, yi], color=MUTED, lw=1.5, zorder=2)
                ax.plot(line["top_r"], yi, "o", ms=9, color=TOP, mec=SURFACE, mew=2, zorder=3)
            ax.plot(line["greedy_r"], yi, "o", ms=9, color=GREEDY, mec=SURFACE, mew=2, zorder=4)
        ax.set_yticks(y, [line["features"] for line in group])
        ax.set_ylim(-0.6, len(group) - 0.4)
        random = [line["random_r"] for line in group if line["random_r"] is not None]
        ax.set_title(env.replace("_", " ") + (f"   (random placement: r = {np.mean(random):.2f})" if random else ""),
                     fontsize=10, loc="left", color=INK)
        ax.set_xlabel("mean r = C_full / C on the test maps (higher is better)")
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK)
        ax.tick_params(axis="y", length=0)
    for ax in axes.ravel()[len(envs):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=GREEDY, marker="o", ms=9, mec=SURFACE, mew=2, lw=0)]
    names = ["greedy placement"]
    if has_top:
        handles.append(plt.Line2D([], [], color=TOP, marker="o", ms=9, mec=SURFACE, mew=2, lw=0))
        names.append(f"best of k = {next(line['k'] for line in lines if line['top_r'] is not None)} placements")
    fig.legend(handles, names, loc="upper center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1 - 0.32 / fig.get_figheight()))
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the networks of several runs on their fixed test maps.")
    parser.add_argument("runs", nargs="*", help="run folders (globs allowed); default: those under --results")
    parser.add_argument("--results", type=Path, default=RESULTS, help="folder of the runs when none are named")
    parser.add_argument("--prefix", default="", help="with --results: only the runs whose name starts with this")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last",
                        help="last.pt, the weights Test_stat.jsonl scores (default), or best.pt")
    parser.add_argument("--maps", type=int, default=100, help="test maps (1000: the training's final test)")
    parser.add_argument("-k", type=int, default=100, help="placements of the rollout walk (0: greedy only)")
    parser.add_argument("--random", type=int, default=20, help="random placements per map (0: none)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random placements")
    parser.add_argument("--baseline", default="maximum", help="the feature set every run is compared with")
    parser.add_argument("--workers", type=int, default=None, help="oracle processes (default: every core but one)")
    parser.add_argument("--cache", type=Path, default=None, help="oracle cache file (default: the run's test cache)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="where the network runs (default: cuda when available)")
    parser.add_argument("--force", action="store_true", help="score again the runs that have a result file")
    parser.add_argument("--summary-only", action="store_true", help="score nothing, compare the result files there are")
    parser.add_argument("--out", type=Path, default=None,
                        help="folder of the comparison's files (default: eval_runs next to the run folders)")
    args = parser.parse_args()

    runs = find_runs(args.runs, args.results, args.prefix)
    if not runs:
        raise SystemExit("No run folders (with a config.json) found")
    results = []
    with ExitStack() as stack:
        oracles: dict = {}
        for run in runs:
            result = evaluate_run(run, args, oracles, stack)
            if result is not None:
                results.append(result)
    if not results:
        raise SystemExit("Nothing evaluated")

    lines = compare(results, args.baseline)
    print(f"\n{args.checkpoint}.pt on the first {args.maps} test maps; changes are paired by map, against "
          f"{args.baseline} of the same environment\n{table(lines, args.baseline)}")
    out = args.out or runs[0].resolve().parent / "eval_runs"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"eval_runs_{args.checkpoint}_m{args.maps}_k{args.k}"
    with open(f"{stem}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    Path(f"{stem}.json").write_text(json.dumps(dict(checkpoint=args.checkpoint, maps=args.maps, k=args.k,
                                                    baseline=args.baseline, runs=lines), indent=1))
    fig = plot(f"{args.checkpoint}.pt of {len(results)} runs on their first {args.maps} test maps", lines)
    fig.savefig(f"{stem}.png", dpi=150, facecolor=SURFACE)
    print(f"\nwritten to {stem}.csv, .json and .png")


if __name__ == "__main__":
    main()
