from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import gammaln

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[1]))

from Main.Finite_state_controller import (SSP, FiniteStateController, build_chain, expected_cost,
                                          solve_chain)
from Main.Finite_state_controller import train as train_controller
from Main.tests.Evaluate_map import format_table
from Main.Train.Train import (CONTROLLER_DEFAULTS, DEFAULT_CONFIG, N_BINS, RESULTS, Instance,
                              InstanceSampler, available_cpus, complete, find, full_observability_cost, load_config)

SAME = 1e-3
DISTINCT = 1e-2
THRESHOLDS = (SAME, DISTINCT, 0.05)
CLAMP = 1e-9
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = dict(oracle="#2a78d6", restart="#eb6834", long="#1baf7a")
LABELS = dict(oracle="oracle", restart="one random restart", best_restart="best restart", long="long run",
              no_prune="no pruning", deterministic="best deterministic")


def placement_ssp(mdp: dict, sensors: tuple[int, ...]) -> SSP:
    obs = np.zeros(mdp["n_states"], dtype=int)
    obs[list(sensors)] = np.arange(1, len(sensors) + 1)
    return SSP(**mdp, obs=obs)


def run_task(task: dict) -> dict:
    ssp = placement_ssp(task["mdp"], task["sensors"])
    fsc = FiniteStateController(ssp)
    start = time.perf_counter()
    if task.get("deterministic"):
        best, nodes = math.inf, np.arange(fsc.n_nodes)
        for actions in itertools.product(range(fsc.n_actions), repeat=fsc.n_nodes):
            fsc.logits[:] = 0.0
            fsc.logits[nodes, list(actions)] = 1.0
            cost, valid = solved_cost(fsc, ssp, greedy=True)
            if valid:
                best = min(best, cost)
        return dict(cost=best, seconds=time.perf_counter() - start)
    if task["init_seed"] is not None:
        rng = np.random.default_rng(task["init_seed"])
        fsc.logits[:] = rng.normal(scale=task["init_std"], size=fsc.logits.shape)
    history = train_controller(fsc, ssp, **task["train"])
    seconds = time.perf_counter() - start
    cost, valid = checked_cost(fsc, ssp)
    return dict(cost=cost, reported=float(expected_cost(fsc, ssp)), valid=valid, seconds=seconds,
                solves=len(history["costs"]), stopped_early=bool(history["stopped_early"]),
                pruned=int(history["pruned"]))


def solved_cost(fsc: FiniteStateController, ssp: SSP, greedy: bool = False) -> tuple[float, bool]:
    try:
        chain = build_chain(fsc, ssp, greedy)
    except ValueError:
        return math.inf, True
    solution = solve_chain(chain, fsc.logits, greedy)
    if solution is None:
        return math.inf, True
    return float(solution.cost), bool(np.all(solution.values >= fsc.optimal[chain.states] * (1.0 - 1e-6)))


def checked_cost(fsc: FiniteStateController, ssp: SSP) -> tuple[float, bool]:
    cost, valid = solved_cost(fsc, ssp)
    if valid:
        return cost, True
    logits = fsc.logits.copy()
    try:
        policies = np.exp(logits - logits.max(axis=1, keepdims=True))
        fsc.logits[policies / policies.sum(axis=1, keepdims=True) < CLAMP] = -np.inf
        cost, valid = solved_cost(fsc, ssp)
    finally:
        fsc.logits[:] = logits
    return (cost if valid else math.inf), False


def run_tasks(tasks: list[dict], workers: int) -> list[dict]:
    order = sorted(range(len(tasks)), key=lambda i: -tasks[i]["mdp"]["n_states"])
    results: list[dict | None] = [None] * len(tasks)
    start = last = time.perf_counter()

    def collect(finished) -> None:
        nonlocal last
        for done, (i, result) in enumerate(zip(order, finished), start=1):
            results[i] = result
            if time.perf_counter() - last > 30:
                last = time.perf_counter()
                print(f"  {done}/{len(tasks)} controllers, {last - start:.0f}s", flush=True)

    if workers == 0:
        collect(map(run_task, (tasks[i] for i in order)))
    else:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            collect(pool.map(run_task, (tasks[i] for i in order)))
    return results


def environment(instances: dict) -> str:
    return ("slippery_" if instances.get("action_prob") else "") + (instances.get("topology") or "maze")


def draw_placements(inst: Instance, B: int, n: int, rng: np.random.Generator) -> list[tuple[int, ...]]:
    found: dict[tuple[int, ...], None] = {}
    while len(found) < min(n, math.comb(len(inst.nongoal_nodes), B)):
        found[tuple(sorted(int(v) for v in rng.choice(inst.nongoal_nodes, B, replace=False)))] = None
    return list(found)


def network_placements(checkpoint: Path, problems: list[tuple[Instance, int]]) -> list[tuple[int, ...]]:
    from Main.tests.Evaluate_map import load_checkpoint
    frozen, _ = load_checkpoint(checkpoint)
    return [tuple(sorted(complete(frozen, inst, frozenset(), B))) for inst, B in problems]


def gap_stats(costs, best) -> dict:
    costs, best = np.asarray(costs, dtype=float), np.asarray(best, dtype=float)
    finite = np.isfinite(costs)
    gap = costs[finite] / best[finite] - 1.0
    out = dict(n=int(len(costs)), stuck=int((~finite).sum()), mean_gap=None, median_gap=None, p90_gap=None,
               max_gap=None)
    if len(gap):
        out.update(mean_gap=float(gap.mean()), median_gap=float(np.median(gap)),
                   p90_gap=float(np.quantile(gap, 0.9)), max_gap=float(gap.max()))
    out["within"] = {f"{t:g}": float(np.sum(gap <= t + 1e-12) / max(len(costs), 1)) for t in THRESHOLDS}
    return out


def distinct_optima(costs) -> int:
    v = np.sort(np.asarray([c for c in costs if math.isfinite(c)], dtype=float))
    return int(1 + np.sum(v[1:] > v[:-1] * (1.0 + DISTINCT))) if len(v) else 0


def best_of_k(values: list[float], ks: list[int]) -> list[float]:
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    n, out = len(v), []
    i = np.arange(n)
    for k in ks:
        a = n - 1 - i
        ok = a >= k - 1
        log_w = np.full(n, -np.inf)
        log_w[ok] = (gammaln(a[ok] + 1) - gammaln(k) - gammaln(a[ok] - k + 2)
                     - (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)))
        out.append(float(np.sum(np.exp(log_w) * v)))
    return out


def restart_costs(rows: list[dict]) -> np.ndarray:
    return np.array([row["restarts"] for row in rows], dtype=float).reshape(len(rows), len(rows[0]["restarts"]))


def reference(row: dict) -> float:
    costs = [row["oracle"]["cost"], row["long"]["cost"], *row["restarts"]]
    costs += [row[m]["cost"] for m in ("no_prune", "deterministic") if m in row]
    return min(costs)


def summarize(rows: list[dict], maps: list[dict]) -> dict:
    for row in rows:
        row["best"] = reference(row)
    solved = [row for row in rows if math.isfinite(row["best"])]
    if not solved:
        raise SystemExit("Every method is stuck on every placement: nothing to compare")
    best = np.array([row["best"] for row in solved])
    oracle = np.array([row["oracle"]["cost"] for row in solved])
    restarts = restart_costs(solved)
    n_restarts = restarts.shape[1]

    methods = {"oracle": gap_stats(oracle, best)}
    if n_restarts:
        methods["restart"] = gap_stats(restarts.ravel(), np.repeat(best, n_restarts))
        methods["best_restart"] = gap_stats(restarts.min(axis=1), best)
    methods["long"] = gap_stats([row["long"]["cost"] for row in solved], best)
    for m in ("no_prune", "deterministic"):
        has = [row for row in solved if m in row]
        if has:
            methods[m] = gap_stats([row[m]["cost"] for row in has], [row["best"] for row in has])
    for m in ("oracle", "long", "no_prune"):
        runs = [row[m] for row in rows if m in row]
        if m in methods and runs:
            methods[m].update(seconds=float(np.mean([r["seconds"] for r in runs])),
                              solves=float(np.mean([r["solves"] for r in runs])),
                              stopped_early=float(np.mean([r["stopped_early"] for r in runs])),
                              pruned=float(np.mean([r["pruned"] for r in runs])))

    summary: dict = dict(placements=len(rows), unsolved=len(rows) - len(solved), methods=methods)
    checks = {m: [row[m]["valid"] for row in rows if m in row] for m in ("oracle", "long", "no_prune")}
    checks["restart"] = [valid for row in rows for valid in row["restart_valid"]]
    summary["invalid_solves"] = {m: dict(n=len(valid), invalid=int(len(valid) - sum(valid)))
                                 for m, valid in checks.items() if valid}
    if n_restarts:
        o = np.repeat(oracle, n_restarts).reshape(restarts.shape)
        better = (o < restarts * (1.0 - SAME)) | (np.isfinite(o) & ~np.isfinite(restarts))
        worse = (restarts < o * (1.0 - SAME)) | (np.isfinite(restarts) & ~np.isfinite(o))
        optima = np.array([distinct_optima([row["oracle"]["cost"], *row["restarts"]]) for row in solved])
        summary["oracle_vs_restart"] = dict(better=float(better.mean()), worse=float(worse.mean()),
                                            equal=float(1.0 - better.mean() - worse.mean()))
        summary["distinct_optima"] = dict(mean=float(optima.mean()), one=float(np.mean(optima <= 1)),
                                          most=int(optima.max()))

    c_full = np.array([row["c_full"] for row in solved])
    r_oracle, r_best = np.where(np.isfinite(oracle), c_full / oracle, 0.0), c_full / best
    summary["reward"] = dict(oracle=float(r_oracle.mean()), reference=float(r_best.mean()),
                             mean_loss=float((r_best - r_oracle).mean()), max_loss=float((r_best - r_oracle).max()))

    taus, same, regret = [], [], []
    for _, group in itertools.groupby(solved, key=lambda row: row["id"]):
        group = list(group)
        o, b = np.array([row["oracle"]["cost"] for row in group]), np.array([row["best"] for row in group])
        if len(group) < 2:
            continue
        chosen = b[int(np.argmin(o))]
        same.append(bool(chosen <= b.min() * (1.0 + SAME)))
        regret.append(float(chosen / b.min() - 1.0))
        if np.all(np.isfinite(o)) and np.ptp(o) > 0 and np.ptp(b) > 0:
            taus.append(float(stats.kendalltau(o, b)[0]))
    if same:
        summary["ranking"] = dict(maps=len(same), kendall_tau=float(np.mean(taus)) if taus else None,
                                  same_best=float(np.mean(same)), mean_regret=float(np.mean(regret)),
                                  max_regret=float(np.max(regret)))

    r_full = np.array([m["r_full_sensors"] for m in maps])
    summary["known_optimum"] = dict(maps=len(maps), mean_r=float(r_full.mean()), min_r=float(r_full.min()),
                                    within={f"{t:g}": float(np.mean(r_full >= 1.0 - t)) for t in THRESHOLDS})

    def groups(key, labels) -> dict:
        out = {}
        for label in labels:
            group = [row for row in solved if key(row) == label]
            if group:
                out[label] = gap_stats([row["oracle"]["cost"] for row in group], [row["best"] for row in group])
        return out

    bins = [f"{lo}-{hi - 1}" if hi else f"{lo}+" for lo, hi in N_BINS]
    summary["by_states"] = groups(lambda row: next(label for label, (lo, hi) in zip(bins, N_BINS)
                                                   if lo <= row["n_states"] < (hi or math.inf)), bins)
    summary["by_kind"] = groups(lambda row: row["kind"], ["random", "network"])
    return summary


def pct(x: float | None, digits: int = 2) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def gap_row(name: str, s: dict) -> list[str]:
    return [name, str(s["n"]), str(s["stuck"]), pct(s["mean_gap"]), pct(s["median_gap"]), pct(s["p90_gap"]),
            pct(s["max_gap"]), *(pct(share, 0) for share in s["within"].values())]


def report(summary: dict, restarts: int) -> str:
    head = ["", "n", "stuck", "mean gap", "median", "p90", "max", *(f"<= {pct(t, 1)}" for t in THRESHOLDS)]
    names = dict(LABELS, best_restart=f"best of {restarts} restarts")
    table = [head + ["seconds", "solves"]]
    for m, s in summary["methods"].items():
        table.append(gap_row(names[m], s) + ([f"{s['seconds']:.2f}", f"{s['solves']:.0f}"] if "seconds" in s
                                             else ["", ""]))
    lines = [f"gap C / C* - 1 over {summary['placements']} placements"
             + (f" ({summary['unsolved']} left out: every method stuck)" if summary["unsolved"] else "")
             + "; the last columns: the share of placements within that gap", format_table(table)]
    o = summary["methods"]["oracle"]
    lines.append(f"\nthe oracle stops early on {pct(o['stopped_early'], 0)} of the placements and prunes "
                 f"{o['pruned']:.1f} actions on average")
    lines.append("controllers whose cost as agent.expected_cost reports it cannot be right (a cost-to-go below the "
                 "state's optimum): "
                 + ", ".join(f"{names[m]} {s['invalid']}/{s['n']}" for m, s in summary["invalid_solves"].items()))
    if "oracle_vs_restart" in summary:
        v, d = summary["oracle_vs_restart"], summary["distinct_optima"]
        lines.append(f"oracle against one random restart: cheaper on {pct(v['better'], 0)}, equal (0.1%) on "
                     f"{pct(v['equal'], 0)}, dearer on {pct(v['worse'], 0)}")
        lines.append(f"optima more than 1% apart among the oracle and its restarts: {d['mean']:.2f} on average, "
                     f"one on {pct(d['one'], 0)} of the placements, at most {d['most']}")
    r = summary["reward"]
    lines.append(f"reward r = C_full / C: oracle {r['oracle']:.4f}, reference {r['reference']:.4f}; the oracle "
                 f"loses {r['mean_loss']:.4f} on average, at most {r['max_loss']:.4f}")
    if "ranking" in summary:
        k = summary["ranking"]
        tau = "-" if k["kendall_tau"] is None else f"{k['kendall_tau']:.3f}"
        lines.append(f"ranking the placements of a map ({k['maps']} maps): Kendall tau {tau}; the oracle's cheapest "
                     f"is the reference's on {pct(k['same_best'], 0)}, regret {pct(k['mean_regret'])} on average, "
                     f"at most {pct(k['max_regret'])}")
    k = summary["known_optimum"]
    lines.append(f"known optimum, a sensor on every state ({k['maps']} maps): r mean {k['mean_r']:.4f}, min "
                 f"{k['min_r']:.4f}; " + ", ".join(f"r >= {1 - t:g} on {pct(share, 0)}"
                                                    for t, share in zip(THRESHOLDS, k["within"].values())))
    for title, key in (("map size (states)", "by_states"), ("placement", "by_kind")):
        if len(summary[key]) > 1:
            lines.append(f"\nthe oracle's gap by {title}:")
            lines.append(format_table([head] + [gap_row(label, s) for label, s in summary[key].items()]))
    return "\n".join(lines)


def style(ax: plt.Axes, title: str) -> None:
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.set_title(title, fontsize=10, loc="left", color=INK)


def plot(title: str, rows: list[dict]) -> plt.Figure:
    solved = [row for row in rows if math.isfinite(row["best"])]
    best = np.array([row["best"] for row in solved])
    oracle = np.array([row["oracle"]["cost"] for row in solved])
    restarts = restart_costs(solved)
    long = np.array([row["long"]["cost"] for row in solved])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.8))

    series = [("oracle", oracle / best - 1.0), ("long", long / best - 1.0)]
    if restarts.shape[1]:
        series.insert(1, ("restart", (restarts / best[:, None] - 1.0).ravel()))
    floor = 1e-4
    top = max([float(g[np.isfinite(g)].max()) for _, g in series if np.isfinite(g).any()] + [0.1]) * 1.3
    grid = np.geomspace(floor, top, 400)
    for name, gap in series:
        share = [(gap <= g * (1.0 + 1e-12)).mean() for g in grid]
        a.step(100 * grid, share, where="post", color=COLORS[name], lw=2, label=LABELS[name], zorder=3)
    a.set_xscale("log")
    a.set_ylim(0, 1.03)
    a.set_xlabel("gap to the best known cost, C / C* - 1  (%)")
    a.set_ylabel("share of placements within the gap")
    a.legend(frameon=False, fontsize=9, loc="lower right")
    style(a, "(a) how close to the best known cost")

    r_oracle = float(np.mean(best / oracle))
    b.axhline(r_oracle, color=COLORS["oracle"], lw=2, zorder=2, label=f"oracle, one run: {r_oracle:.4f}")
    if restarts.shape[1] > 1:
        ks = sorted({k for k in (1, 2, 3, 5, 10, 20, 50, 100) if k < restarts.shape[1]} | {restarts.shape[1]})
        ratio = np.where(np.isfinite(restarts), best[:, None] / restarts, 0.0)
        curve = np.mean([best_of_k(row, ks) for row in ratio], axis=0)
        b.plot(ks, curve, "-o", color=COLORS["restart"], lw=2, ms=8, mec=SURFACE, mew=2, zorder=3,
               label=f"best of k random restarts: {curve[0]:.4f} at k = 1, {curve[-1]:.4f} at k = {ks[-1]}")
        b.set_xscale("log")
        b.set_xticks(ks, [str(k) for k in ks])
        b.minorticks_off()
    b.legend(frameon=False, fontsize=9, loc="lower right")
    b.set_xlabel("k, controllers trained per placement (the cheapest is kept)")
    b.set_ylabel("mean C* / C  (1: always the best known)")
    style(b, "(b) what more restarts would gain")

    n = np.array([row["n_states"] for row in solved], dtype=float)
    gap = 100 * (oracle / best - 1.0)
    ok = np.isfinite(gap)
    c.scatter(n[ok], gap[ok], s=30, color=COLORS["oracle"], edgecolor=SURFACE, linewidth=1, alpha=0.8, zorder=3)
    edges = np.unique(np.quantile(n[ok], np.linspace(0, 1, 6))) if ok.any() else []
    if len(edges) > 2:
        idx = np.clip(np.searchsorted(edges, n[ok], side="right") - 1, 0, len(edges) - 2)
        xs, ys = zip(*[(n[ok][idx == i].mean(), gap[ok][idx == i].mean()) for i in range(len(edges) - 1)
                       if np.any(idx == i)])
        c.plot(xs, ys, "-", color=INK, lw=2, zorder=4, label="mean per quintile of the map size")
        c.legend(frameon=False, fontsize=9, loc="upper left")
    c.set_xlabel("states in the map")
    c.set_ylabel("the oracle's gap, C / C* - 1  (%)")
    style(c, "(c) the oracle's gap by map size" + (f"  ({int((~ok).sum())} stuck left out)" if (~ok).any() else ""))

    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def jsonable(value):
    if isinstance(value, dict):
        return {key: jsonable(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure how good a local optimiser the FSC oracle is.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="config whose instances give the maps and whose oracle_train is the oracle")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="change the config, values as JSON, e.g. instances.topology=cube oracle_train.lr=0.1")
    parser.add_argument("--maps", type=int, default=40, help="number of (map, B) problems")
    parser.add_argument("--map-seed", type=int, default=0,
                        help="seed for drawing the maps (0: the first of training's fixed test maps)")
    parser.add_argument("--placements", type=int, default=5, help="random placements per map")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="also score the greedy placement of this network on every map")
    parser.add_argument("--restarts", type=int, default=10, help="random restarts per placement")
    parser.add_argument("--init-std", type=float, default=1.0, help="the restarts' logits are N(0, this)")
    parser.add_argument("--long-factor", type=float, default=4.0,
                        help="the long run has this many times the oracle's iterations and patience "
                             "(and a 100 times smaller min_improvement)")
    parser.add_argument("--max-deterministic", type=int, default=4096,
                        help="brute-force the deterministic controllers when there are at most this many (0: never)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the placements and the restarts")
    parser.add_argument("--workers", type=int, default=None, help="processes (default: every core but one; 0: none)")
    parser.add_argument("--out", type=Path, default=None,
                        help="path of the results without its ending "
                             "(default: Results/fsc_local_optimum/<environment>_m<maps>x<placements>_r<restarts>)")
    args = parser.parse_args()

    cfg = load_config(find(args.config), args.set)
    oracle_train = cfg.oracle_train
    env = environment(cfg.instances)
    out = args.out or RESULTS / "fsc_local_optimum" / f"{env}_m{args.maps}x{args.placements}_r{args.restarts}"
    workers = max(available_cpus() - 1, 1) if args.workers is None else args.workers
    if sys.platform == "win32":
        workers = min(workers, 61)

    sampler = InstanceSampler(cfg.instances, np.random.default_rng(args.map_seed))
    problems = [sampler.sample() for _ in range(args.maps)]
    rng = np.random.default_rng(args.seed)
    placements = [[("random", S) for S in draw_placements(inst, B, args.placements, rng)] for inst, B in problems]
    if args.checkpoint:
        for found, S in zip(placements, network_placements(find(args.checkpoint), problems)):
            if all(S != other for _, other in found):
                found.append(("network", S))

    settings = {**CONTROLLER_DEFAULTS, **oracle_train}
    long_train = {**oracle_train, "n_iterations": int(round(args.long_factor * settings["n_iterations"])),
                  "patience": int(round(args.long_factor * settings["patience"])),
                  "min_improvement": settings["min_improvement"] / 100}
    prunes = settings["prune_tau"] > 0.0

    rows, tasks, slots = [], [], []
    for (inst, B), found in zip(problems, placements):
        n_controllers = inst.mdp["n_actions"] ** (B + 1)
        for kind, S in found:
            row = dict(map=inst.name, id=inst.id, n_states=inst.n_states, B=B, kind=kind, sensors=list(S),
                       c_full=full_observability_cost(inst.mdp), restarts=[None] * args.restarts,
                       restart_valid=[None] * args.restarts)
            base = dict(mdp=inst.mdp, sensors=S, init_seed=None, init_std=args.init_std)
            jobs = [("oracle", None, dict(base, train=oracle_train)), ("long", None, dict(base, train=long_train))]
            jobs += [("restarts", i, dict(base, train=oracle_train, init_seed=[args.seed, len(rows), i]))
                     for i in range(args.restarts)]
            if prunes:
                jobs.append(("no_prune", None, dict(base, train={**oracle_train, "prune_tau": 0.0})))
            if n_controllers <= args.max_deterministic:
                jobs.append(("deterministic", None, dict(mdp=inst.mdp, sensors=S, deterministic=True)))
            for key, index, task in jobs:
                tasks.append(task)
                slots.append((row, key, index))
            rows.append(row)
    maps = [dict(map=inst.name, id=inst.id, n_states=inst.n_states, B=B, c_full=full_observability_cost(inst.mdp))
            for inst, B in problems]
    for (inst, _), record in zip(problems, maps):
        tasks.append(dict(mdp=inst.mdp, sensors=tuple(inst.nongoal_nodes), init_seed=None, train=oracle_train))
        slots.append((record, "full_sensors", None))

    print(f"{env}: {len(problems)} maps (map seed {args.map_seed}), {len(rows)} placements, {len(tasks)} controllers "
          f"on {workers} workers\noracle: {oracle_train}\nlong run: n_iterations {long_train['n_iterations']}, "
          f"patience {long_train['patience']}, min_improvement {long_train['min_improvement']:g}; "
          f"restarts: {args.restarts} with logits ~ N(0, {args.init_std:g})", flush=True)
    started = time.perf_counter()
    for (target, key, index), result in zip(slots, run_tasks(tasks, workers)):
        if index is None:
            target[key] = result
        else:
            target[key][index] = result["cost"]
            target["restart_valid"][index] = result["valid"]
    for record in maps:
        cost = record.pop("full_sensors")["cost"]
        record.update(full_sensors_cost=cost, r_full_sensors=record["c_full"] / cost if math.isfinite(cost) else 0.0)
    seconds = time.perf_counter() - started

    summary = summarize(rows, maps)
    print(f"{len(tasks)} controllers in {seconds:.0f}s\n\n{report(summary, args.restarts)}")

    out.parent.mkdir(parents=True, exist_ok=True)
    json_path, png_path = out.with_name(out.name + ".json"), out.with_name(out.name + ".png")
    settings_out = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    json_path.write_text(json.dumps(jsonable(dict(
        environment=env, instances=cfg.instances, oracle_train=oracle_train, long_train=long_train,
        settings=settings_out, seconds=round(seconds, 1), summary=summary, maps=maps, placements=rows)), indent=1))
    fig = plot(f"The FSC oracle as a local optimiser: {env}, {len(problems)} maps, {len(rows)} placements, "
               f"{args.restarts} restarts each", rows)
    fig.savefig(png_path, dpi=150, facecolor=SURFACE)
    print(f"\nwritten to {json_path} and {png_path}")


if __name__ == "__main__":
    main()
