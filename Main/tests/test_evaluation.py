import math

import numpy as np
import pytest
import torch

import Main.Train.Train as T
from Main.Finite_state_controller import FiniteStateController, build_chain, expected_cost, solve_chain, train
from Main.Sensor_selection import Exphormer, ExphormerConfig
from Main.tests.Evaluate_runs import evaluate_problems, feature_set, paired, random_placements, summarize
from Main.tests.FSC_local_optimum import checked_cost, distinct_optima, gap_stats, placement_ssp, run_task

ORACLE = dict(prune_tau=0.01)
SLIP = dict(mean=0.8, std=0.1, alpha=1.0)


def task(inst: T.Instance, sensors, **more) -> dict:
    return dict(mdp=inst.mdp, sensors=tuple(sensors), init_seed=None, init_std=1.0, train=ORACLE, **more)


def test_run_task_is_the_oracle():
    inst = T.make_instance("maze", 4, "random", 3, 0.4, 3)
    for sensors in [(2, 7), (), (1, 5, 9)]:
        result = run_task(task(inst, sensors))
        assert result["reported"] == T.fsc_cost(inst.mdp, sensors, ORACLE)
        assert result["valid"] and result["cost"] == result["reported"]


def simulated_cost(fsc: FiniteStateController, ssp, episodes: int, rng: np.random.Generator) -> tuple[float, float]:
    policies = np.exp(fsc.logits - fsc.logits.max(axis=1, keepdims=True))
    policies /= policies.sum(axis=1, keepdims=True)
    steps = np.zeros(episodes)
    for episode in range(episodes):
        s = int(rng.choice(ssp.initial_states))
        node = fsc.start_node(ssp.observe(s))
        while s not in ssp.terminal_states:
            successors, probs = ssp.transitions[s, int(rng.choice(fsc.n_actions, p=policies[node]))]
            s = int(rng.choice(successors, p=probs))
            node = fsc.next_node(node, ssp.observe(s))
            steps[episode] += 1
    return float(steps.mean()), float(steps.std(ddof=1) / math.sqrt(episodes))


@pytest.mark.parametrize("action_prob", [None, SLIP])
def test_the_exact_cost_is_what_episodes_cost(action_prob):
    inst = T.make_instance("maze", 4, "random", 3, 0.4, 3, action_prob)
    ssp = placement_ssp(inst.mdp, (2, 7))
    fsc = FiniteStateController(ssp)
    train(fsc, ssp, **ORACLE)
    cost, valid = checked_cost(fsc, ssp)
    mean, se = simulated_cost(fsc, ssp, 4000, np.random.default_rng(0))
    assert valid and cost == expected_cost(fsc, ssp)
    assert abs(mean - cost) < 4 * se


@pytest.mark.xfail(reason="agent.solve_chain trusts a solve by J's estimated error alone, which nonsense can pass "
                          "once a policy is deterministic to 1e-20: cost-to-go values come out negative",
                   strict=False)
def test_a_trusted_solve_has_no_impossible_cost_to_go():
    inst = T.parse_instance("maze7x5:13@6654555381862859274~0.4221")
    ssp = placement_ssp(inst.mdp, (0, 2, 5, 9, 21, 26))
    fsc = FiniteStateController(ssp)
    train(fsc, ssp, **dict(ORACLE, n_iterations=3000, min_improvement=0.0))
    solution = solve_chain(build_chain(fsc, ssp), fsc.logits)
    assert solution is None or solution.values.min() >= 1.0


@pytest.mark.parametrize("action_prob", [None, SLIP])
def test_a_sensor_on_every_state_reaches_full_observability(action_prob):
    for seed in (1, 2, 3):
        inst = T.make_instance("maze", 4, "random", seed, 0.4, 3, action_prob)
        c_full = T.full_observability_cost(inst.mdp)
        cost = run_task(task(inst, inst.nongoal_nodes))["cost"]
        assert c_full * (1 - 1e-9) <= cost <= c_full * 1.01


def test_a_blind_line_reaches_its_optimum():
    inst = T.make_instance("line", 9, 0)
    cost = run_task(task(inst, ()))["cost"]
    assert cost == pytest.approx(T.full_observability_cost(inst.mdp), rel=1e-3)


def test_the_oracle_is_no_worse_than_the_best_deterministic_controller():
    compared = 0
    for seed in (1, 2, 3, 4):
        inst = T.make_instance("maze", 3, "random", seed, 0.3, 3, SLIP)
        sensors = inst.nongoal_nodes[::3][:2]
        best = run_task(dict(mdp=inst.mdp, sensors=tuple(sensors), deterministic=True))["cost"]
        if math.isfinite(best):
            compared += 1
            assert run_task(task(inst, sensors))["cost"] <= best * 1.01
    assert compared >= 2


def test_gap_stats_and_distinct_optima():
    s = gap_stats([10.0, 10.5, math.inf, 20.0], [10.0, 10.0, 10.0, 10.0])
    assert (s["n"], s["stuck"]) == (4, 1)
    assert s["mean_gap"] == pytest.approx((0.0 + 0.05 + 1.0) / 3)
    assert s["max_gap"] == pytest.approx(1.0)
    assert s["within"] == {"0.001": 0.25, "0.01": 0.25, "0.05": 0.5}
    assert distinct_optima([10.0, 10.05, 10.2, 12.0, math.inf]) == 3
    assert distinct_optima([math.inf]) == 0


@pytest.fixture(scope="module")
def scored():
    torch.manual_seed(0)
    arch = ExphormerConfig(dim_hidden=8, n_heads=2, layers=1)
    frozen = T.FrozenNet(Exphormer(arch), T.InputBuilder(arch, 0))
    problems = [(T.make_instance("maze", 3, "random", seed, 0.4, 3), 2) for seed in (1, 2, 3)]
    with T.Oracle(None, 0, dict(n_iterations=100)) as oracle:
        rows, ranks = evaluate_problems(frozen, problems, oracle, k=6, n_random=4, seed=0)
        again, _ = evaluate_problems(frozen, problems, oracle, k=0, n_random=4, seed=0)
        r = {(inst.id, tuple(sorted(S))): oracle.rewards(inst, [S])[0]
             for (inst, B), row in zip(problems, rows) for S in [row["greedy_sensors"], row["top_sensors"]]}
    return problems, rows, ranks, again, r


def test_evaluate_problems_rows(scored):
    problems, rows, ranks, again, r = scored
    for (inst, B), row, greedy_only in zip(problems, rows, again):
        assert (row["id"], row["B"]) == (inst.id, B)
        assert len(row["greedy_sensors"]) == len(row["top_sensors"]) == B
        assert row["greedy_r"] == r[inst.id, tuple(row["greedy_sensors"])]
        assert row["top_r"] == r[inst.id, tuple(row["top_sensors"])]
        assert 0.0 <= row["random_r"] <= row["random_best_r"] <= 1.0
        assert row["greedy_r"] <= row["top_r"] <= 1.0
        assert 1 <= row["top_scored"] <= 6
        assert "top_r" not in greedy_only
        assert (greedy_only["greedy_r"], greedy_only["random_r"]) == (row["greedy_r"], row["random_r"])
    assert set(ranks) == {"top1_share", "winner_rank"}


def test_summarize_and_paired(scored):
    _, rows, ranks, again, _ = scored
    s = summarize(rows, ranks, 6)
    assert s["maps"] == 3 and s["k"] == 6
    assert s["greedy_r"] == pytest.approx(np.mean([row["greedy_r"] for row in rows]))
    assert {"greedy_r_se", "greedy_r_by_n", "top_r", "random_r", "random_best_r", "top1_share"} <= set(s)
    assert "top_r" not in summarize(again)
    d = paired(rows, rows, "greedy_r")
    assert (d["n"], d["mean"], d["wins"], d["losses"]) == (3, 0.0, 0, 0)
    shifted = [dict(row, greedy_r=row["greedy_r"] + 0.1) for row in rows]
    assert paired(shifted, rows[:2], "greedy_r")["mean"] == pytest.approx(0.1)
    assert paired(rows, rows[:1], "greedy_r") is None


def test_random_placements_are_the_same_for_every_network():
    inst = T.make_instance("maze", 4, "random", 3, 0.4, 3)
    sets = random_placements(inst, 3, 5, 0)
    assert sets == random_placements(inst, 3, 5, 0)
    assert sets != random_placements(inst, 3, 5, 1)
    assert all(len(S) == 3 and S <= set(inst.nongoal_nodes) for S in sets)


def test_feature_set_names():
    assert feature_set("grp_slippery_cube_atomic_s0", "slippery_cube") == "atomic"
    assert feature_set("grp_maze_maximum_s12", "maze") == "maximum"
    assert feature_set("episodes_per_iter_1024_2", "maze") == "episodes_per_iter_1024_2"
