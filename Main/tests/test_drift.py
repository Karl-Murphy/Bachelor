import numpy as np
import pytest
import torch

from Main.Finite_state_controller import MDP, optimal_costs
from Main.maps.MDP_Generator import Generator
from Main.Sensor_selection.drift import PURE_ACTIONS, SOLVE_FEATURES, drift_cache, drift_features, solve_drift_quantities
from Main.Sensor_selection.mdp_graph import DRIFT_START, NODE_FEATURE_COLUMNS, action_transitions, mdp_to_graph


def with_goal(mdp: dict, goal: int) -> dict:
    return {**mdp, "terminal_states": frozenset({goal}),
            "initial_states": np.setdiff1d(np.arange(mdp["n_states"]), [goal])}


def slip_line(n: int, goal: int, p: float) -> dict:
    transitions = {}
    for s in range(n):
        for a, t in ((0, max(s - 1, 0)), (1, min(s + 1, n - 1))):
            transitions[s, a] = ([t], [1.0]) if t == s else ([t, s], [p, 1.0 - p])
    return with_goal(dict(n_states=n, n_actions=2, transitions=transitions), goal)


def cache_of(mdp: dict, drifts=("uniform",)):
    return drift_cache(mdp, action_transitions(mdp), optimal_costs(MDP(**mdp)), drifts)


def direct(P: np.ndarray, T: np.ndarray, c: np.ndarray, sensors) -> dict:
    sensors = np.asarray(sorted(sensors), dtype=int)
    D = np.setdiff1d(T, sensors)
    N = np.linalg.inv(np.eye(len(D)) - P[np.ix_(D, D)])
    W = N @ (1.0 + P[np.ix_(D, sensors)] @ c[sensors])
    return dict(D=D, diag=N.diagonal(), colsum=N.sum(axis=0), W=W,
                H=N.sum(axis=0) / N.diagonal(), J=(W.sum() + c[sensors].sum()) / len(T))


@pytest.fixture
def maze():
    return Generator(25, 1, 4, "maze", seed=3, wall_prob=0.5)


def test_schur_matches_direct(maze):
    cache = cache_of(maze)
    drift = cache.solve["uniform"]
    for sensors in ([], [6], [1, 12, 18], [0, 4, 9, 13, 22]):
        sensors = np.setdiff1d(sensors, list(maze["terminal_states"]))
        q = solve_drift_quantities(drift, cache.T, cache.v_star, sensors)
        d = direct(drift.P, cache.T, cache.v_star, sensors)
        np.testing.assert_array_equal(q["D"], d["D"])
        for key in ("diag", "colsum", "W", "J"):
            np.testing.assert_allclose(q[key], d[key], rtol=1e-10, atol=1e-10)


def test_catch_gain_is_the_drop_in_J(maze):
    cache = cache_of(maze)
    drift = cache.solve["uniform"]
    sensors = np.setdiff1d([1, 12, 18], list(maze["terminal_states"]))
    q = solve_drift_quantities(drift, cache.T, cache.v_star, sensors)
    for v, gain in zip(q["D"], q["catch_gain"]):
        after = direct(drift.P, cache.T, cache.v_star, list(sensors) + [v])["J"]
        assert abs(q["J"] - after - gain) < 1e-10


@pytest.mark.parametrize("sensors", [[], [3]])
def test_path_tracing_matches_chain(sensors):
    mdp = slip_line(8, 7, p=0.7)
    cache = cache_of(mdp)
    x = drift_features(cache, sensors)
    D = np.setdiff1d(cache.T, sensors)
    P_right = action_transitions(mdp)[1]
    steps = np.linalg.solve(np.eye(len(D)) - P_right[np.ix_(D, D)], np.ones(len(D)))
    np.testing.assert_allclose(np.expm1(x[D, 2 * PURE_ACTIONS + 1]), steps, rtol=1e-10)


def test_line_sanity():
    mdp = with_goal(Generator(15, 1, 2, "line"), 7)
    cache = cache_of(mdp)
    x = drift_features(cache, [])
    assert x[0, 0] == pytest.approx(0.5)

    P_left = action_transitions(mdp)[0]
    q = direct(P_left, cache.T, cache.v_star, [0])
    gain = q["H"] * (q["W"] - cache.v_star[q["D"]]) / len(cache.T)
    for v, g in zip(q["D"], gain):
        assert g == pytest.approx(q["J"] - direct(P_left, cache.T, cache.v_star, [0, v])["J"], abs=1e-10)
    best = q["D"][gain == gain.max()]
    assert set(best) <= {3, 4} and gain.max() == pytest.approx(12 / 7)
    assert q["J"] - gain.max() == pytest.approx(37 / 7)


def test_deterministic_and_finite(maze):
    graphs = [mdp_to_graph(maze, [2, 7], 1, 3) for _ in range(2)]
    assert torch.equal(graphs[0].x, graphs[1].x)
    x = graphs[0].x
    assert torch.isfinite(x).all()
    goal_or_sensor = [2, 7, *maze["terminal_states"]]
    assert (x[goal_or_sensor, DRIFT_START:] == 0).all()
    assert x[:, NODE_FEATURE_COLUMNS["fsc_occupancy"]].abs().sum() > 0


def test_switching_off_the_solve_drifts(maze):
    x = mdp_to_graph(maze, [2], 1, 2, drifts=()).x
    solve = slice(DRIFT_START + 3 * PURE_ACTIONS + 2, DRIFT_START + 3 * PURE_ACTIONS + 2 + 2 * SOLVE_FEATURES)
    assert (x[:, solve] == 0).all()
    assert x[:, NODE_FEATURE_COLUMNS["drift_pass_max"]].abs().sum() > 0
