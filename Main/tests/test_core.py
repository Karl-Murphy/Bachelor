import numpy as np
import pytest
import torch

import Main.Train.Train as T
from Main.Finite_state_controller.agent import FiniteStateController, build_chain, expected_cost, solve_chain
from Main.Finite_state_controller.environment import SSP
from Main.Sensor_selection import Exphormer, ExphormerConfig
from Main.Sensor_selection.extra_features import EXTRA_FEATURES
from Main.Sensor_selection.mdp_graph import NODE_FEATURE_COLUMNS, NODE_FEATURES, mdp_to_graph, node_feature_columns

TRAIN_KWARGS = dict(n_iterations=50)


def small_maze(seed: int = 3) -> T.Instance:
    return T.make_instance("maze", 4, "random", seed, 0.4, 3)


def slip_maze_ssp(sensors=(2, 7)) -> SSP:
    mdp = small_maze().mdp
    transitions = {}
    for (s, a), (succ, _) in mdp["transitions"].items():
        t = succ[0]
        transitions[s, a] = ([t], [1.0]) if t == s else ([t, s], [0.8, 0.2])
    obs = np.zeros(mdp["n_states"], dtype=int)
    obs[list(sensors)] = np.arange(1, len(sensors) + 1)
    return SSP(**{**mdp, "transitions": transitions}, obs=obs)


def finite_difference_check(fsc, ssp, entries, h=1e-5):
    chain = build_chain(fsc, ssp)
    solution = solve_chain(chain, fsc.logits)
    assert solution is not None
    for node, a in entries:
        saved = fsc.logits[node, a]
        fsc.logits[node, a] = saved + h
        up = solve_chain(chain, fsc.logits).cost
        fsc.logits[node, a] = saved - h
        down = solve_chain(chain, fsc.logits).cost
        fsc.logits[node, a] = saved
        numeric = (up - down) / (2 * h)
        assert solution.gradient[node, a] == pytest.approx(numeric, rel=1e-4, abs=1e-6), (node, a)
    return solution


def test_gradient_matches_finite_differences():
    ssp = slip_maze_ssp()
    fsc = FiniteStateController(ssp)
    fsc.logits[:] = np.random.default_rng(0).normal(size=fsc.logits.shape)
    solution = finite_difference_check(fsc, ssp, [(n, a) for n in range(fsc.n_nodes) for a in range(fsc.n_actions)])
    assert solution.cost == pytest.approx(expected_cost(fsc, ssp))


def test_gradient_with_a_pruned_action():
    ssp = slip_maze_ssp()
    fsc = FiniteStateController(ssp)
    fsc.logits[:] = np.random.default_rng(1).normal(size=fsc.logits.shape)
    fsc.logits[1, 0] = -np.inf
    solution = finite_difference_check(fsc, ssp, [(n, a) for n in range(fsc.n_nodes)
                                                  for a in range(fsc.n_actions) if (n, a) != (1, 0)])
    assert solution.gradient[1, 0] == 0.0


def test_placement_key_round_trip():
    inst = small_maze()
    for S in [(), (0,), (1, 5, 11)]:
        assert T.decode_placement(T.placement_key(inst, S)) == (inst.id, tuple(sorted(S)))


def placements(inst: T.Instance, n: int) -> list[frozenset[int]]:
    rng = np.random.default_rng(0)
    out = []
    while len(out) < n:
        S = frozenset(int(v) for v in rng.choice(inst.nongoal_nodes, 2, replace=False))
        if S not in out:
            out.append(S)
    return out


def test_oracle_backlog_dedupes_and_scores_like_in_process(monkeypatch):
    monkeypatch.setattr(T, "MAX_IN_FLIGHT", 3)
    inst = small_maze()
    sets = placements(inst, 10)
    with T.Oracle(None, 0, TRAIN_KWARGS) as direct:
        expected = direct.rewards(inst, sets)
    with T.Oracle(None, 2, TRAIN_KWARGS) as oracle:
        keys = oracle.request([(inst, S) for S in sets + sets[:4]])
        assert len(oracle._running) == 3 and oracle.pending() == 10
        again = oracle.request([(inst, S) for S in sets[2:6]])
        assert oracle.calls == 10 and oracle.pending() == 10
        remaining = set(keys)
        while remaining:
            remaining.difference_update(oracle.wait())
        assert oracle.pending() == 0
        assert [oracle.scores[k] for k in keys[:10]] == pytest.approx(expected)
        assert all(k in oracle.scores for k in again)
        assert oracle.calls == 10


def test_extra_features_leave_the_fixed_ones_alone():
    inst, S = small_maze(), [1, 6]
    names = tuple(EXTRA_FEATURES)
    base = mdp_to_graph(inst.mdp, S, 1, 3)
    extra = mdp_to_graph(inst.mdp, S, 1, 3, extra=names)
    assert base.x.shape[1] == NODE_FEATURES
    assert torch.equal(extra.x[:, :NODE_FEATURES], base.x)
    columns = node_feature_columns(names)
    assert extra.x.shape[1] == max(c for cols in columns.values() for c in cols) + 1
    assert torch.isfinite(extra.x).all()
    for name in ("coverage_gain",):
        col = columns[name][0]
        assert (extra.x[inst.goals + S, col] == 0).all()


def test_drop_features_shrink_the_encoders():
    full = Exphormer(ExphormerConfig(dim_hidden=8, n_heads=2, layers=1))
    dropped = Exphormer(ExphormerConfig(dim_hidden=8, n_heads=2, layers=1,
                                        drop_features=("return_prob", "spd_log", "closer")))
    assert full.node_encoder.linear.in_features - dropped.node_encoder.linear.in_features == len(
        NODE_FEATURE_COLUMNS["return_prob"]) + 1
    assert full.edge_encoder.linear.in_features - dropped.edge_encoder.linear.in_features == 1
    with pytest.raises(ValueError):
        ExphormerConfig(drop_features=("no_such_feature",))
    with pytest.raises(ValueError):
        ExphormerConfig(extra_features=("no_such_feature",))


def test_drift_train_default_keeps_the_old_features():
    inst = small_maze()
    old = mdp_to_graph(inst.mdp, [1], 2, 3, drifts=("fsc",))
    same = mdp_to_graph(inst.mdp, [1], 2, 3, drifts=("fsc",), drift_train=None)
    assert torch.equal(old.x, same.x)
    other = mdp_to_graph(inst.mdp, [1], 2, 3, drifts=("fsc",), drift_train=dict(n_iterations=1000, prune_tau=0.01))
    assert torch.isfinite(other.x).all()


def test_train_config_sets_drift_train_to_the_oracle_settings():
    cfg = T.TrainConfig(oracle_train=dict(n_iterations=7), seed=0)
    assert cfg.model["drift_train"] == dict(n_iterations=7)
    cfg = T.TrainConfig(oracle_train=dict(n_iterations=7), model=dict(drift_train=None), seed=0)
    assert cfg.model["drift_train"] is None
