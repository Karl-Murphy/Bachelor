from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .environment import ALIASED_OBS, MDP, SSP

J_TOLERANCE = 1e-6


class FiniteStateController:
    def __init__(self, mdp: MDP):
        self.n_nodes = mdp.n_obs
        self.n_actions = mdp.n_actions
        self.logits = np.zeros((self.n_nodes, self.n_actions))
        self.values = np.full(self.n_nodes, np.nan)

        self.active = np.ones(self.n_nodes, dtype=bool)
        if isinstance(mdp, SSP):
            self.active[ALIASED_OBS] = False

        self.optimal = optimal_costs(mdp)

    def is_sensor(self, obs: int) -> bool:
        return bool(self.active[obs])

    def next_node(self, node: int, obs: int) -> int:
        return obs if self.is_sensor(obs) else node

    def start_node(self, obs: int) -> int:
        return self.next_node(ALIASED_OBS, obs)

    def policy(self, node: int) -> np.ndarray:
        return _softmax(self.logits[node])


def optimal_costs(mdp: MDP, tol: float = 1e-9, max_iter: int = 100_000) -> np.ndarray:
    n_s, n_a = mdp.n_states, mdp.n_actions

    rows, next_states, probs = [], [], []
    for (s, a), (successors, p) in mdp.transitions.items():
        for s_next, prob in zip(successors, p):
            if prob > 0.0:
                rows.append(s * n_a + a)
                next_states.append(s_next)
                probs.append(prob)
    rows, next_states, probs = np.array(rows), np.array(next_states), np.array(probs, dtype=float)

    terminal = np.zeros(n_s, dtype=bool)
    terminal[list(mdp.terminal_states)] = True

    costs = np.zeros(n_s)
    for _ in range(max_iter):
        q = np.bincount(rows, weights=probs * costs[next_states], minlength=n_s * n_a).reshape(n_s, n_a)
        new_costs = np.where(terminal, costs, 1.0 + q.min(axis=1))
        converged = np.all(np.abs(new_costs - costs) < tol)
        costs = new_costs
        if converged:
            break
    return costs


def expected_cost(fsc: FiniteStateController, mdp: MDP, greedy: bool = False) -> float:
    try:
        chain = build_chain(fsc, mdp, greedy)
    except ValueError:
        return np.inf
    solution = solve_chain(chain, fsc.logits, greedy)
    return np.inf if solution is None else solution.cost


@dataclass
class PairChain:
    states: np.ndarray
    nodes: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    actions: np.ndarray
    probs: np.ndarray
    stay: np.ndarray
    leave: np.ndarray
    start_weights: np.ndarray
    n_nodes: int
    n_actions: int
    csc_indptr: np.ndarray
    csc_indices: np.ndarray
    csc_pos: np.ndarray

    @property
    def n_pairs(self) -> int:
        return len(self.states)


@dataclass
class ChainSolution:
    cost: float
    values: np.ndarray
    visits: np.ndarray
    gradient: np.ndarray


def build_chain(fsc: FiniteStateController, mdp: MDP, greedy: bool = False) -> PairChain:
    index: dict[tuple[int, int], int] = {}
    stack = []

    def visit(s: int, node: int) -> int:
        if (s, node) not in index:
            index[s, node] = len(index)
            stack.append((s, node))
        return index[s, node]

    starts = [visit(int(s), fsc.start_node(mdp.observe(s)))
              for s in mdp.initial_states if s not in mdp.terminal_states]
    rows, cols, actions, probs = [], [], [], []
    loops, exits = [], []
    while stack:
        s, node = stack.pop()
        i = index[s, node]
        allowed = [int(np.argmax(fsc.logits[node]))] if greedy else np.flatnonzero(np.isfinite(fsc.logits[node]))
        for a in allowed:
            for s_next, p in zip(*mdp.transitions[s, a]):
                if p <= 0.0:
                    continue
                if s_next in mdp.terminal_states:
                    exits.append((i, a, p))
                    continue
                j = visit(int(s_next), fsc.next_node(node, mdp.observe(s_next)))
                if j == i:
                    loops.append((i, a, p))
                    continue
                rows.append(i)
                cols.append(j)
                actions.append(a)
                probs.append(p)

    pairs = list(index)
    predecessors = [[] for _ in pairs]
    for i, j in zip(rows, cols):
        predecessors[j].append(i)
    reaches_goal = np.zeros(len(pairs), dtype=bool)
    frontier = list({i for i, _, _ in exits})
    reaches_goal[frontier] = True
    while frontier:
        for i in predecessors[frontier.pop()]:
            if not reaches_goal[i]:
                reaches_goal[i] = True
                frontier.append(i)
    if not reaches_goal.all():
        s, node = pairs[int(np.flatnonzero(~reaches_goal)[0])]
        raise ValueError(f"No action sequence leads from state {s} (in node {node}) to the goal, "
                         f"so every controller has infinite expected cost")

    def per_pair_action(entries: list[tuple[int, int, float]]) -> np.ndarray:
        out = np.zeros((len(pairs), mdp.n_actions))
        if entries:
            i, a, p = (np.array(column) for column in zip(*entries))
            np.add.at(out, (i, a), p)
        return out

    rows, actions, probs = np.array(rows, dtype=int), np.array(actions, dtype=int), np.array(probs, dtype=float)
    cols = np.array(cols, dtype=int)
    moves = np.bincount(rows * mdp.n_actions + actions, weights=probs,
                        minlength=len(pairs) * mdp.n_actions).reshape(len(pairs), mdp.n_actions)
    csc_indptr, csc_indices, csc_pos = _csc_pattern(len(pairs), rows, cols)
    return PairChain(
        states=np.array([s for s, _ in pairs], dtype=int),
        nodes=np.array([node for _, node in pairs], dtype=int),
        rows=rows,
        cols=cols,
        actions=actions,
        probs=probs,
        stay=per_pair_action(loops),
        leave=moves + per_pair_action(exits),
        start_weights=np.bincount(np.array(starts, dtype=int), minlength=len(pairs)) / len(mdp.initial_states),
        n_nodes=fsc.n_nodes,
        n_actions=fsc.n_actions,
        csc_indptr=csc_indptr,
        csc_indices=csc_indices,
        csc_pos=csc_pos,
    )


def _csc_pattern(n: int, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entry_rows = np.concatenate([np.arange(n), rows]).astype(np.int64)
    entry_cols = np.concatenate([np.arange(n), cols]).astype(np.int64)
    places, pos = np.unique(entry_cols * n + entry_rows, return_inverse=True)
    indptr = np.zeros(n + 1, dtype=np.intc)
    np.cumsum(np.bincount(places // n, minlength=n), out=indptr[1:])
    return indptr, (places % n).astype(np.intc), pos.ravel()


def solve_chain(chain: PairChain, logits: np.ndarray, greedy: bool = False) -> ChainSolution | None:
    policies = np.eye(chain.n_actions)[np.argmax(logits, axis=1)] if greedy else _softmax(logits)
    n_pairs, n_actions = chain.n_pairs, chain.n_actions
    if n_pairs == 0:
        empty = np.zeros(0)
        return ChainSolution(0.0, empty, empty, np.zeros_like(policies))

    weights = policies[chain.nodes[chain.rows], chain.actions] * chain.probs
    leave = (policies[chain.nodes] * chain.leave).sum(axis=1)
    data = np.bincount(chain.csc_pos, weights=np.concatenate([leave, -weights]),
                       minlength=len(chain.csc_indices))
    system = sparse.csc_matrix((data, chain.csc_indices, chain.csc_indptr), shape=(n_pairs, n_pairs))
    if not data.all():
        system = system.copy()
        system.eliminate_zeros()
    try:
        lu = splu(system)
    except RuntimeError:
        return None
    values = lu.solve(np.ones(n_pairs))
    visits = lu.solve(chain.start_weights, trans="T")
    cost = float(chain.start_weights @ values)
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(visits))):
        return None
    if not abs(visits @ (1.0 - system @ values)) <= J_TOLERANCE * cost:
        return None

    q = 1.0 + chain.stay * values[:, None] + np.bincount(
        chain.rows * n_actions + chain.actions, weights=chain.probs * values[chain.cols],
        minlength=n_pairs * n_actions).reshape(n_pairs, n_actions)
    advantage = visits[:, None] * (q - values[:, None])
    gradient = np.stack([np.bincount(chain.nodes, weights=advantage[:, a], minlength=chain.n_nodes)
                         for a in range(n_actions)], axis=1)
    gradient *= policies
    return ChainSolution(cost, values, visits, gradient)


def train(
        fsc: FiniteStateController,
        mdp: MDP,
        n_iterations: int = 500,
        lr: float = 0.05,
        min_improvement: float = 1e-3,
        patience: int = 25,
        prune_tau: float = 0.0,
        prune_rounds: int = 5,
) -> dict:
    history = {"costs": [], "fallbacks": 0}
    chain = build_chain(fsc, mdp)
    fallbacks, best_cost, best_logits = _descend(fsc, chain, n_iterations, lr, history["costs"], min_improvement,
                                                 patience)
    history["fallbacks"] += fallbacks
    history["stopped_early"] = len(history["costs"]) - 1 < n_iterations
    if np.isfinite(best_cost):
        fsc.logits[:] = best_logits

    history["pruned"] = 0
    for _ in range(prune_rounds) if prune_tau > 0.0 else ():
        pruned = _prune(fsc, mdp, prune_tau)
        if not pruned:
            break
        history["pruned"] += pruned
        chain = build_chain(fsc, mdp)
        fallbacks, best_cost, best_logits = _descend(fsc, chain, n_iterations, lr, history["costs"],
                                                     min_improvement, patience)
        history["fallbacks"] += fallbacks
        if np.isfinite(best_cost):
            fsc.logits[:] = best_logits
    history["n_pairs"] = chain.n_pairs
    solution = solve_chain(chain, fsc.logits)
    if solution is not None:
        _store_values(fsc, mdp, chain, solution)
    return history


def train_options(options: dict | None) -> dict:
    parameters = inspect.signature(train).parameters
    return {key: value for key, value in (options or {}).items() if key in parameters}


def evaluate_placement(mdp: dict, sensors: list[int], **train_kwargs) -> tuple[float, FiniteStateController, SSP]:
    obs = np.zeros(mdp["n_states"], dtype=int)
    obs[sensors] = np.arange(1, len(sensors) + 1)
    ssp = SSP(**mdp, obs=obs)
    fsc = FiniteStateController(ssp)
    train(fsc, ssp, **train_kwargs)
    return expected_cost(fsc, ssp), fsc, ssp


def _descend(
        fsc: FiniteStateController,
        chain: PairChain,
        n_iterations: int,
        lr: float,
        costs: list[float],
        min_improvement: float,
        patience: int,
) -> tuple[int, float, np.ndarray]:
    fallbacks, best_cost, best_logits = 0, np.inf, fsc.logits.copy()
    best_costs = []
    for iteration in range(n_iterations + 1):
        solution = solve_chain(chain, fsc.logits)
        costs.append(np.inf if solution is None else solution.cost)
        if costs[-1] < best_cost:
            best_cost, best_logits = costs[-1], fsc.logits.copy()
        best_costs.append(best_cost)
        converged = (min_improvement > 0.0 and iteration >= patience and np.isfinite(best_cost)
                     and best_cost >= (1.0 - min_improvement) * best_costs[-1 - patience])
        if converged or iteration == n_iterations:
            break
        fallbacks += solution is None
        for node in range(fsc.n_nodes):
            if solution is None:
                kept = np.isfinite(fsc.logits[node])
                log_probs = np.log(np.maximum(fsc.policy(node)[kept], 1e-300))
                direction = np.zeros(fsc.n_actions)
                direction[kept] = log_probs - log_probs.mean()
            else:
                direction = solution.gradient[node]
            norm = np.linalg.norm(direction)
            if norm > 0.0:
                fsc.logits[node] -= lr * direction / norm
    return fallbacks, best_cost, best_logits


def _prune(fsc: FiniteStateController, mdp: MDP, tau: float) -> int:
    cost, pruned = expected_cost(fsc, mdp), 0
    for node in range(fsc.n_nodes):
        probs = fsc.policy(node)
        for a in np.argsort(probs):
            if not 0.0 < probs[a] < tau or np.isfinite(fsc.logits[node]).sum() <= 1:
                continue
            saved = fsc.logits[node, a]
            fsc.logits[node, a] = -np.inf
            new_cost = expected_cost(fsc, mdp)
            if new_cost <= cost:
                cost, pruned = new_cost, pruned + 1
            else:
                fsc.logits[node, a] = saved
    return pruned


def _store_values(fsc: FiniteStateController, mdp: MDP, chain: PairChain, solution: ChainSolution) -> None:
    on_own_sensor = np.array([mdp.observe(s) for s in chain.states], dtype=int) == chain.nodes
    for node in range(fsc.n_nodes):
        if fsc.is_sensor(node):
            weights = (on_own_sensor & (chain.nodes == node)).astype(float)
        else:
            weights = np.where(chain.nodes == node, chain.start_weights, 0.0)
        if weights.sum() > 0.0:
            fsc.values[node] = weights @ solution.values / weights.sum()


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)
