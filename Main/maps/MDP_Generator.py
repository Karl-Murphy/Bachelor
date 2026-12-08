import math

import numpy as np


GRID_MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))
CUBE_MOVES = tuple((0, *move) for move in GRID_MOVES) + ((-1, 0, 0), (1, 0, 0))
DELAUNAY_BEARINGS = tuple(math.pi / 4 * k for k in (4, 0, 2, -2, 3, 1, -3, -1))
DELAUNAY_ACTIONS = len(DELAUNAY_BEARINGS)


def Generator(
        n_states: int,
        n_goals: int,
        n_actions: int,
        topology: str,
        seed: int | None = None,
        wall_prob: float = 0.5,
        width: int | None = None,
        action_prob: dict | None = None,
        height: int | None = None,
) -> dict:
    if not 0 < n_goals < n_states:
        raise ValueError(f"n_goals must lie in [1, n_states), got {n_goals}")
    if not 0.0 <= wall_prob <= 1.0:
        raise ValueError(f"wall_prob must lie in [0, 1], got {wall_prob}")

    rng = np.random.default_rng(seed)

    if topology == "line":
        _check_n_actions(n_actions, 2, topology)
        transitions = dict()
        for s in range(n_states):
            transitions[s, 0] = ([max(s - 1, 0)], [1.0])
            transitions[s, 1] = ([min(s + 1, n_states - 1)], [1.0])

    elif topology in ("grid", "maze"):
        _check_n_actions(n_actions, 4, topology)
        if width is None:
            width = math.isqrt(n_states)
            if width * width != n_states:
                raise ValueError(f"{topology} topology needs a square number of states, got {n_states}")
        elif width <= 0 or n_states % width:
            raise ValueError(f"{topology} topology needs n_states to be a multiple of width, "
                             f"got {n_states} and {width}")
        height = n_states // width
        walls = _maze_walls(width, height, wall_prob, rng) if topology == "maze" else set()
        transitions = _grid_transitions(width, height, walls)

    elif topology == "cube":
        _check_n_actions(n_actions, 6, topology)
        if width is None and height is None:
            width = round(n_states ** (1 / 3))
            if width ** 3 != n_states:
                raise ValueError(f"{topology} topology needs a cube number of states, got {n_states}")
        width = width or height
        height = height or width
        if width <= 0 or height <= 0 or n_states % (width * height):
            raise ValueError(f"{topology} topology needs n_states to be a multiple of width * height, "
                             f"got {n_states}, {width} and {height}")
        depth = n_states // (width * height)
        walls = _lattice_walls(cube_edges(width, height, depth), n_states, wall_prob, rng)
        transitions = cube_transitions(width, height, depth, walls)

    elif topology == "delaunay":
        _check_n_actions(n_actions, DELAUNAY_ACTIONS, topology)
        points = rng.random((n_states, 2))
        edges = _thin_edges(delaunay_edges(points), n_states, wall_prob, DELAUNAY_ACTIONS, rng)
        transitions = compass_transitions(points, edges)

    else:
        raise ValueError(f"Unknown topology {topology!r}, expected 'line', 'grid', 'maze', 'cube' or 'delaunay'")

    goals = rng.choice(n_states, size=n_goals, replace=False)
    if action_prob is not None:
        transitions = noisy_transitions(transitions, n_states, n_actions, rng, **action_prob)
    return dict(
        n_states=n_states,
        n_actions=n_actions,
        transitions=transitions,
        initial_states=np.setdiff1d(np.arange(n_states), goals),
        terminal_states=frozenset(int(g) for g in goals),
    )


def noisy_transitions(transitions: dict, n_states: int, n_actions: int, rng: np.random.Generator,
                      mean: float, std: float, alpha: float = 1.0) -> dict:
    if not 0.0 <= mean <= 1.0:
        raise ValueError(f"action_prob mean must lie in [0, 1], got {mean}")
    if std < 0.0:
        raise ValueError(f"action_prob std must be >= 0, got {std}")
    if alpha <= 0.0:
        raise ValueError(f"action_prob alpha must be > 0, got {alpha}")
    n_pairs = n_states * n_actions
    p = rng.normal(mean, std, size=n_pairs) if std > 0 else np.full(n_pairs, float(mean))
    outside = (p < 0.0) | (p > 1.0)
    while outside.any():
        p[outside] = rng.normal(mean, std, size=int(outside.sum()))
        outside = (p < 0.0) | (p > 1.0)
    weights = rng.dirichlet(np.full(n_actions - 1, float(alpha)), size=n_pairs) if n_actions > 1 else None

    noisy = dict()
    for i, (s, a) in enumerate((s, a) for s in range(n_states) for a in range(n_actions)):
        mass = {int(transitions[s, a][0][0]): float(p[i])}
        others = [b for b in range(n_actions) if b != a]
        for b, w in zip(others, weights[i] if weights is not None else ()):
            t = int(transitions[s, b][0][0])
            mass[t] = mass.get(t, 0.0) + (1.0 - float(p[i])) * float(w)
        kept = [(t, q) for t, q in mass.items() if q > 0.0]
        total = sum(q for _, q in kept)
        noisy[s, a] = ([t for t, _ in kept], [q / total for _, q in kept])
    return noisy


def _check_n_actions(n_actions: int, expected: int, topology: str) -> None:
    if n_actions != expected:
        raise ValueError(f"{topology} topology needs {expected} actions, got {n_actions}")


def _grid_transitions(width: int, height: int, walls: set[tuple[int, int]]) -> dict:
    transitions = dict()
    for s in range(width * height):
        row, col = divmod(s, width)
        for a, (d_row, d_col) in enumerate(GRID_MOVES):
            r, c = row + d_row, col + d_col
            s_next = r * width + c
            blocked = not (0 <= r < height and 0 <= c < width) or (min(s, s_next), max(s, s_next)) in walls
            transitions[s, a] = ([s if blocked else s_next], [1.0])
    return transitions


def cube_transitions(width: int, height: int, depth: int, walls: set[tuple[int, int]]) -> dict:
    transitions = dict()
    layer = width * height
    for s in range(layer * depth):
        z, rest = divmod(s, layer)
        row, col = divmod(rest, width)
        for a, (d_z, d_row, d_col) in enumerate(CUBE_MOVES):
            zz, r, c = z + d_z, row + d_row, col + d_col
            s_next = (zz * height + r) * width + c
            blocked = (not (0 <= zz < depth and 0 <= r < height and 0 <= c < width)
                       or (min(s, s_next), max(s, s_next)) in walls)
            transitions[s, a] = ([s if blocked else s_next], [1.0])
    return transitions


def cube_edges(width: int, height: int, depth: int) -> list[tuple[int, int]]:
    layer = width * height
    n = layer * depth
    edges = [(s, s + 1) for s in range(n) if s % width < width - 1]
    edges += [(s, s + width) for s in range(n) if (s % layer) // width < height - 1]
    edges += [(s, s + layer) for s in range(n - layer)]
    return edges


def delaunay_points(n_states: int, seed: int | None) -> np.ndarray:
    return np.random.default_rng(seed).random((n_states, 2))


def delaunay_edges(points: np.ndarray) -> list[tuple[int, int]]:
    n = len(points)
    if n < 4:
        return [(a, b) for a in range(n) for b in range(a + 1, n)]
    from scipy.spatial import Delaunay
    simplices = Delaunay(points, qhull_options="QJ").simplices
    edges = {(int(min(a, b)), int(max(a, b))) for tri in simplices for a, b in ((tri[0], tri[1]), (tri[1], tri[2]),
                                                                                  (tri[0], tri[2]))}
    return sorted(edges)


def compass_transitions(points: np.ndarray, edges: list[tuple[int, int]]) -> dict:
    from scipy.optimize import linear_sum_assignment
    n = len(points)
    neighbours = [[] for _ in range(n)]
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    bearings = np.array(DELAUNAY_BEARINGS)
    transitions = dict()
    for s in range(n):
        target = [s] * DELAUNAY_ACTIONS
        if neighbours[s]:
            d = points[neighbours[s]] - points[s]
            angle = np.arctan2(d[:, 1], d[:, 0])
            gap = np.abs((angle[:, None] - bearings[None, :] + math.pi) % (2 * math.pi) - math.pi)
            rows, cols = linear_sum_assignment(gap)
            for r, a in zip(rows, cols):
                target[a] = neighbours[s][r]
        for a in range(DELAUNAY_ACTIONS):
            transitions[s, a] = ([target[a]], [1.0])
    return transitions


def _thin_edges(edges: list[tuple[int, int]], n: int, thin_prob: float, max_degree: int,
                rng: np.random.Generator) -> list[tuple[int, int]]:
    order = [edges[i] for i in rng.permutation(len(edges))]
    parent = list(range(n))

    def find(s: int) -> int:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    degree = [0] * n
    tree = set()
    for capped in (True, False):
        for a, b in order:
            root_a, root_b = find(a), find(b)
            if root_a != root_b and (not capped or (degree[a] < max_degree and degree[b] < max_degree)):
                parent[root_a] = root_b
                tree.add((a, b))
                degree[a] += 1
                degree[b] += 1
        if len(tree) == n - 1:
            break
    if max(degree, default=0) > max_degree:
        raise ValueError(f"No spanning tree of the triangulation with at most {max_degree} edges per point; "
                         f"use another seed")
    kept = set(tree)
    for a, b in order:
        if (a, b) not in tree and rng.random() >= thin_prob and degree[a] < max_degree and degree[b] < max_degree:
            kept.add((a, b))
            degree[a] += 1
            degree[b] += 1
    return sorted(kept)


def _maze_walls(width: int, height: int, wall_prob: float, rng: np.random.Generator) -> set[tuple[int, int]]:
    edges = [(s, s + 1) for s in range(width * height) if s % width < width - 1]
    edges += [(s, s + width) for s in range(width * (height - 1))]
    return _lattice_walls(edges, width * height, wall_prob, rng)


def _lattice_walls(edges: list[tuple[int, int]], n: int, wall_prob: float,
                   rng: np.random.Generator) -> set[tuple[int, int]]:
    parent = list(range(n))

    def find(s: int) -> int:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    walls = set()
    for i in rng.permutation(len(edges)):
        a, b = edges[i]
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b
        elif rng.random() < wall_prob:
            walls.add((a, b))
    return walls
