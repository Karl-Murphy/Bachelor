import csv
import re
from fractions import Fraction
from pathlib import Path

import numpy as np

from .worlds import Grid, Line, Maze, World


def _build_world(
        world: str,
        goal: int,
        length: int | None = None,
        width: int | None = None,
        height: int | None = None,
) -> World:
    if world == "line":
        return Line(length, goal)
    if world == "grid":
        return Grid(width, height, goal)
    if world == "maze":
        return Maze(width, height, goal)
    raise ValueError(f"Unknown world {world!r}, expected 'line', 'grid' or 'maze'")


def world_to_mdp(world: World) -> dict:
    n_actions = len(world.actions)
    transitions = {(s, a): ([world.navigate(s, a)], [1.0])
                   for s in range(world.size) for a in range(n_actions)}
    return dict(
        n_states=world.size,
        n_actions=n_actions,
        transitions=transitions,
        initial_states=np.setdiff1d(np.arange(world.size), [world.goal]),
        terminal_states=frozenset({world.goal}),
    )


def load_config(path: str | Path) -> list[dict]:
    instances = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            dims = {key: int(row[key]) for key in ("length", "width", "height") if row[key]}
            key = (row["variant"], row["world"], row["budget"], row["goal"], *dims.items())
            if key not in instances:
                if row["world"] == "line":
                    name = f"L({dims['length']})"
                else:
                    name = f"{row['world'][0].upper()}({dims['width']}x{dims['height']})"
                world = _build_world(row["world"], int(row["goal"]), **dims)
                instances[key] = dict(
                    name=name,
                    variant=row["variant"],
                    budget=int(row["budget"]),
                    goal=int(row["goal"]),
                    thresholds=[],
                    actions=tuple(world.actions),
                    mdp=world_to_mdp(world),
                )
            instances[key]["thresholds"].append(parse_threshold(row["threshold"]))
    return list(instances.values())


def parse_threshold(threshold: str) -> tuple[str, Fraction]:
    match = re.fullmatch(r"\s*(<=|<)\s*(?:Q\(\s*(\d+)\s*[,/]\s*(\d+)\s*\)|Q\(\s*(\d+)\s*\)|(\d+))\s*", threshold)
    if match is None:
        raise ValueError(f"Cannot parse threshold {threshold!r}")
    op, numerator, denominator, q_whole, whole = match.groups()
    if numerator is not None:
        return op, Fraction(int(numerator), int(denominator))
    return op, Fraction(int(q_whole or whole))
