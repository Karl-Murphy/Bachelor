from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ALIASED_OBS = 0


@dataclass
class MDP:
    n_states: int
    n_actions: int
    transitions: dict
    initial_states: np.ndarray
    terminal_states: frozenset[int] = frozenset()

    def __post_init__(self):
        self.initial_states = np.asarray(self.initial_states, dtype=int)
        self.terminal_states = frozenset(self.terminal_states or ())

        _check_transitions(self.transitions, self.n_states, self.n_actions)

        if self.initial_states.size == 0:
            raise ValueError("initial_states must contain at least one state")
        for state in (*self.initial_states, *self.terminal_states):
            if not 0 <= state < self.n_states:
                raise ValueError(f"state {state} out of range [0, {self.n_states})")

    @property
    def n_obs(self) -> int:
        return self.n_states

    def observe(self, state: int) -> int:
        return int(state)


@dataclass(kw_only=True)
class SSP(MDP):
    obs: np.ndarray
    discount: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        self.obs = np.asarray(self.obs, dtype=int)

        if self.obs.shape != (self.n_states,):
            raise ValueError(f"obs must have shape {(self.n_states,)}, got {self.obs.shape}")
        if np.any(self.obs < 0):
            raise ValueError("obs must be non-negative sensor ids")
        seen = self.obs[self.obs != ALIASED_OBS]
        if len(np.unique(seen)) != len(seen):
            raise ValueError(f"Observations must be unique, except for {ALIASED_OBS}")

        if not 0.0 < self.discount <= 1.0:
            raise ValueError(f"discount must lie in (0, 1], got {self.discount}")

    @property
    def n_obs(self) -> int:
        return int(self.obs.max()) + 1

    def observe(self, state: int) -> int:
        return int(self.obs[state])


def _check_transitions(transitions: dict, n_states: int, n_actions: int) -> None:
    for s in range(n_states):
        for a in range(n_actions):
            if (s, a) not in transitions:
                raise ValueError(f"transitions has no entry for (state={s}, action={a})")
            next_states, probs = transitions[(s, a)]
            if len(next_states) != len(probs):
                raise ValueError(f"transitions[{(s, a)}]: {len(next_states)} states but {len(probs)} probabilities")
            for s_next in next_states:
                if not 0 <= s_next < n_states:
                    raise ValueError(f"transitions[{(s, a)}]: state {s_next} out of range [0, {n_states})")
            probs = np.asarray(probs, dtype=float)
            if np.any(probs < 0.0):
                raise ValueError(f"transitions[{(s, a)}] contains negative probabilities")
            if not np.isclose(probs.sum(), 1.0):
                raise ValueError(f"transitions[{(s, a)}] sums to {probs.sum():.6f}, expected 1.0")
