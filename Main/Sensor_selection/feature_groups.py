from __future__ import annotations

import json
import sys

from .drift import SOLVE_DRIFTS
from .extra_features import EXTRA_FEATURES
from .mdp_graph import EDGE_FEATURE_COLUMNS, node_feature_columns

TRANSITION_EDGES = ("p_forward", "p_backward", "p_min_forward", "p_max_forward", "p_min_backward", "p_max_backward")

_MINIMUM = ("goal", "sensor", "sensors_left", *TRANSITION_EDGES)
_BASIC = (*_MINIMUM, "sensors_left_frac", "sspd_rel", "sspd_log")
_VSTAR = ("vstar_rel", "vstar_log")
_EXTENSIVE = (*_BASIC, *_VSTAR, "return_prob")
_PURE_DRIFT = ("drift_parked", "drift_pass", "drift_stop_time", "drift_parked_max", "drift_pass_max")

FEATURE_GROUPS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "minimum": ((), _MINIMUM),
    "basic": ((), _BASIC),
    "extensive": ((), _EXTENSIVE),
    "atomic": (("atomic_group", "optimal_action"), (*_BASIC, "atomic_group", "optimal_action", *_VSTAR)),
    "drift": ((), (*_EXTENSIVE, *_PURE_DRIFT)),
    "maximum": (tuple(EXTRA_FEATURES), None),
}


def group_features(name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if name not in FEATURE_GROUPS:
        raise ValueError(f"Unknown feature group {name!r}; the groups are {list(FEATURE_GROUPS)}")
    extra, keep = FEATURE_GROUPS[name]
    every = [*node_feature_columns(extra), *EDGE_FEATURE_COLUMNS]
    if keep is None:
        return extra, ()
    unknown = sorted(set(keep) - set(every))
    if unknown:
        raise ValueError(f"Feature group {name} keeps unknown features {unknown}")
    return extra, tuple(f for f in every if f not in keep)


def group_settings(name: str) -> str:
    extra, drop = group_features(name)
    as_json = lambda names: json.dumps(list(names), separators=(",", ":"))
    solve_drift = [f for f in node_feature_columns(extra) if f.startswith(tuple(f"{d}_" for d in SOLVE_DRIFTS))]
    drifts = "model.drifts=[] " if set(solve_drift) <= set(drop) else ""
    return f"{drifts}model.extra_features={as_json(extra)} model.drop_features={as_json(drop)}"


if __name__ == "__main__":
    for group in sys.argv[1:] or FEATURE_GROUPS:
        print(group_settings(group) if sys.argv[1:] else f"{group}: {group_settings(group)}")
