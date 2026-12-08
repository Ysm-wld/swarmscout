"""Named methods = a registered controller + parameter/scenario overrides (dotted keys).

Every local method uses the same ``local_pso`` controller class, so differences between them are
attributable to the information policy alone (ADR-005).
"""

from __future__ import annotations

import math
from typing import Any

METHODS: dict[str, dict[str, Any]] = {
    "legacy_v3_pso": {"controller.name": "legacy_v3_pso"},
    "oracle_pso_fixed": {"controller.name": "oracle_pso_fixed"},
    "oracle_greedy": {"controller.name": "oracle_greedy"},
    "local_nocomm": {"controller.name": "local_pso", "comms.radius": 0},
    "local_share_all": {
        "controller.name": "local_pso",
        "controller.params.pursuit_radius": math.inf,
    },
    "local_gated": {"controller.name": "local_pso"},
    # parameters are filled in from the tuning output (see ``swarmscout tune``)
    "local_gated_tuned": {"controller.name": "local_pso"},
}

ORACLE_METHODS = ("legacy_v3_pso", "oracle_pso_fixed", "oracle_greedy")
LOCAL_METHODS = ("local_nocomm", "local_share_all", "local_gated", "local_gated_tuned")


def method_overrides(name: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; known: {sorted(METHODS)}")
    return {**METHODS[name], **(extra or {})}
