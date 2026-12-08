"""Oracle baselines: they receive the true target position (centralized, perfect information)."""

from __future__ import annotations

import numpy as np

from ..config import ConfigError, ScenarioCfg
from ..world.arena import Arena
from .base import Controller, Observation, register
from .common import fastest_toward, with_separation

# Shared by every separating controller. Chosen on development seeds 500-509 (never evaluation
# seeds): gain 5.0 x v_max, radius 35 reduced overlaps (< 2r) to ~0.000 pairs/step at a cost of
# ~2 points of O1 for local_gated (see DECISIONS ADR-015 / phase4 dev evidence).
SEP_DEFAULTS = {"sep_gain": 5.0, "sep_radius": 35.0}


@register
class OracleGreedy(Controller):
    """Every agent flies straight at the true target at the fastest feasible speed (+ separation).

    A reference behaviour, not an optimum: with perfect information this is a strong, simple
    pursuit law, so it calibrates how much the PSO machinery adds or loses.
    """

    name = "oracle_greedy"
    requires_oracle = True
    defaults = dict(SEP_DEFAULTS)

    def reset(self, scenario: ScenarioCfg, arena: Arena, rng: np.random.Generator) -> None:
        self.swarm_cfg = scenario.swarm

    def act(self, obs: Observation) -> np.ndarray:
        d = obs.oracle_target - obs.pos
        v = fastest_toward(d, np.linalg.norm(d, axis=1), self.swarm_cfg)
        return with_separation(
            v, obs.pos, obs.alive, self.swarm_cfg, self.p["sep_gain"], self.p["sep_radius"]
        )


@register
class OraclePSOFixed(Controller):
    """The v3 PSO update with the two Phase-1 defects fixed.

    1. Personal-best memory is re-evaluated against the *current* target every step (no stale
       memory under target motion; standard practice in dynamic PSO).
    2. A separation term prevents the swarm collapsing onto a single point.
    Global best stays "best current position" exactly as in v3.
    """

    name = "oracle_pso_fixed"
    requires_oracle = True
    defaults = {"w": 0.70, "c1": 1.4, "c2": 1.7, **SEP_DEFAULTS}

    def validate(self) -> None:
        if not 0 <= self.p["w"] < 1:
            raise ConfigError("controller.params.w must be in [0, 1)")

    def reset(self, scenario: ScenarioCfg, arena: Arena, rng: np.random.Generator) -> None:
        self.rng = rng
        self.swarm_cfg = scenario.swarm
        self.pbest = None

    def act(self, obs: Observation) -> np.ndarray:
        tgt = obs.oracle_target
        n = len(obs.pos)
        if self.pbest is None:
            self.pbest = obs.pos.copy()
        f_now = np.linalg.norm(obs.pos - tgt, axis=1)
        f_mem = np.linalg.norm(self.pbest - tgt, axis=1)  # re-evaluated, never stale
        better = f_now < f_mem
        self.pbest[better] = obs.pos[better]
        alive_f = np.where(obs.alive, f_now, np.inf)
        g = obs.pos[int(np.argmin(alive_f))]
        r1, r2 = self.rng.random((n, 1)), self.rng.random((n, 1))
        p = self.p
        v = p["w"] * obs.vel + p["c1"] * r1 * (self.pbest - obs.pos) + p["c2"] * r2 * (g - obs.pos)
        return with_separation(
            v, obs.pos, obs.alive, self.swarm_cfg, p["sep_gain"], p["sep_radius"]
        )
