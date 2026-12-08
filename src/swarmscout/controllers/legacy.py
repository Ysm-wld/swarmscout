"""The original v3 PSO decision rules, expressed inside the shared simulator (fair baseline).

Same rules as ``legacy.v3_reference``: scalar r1/r2 per agent, global best reset every step to the
currently-closest agent, personal-best fitness only reset when the target relocates (so it goes
stale while the target moves), no separation. It runs on the shared dynamics, obstacles and
target trajectory, and draws from the per-run controller stream instead of global RNG state.
"""

from __future__ import annotations

import numpy as np

from ..config import ScenarioCfg
from ..world.arena import Arena
from .base import Controller, Observation, register


@register
class LegacyV3PSO(Controller):
    name = "legacy_v3_pso"
    requires_oracle = True
    defaults = {"w": 0.70, "c1": 1.4, "c2": 1.7}

    def reset(self, scenario: ScenarioCfg, arena: Arena, rng: np.random.Generator) -> None:
        self.rng = rng
        self.reloc = scenario.target.relocation_interval
        self.pbest = None
        self.pbest_fit = None

    def act(self, obs: Observation) -> np.ndarray:
        tgt = obs.oracle_target
        n = len(obs.pos)
        if self.pbest is None:
            self.pbest = obs.pos.copy()
            self.pbest_fit = np.full(n, np.inf)
        if (obs.t + 1) % self.reloc == 0:  # v3: env.step % steps_per_reloc == 0 after update
            self.pbest_fit[:] = np.inf
        f = np.linalg.norm(obs.pos - tgt, axis=1)
        better = f < self.pbest_fit
        self.pbest[better] = obs.pos[better]
        self.pbest_fit[better] = f[better]
        g = obs.pos[int(np.argmin(np.where(obs.alive, f, np.inf)))]
        r1, r2 = self.rng.random((n, 1)), self.rng.random((n, 1))
        p = self.p
        return (
            p["w"] * obs.vel + p["c1"] * r1 * (self.pbest - obs.pos) + p["c2"] * r2 * (g - obs.pos)
        )
