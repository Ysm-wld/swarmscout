"""Decentralized local-information PSO: search when uninformed, pursue fresh estimates when gated.

One registered class (``local_pso``) covers every local method (ADR-005), so performance
differences are attributable to the information policy, not to code differences. The method
labels used in experiment configs are parameterizations of it:

* ``local_nocomm``     -> ``comms.radius = 0``
* ``local_share_all``  -> ``pursuit_radius = .inf``: every agent with a fresh estimate pursues it
* ``local_gated``      -> finite ``pursuit_radius``: only agents near the estimate pursue; the rest
                          keep searching (counters the information cascade / herding effect)
* ``local_gated_tuned``-> GA-tuned parameters (``swarmscout tune``)
"""

from __future__ import annotations

import numpy as np

from ..config import ConfigError, ScenarioCfg
from ..world.arena import Arena
from .base import Controller, Observation, register
from .common import WaypointExplorer, unit, with_separation
from .oracle import SEP_DEFAULTS

ROLE_SEARCH, ROLE_PURSUE = 0, 1


@register
class LocalPSO(Controller):
    name = "local_pso"
    requires_oracle = False
    defaults = {
        "w": 0.70,  # inertia (v3 value)
        "c1": 1.4,  # cognitive: pull towards own last sighting (v3 value)
        "c2": 1.7,  # social: pull towards freshest shared estimate (v3 value)
        "pursuit_radius": 150.0,  # gate; math.inf -> share-all behaviour
        "age_max": 40,  # steps an estimate stays actionable
        "explore_gain": 1.0,  # exploration drive as a fraction of v_max
        **SEP_DEFAULTS,  # separation gain (x v_max) and radius
        "explore_mode": "waypoint",  # or "levy"
    }

    def validate(self) -> None:
        p = self.p
        if not 0 <= p["w"] < 1:
            raise ConfigError("controller.params.w must be in [0, 1)")
        for k in ("c1", "c2", "explore_gain", "sep_gain", "sep_radius"):
            if p[k] < 0:
                raise ConfigError(f"controller.params.{k} must be >= 0")
        if p["pursuit_radius"] <= 0:
            raise ConfigError(
                "controller.params.pursuit_radius must be > 0 (use .inf for share-all)"
            )
        if p["age_max"] < 0:
            raise ConfigError("controller.params.age_max must be >= 0")
        if p["explore_mode"] not in ("waypoint", "levy"):
            raise ConfigError("controller.params.explore_mode must be 'waypoint' or 'levy'")
        p["pursuit_radius"] = float(p["pursuit_radius"])

    def reset(self, scenario: ScenarioCfg, arena: Arena, rng: np.random.Generator) -> None:
        self.rng = rng
        self.arena = arena
        self.swarm_cfg = scenario.swarm
        self.v_max = scenario.swarm.v_max
        self.explorer: WaypointExplorer | None = None
        self.roles = np.zeros(scenario.swarm.n_agents, dtype=np.int8)

    def act(self, obs: Observation) -> np.ndarray:
        p, info, x = self.p, obs.info, obs.pos
        n = len(x)
        if self.explorer is None:
            self.explorer = WaypointExplorer(n, self.arena, self.rng, mode=p["explore_mode"])
            self.explorer.init(x)
        age_bel = obs.t - info.bel_t
        age_own = obs.t - info.own_t
        fresh = obs.alive & (age_bel <= p["age_max"])
        d_bel = np.where(fresh, np.linalg.norm(np.nan_to_num(info.bel_pos) - x, axis=1), np.inf)
        pursue = fresh & (d_bel <= p["pursuit_radius"])
        own_ok = (age_own <= p["age_max"])[:, None]
        # random factors drawn for every agent every step (stream use independent of roles)
        r1, r2 = self.rng.random((n, 1)), self.rng.random((n, 1))

        v = p["w"] * obs.vel
        own = np.nan_to_num(info.own_pos)
        bel = np.nan_to_num(info.bel_pos)
        pull = p["c1"] * r1 * own_ok * (own - x) + p["c2"] * r2 * (bel - x)
        explore_dir = self.explorer.update(x, obs.alive & ~pursue)
        drive = p["explore_gain"] * self.v_max * unit(explore_dir)
        v = v + np.where(pursue[:, None], pull, drive)
        v = with_separation(v, x, obs.alive, self.swarm_cfg, p["sep_gain"], p["sep_radius"])
        self.roles = np.where(pursue, ROLE_PURSUE, ROLE_SEARCH).astype(np.int8)
        return v

    def diagnostics(self) -> dict[str, np.ndarray]:
        return {"role": self.roles.copy()}
