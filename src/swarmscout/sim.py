"""Simulation orchestrator: reset / step / run, with optional trajectory logging for replays.

Per step t (see TARGET_ARCHITECTURE.md section 4):
  failures -> sense (positions before moving) -> comm graph + one-hop gossip -> controller.act
  -> integrate (speed limit, bounds, obstacles) -> metrics on post-move positions vs target(t).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .config import ScenarioCfg, config_hash
from .controllers import Observation, make_controller
from .information import InfoState, comm_graph, gossip, sense
from .metrics import MetricsAccumulator
from .rng import make_streams
from .swarm import failure_schedule, init_swarm, integrate
from .world.arena import Arena
from .world.target import target_trajectory


@dataclass
class RunResult:
    seed: int
    scenario: str
    controller: str
    config_hash: str
    metrics: dict[str, float]
    timeseries: dict[str, np.ndarray]
    wall_time_s: float
    trajectory: dict[str, np.ndarray] | None = field(default=None, repr=False)


class Simulation:
    def __init__(self, cfg: ScenarioCfg):
        self.cfg = cfg
        self.arena = Arena(cfg.arena)
        self.hash = config_hash(cfg)

    def reset(self, seed: int) -> None:
        cfg = self.cfg
        streams = make_streams(seed)
        self.seed = int(seed)
        self.target = target_trajectory(cfg.target, self.arena, cfg.run.steps, streams["target"])
        self.state = init_swarm(cfg.swarm, self.arena, streams["init"])
        self.fail_step, self.fail_idx = failure_schedule(cfg.swarm, streams["failures"])
        self.info = InfoState.empty(cfg.swarm.n_agents)
        self.controller = make_controller(cfg.controller)
        self.controller.reset(cfg, self.arena, streams["controller"])
        self.rng_sense, self.rng_comms = streams["sensing"], streams["comms"]
        self.metrics = MetricsAccumulator(
            cfg.swarm.n_agents,
            cfg.run.steps,
            cfg.run,
            self.arena,
            cfg.swarm.radius,
            self.target.relocation_steps,
            comms_modeled=not self.controller.requires_oracle,
        )
        self.t = 0
        self._log = _TrajectoryLog(cfg) if cfg.run.log_trajectory else None

    def step(self) -> None:
        cfg, t, s = self.cfg, self.t, self.state
        tgt = self.target.positions[t]
        if t == self.fail_step and self.fail_idx.size:
            s.alive[self.fail_idx] = False
            s.vel[self.fail_idx] = 0.0
        detected, _ = sense(
            s.pos, s.alive, tgt, self.arena, cfg.sensing, self.rng_sense, self.info, t
        )
        adj = comm_graph(s.pos, s.alive, cfg.comms, self.arena)
        # oracle methods are centralized and do not exchange messages (not modeled -> NaN)
        msgs = (
            0
            if self.controller.requires_oracle
            else gossip(self.info, adj, self.rng_comms, cfg.comms)
        )
        obs = Observation(
            t=t,
            pos=s.pos.copy(),
            vel=s.vel.copy(),
            alive=s.alive.copy(),
            info=self.info.copy(),
            adjacency=adj,
            detected=detected,
            oracle_target=tgt.copy() if self.controller.requires_oracle else None,
        )
        v = np.asarray(self.controller.act(obs), dtype=float)
        if v.shape != s.pos.shape or not np.isfinite(v).all():
            raise RuntimeError(
                f"controller {self.controller.name!r} returned invalid velocities "
                f"at step {t} (shape {v.shape}, finite={np.isfinite(v).all()})"
            )
        self.state = integrate(s, v, cfg.swarm, self.arena)
        roles = self.controller.diagnostics().get("role")
        self.metrics.update(
            t,
            self.state.pos,
            self.state.alive,
            tgt,
            detected,
            msgs,
            adj,
            roles,
            self.state.path_len,
        )
        if self._log is not None:
            self._log.record(t, self.state, tgt, self.info, detected, adj, roles)
        self.t += 1

    def run(self, seed: int) -> RunResult:
        t0 = time.perf_counter()
        self.reset(seed)
        while self.t < self.cfg.run.steps:
            self.step()
        return RunResult(
            seed=self.seed,
            scenario=self.cfg.name,
            controller=self.cfg.controller.name,
            config_hash=self.hash,
            metrics=self.metrics.summary(),
            timeseries=self.metrics.timeseries(),
            wall_time_s=time.perf_counter() - t0,
            trajectory=self._log.arrays(self) if self._log is not None else None,
        )


class _TrajectoryLog:
    def __init__(self, cfg: ScenarioCfg):
        T, n = cfg.run.steps, cfg.swarm.n_agents
        self.pos = np.zeros((T, n, 2), np.float32)
        self.alive = np.zeros((T, n), bool)
        self.target = np.zeros((T, 2), np.float32)
        self.bel = np.full((T, n, 2), np.nan, np.float32)
        self.bel_age = np.full((T, n), -1, np.int32)
        self.detected = np.zeros((T, n), bool)
        self.roles = np.full((T, n), -1, np.int8)
        self.adj = np.zeros((T, n, n), bool)

    def record(self, t, state, tgt, info, detected, adj, roles):
        self.pos[t], self.alive[t], self.target[t] = state.pos, state.alive, tgt
        has = info.bel_t > -(10**8)
        self.bel[t][has] = info.bel_pos[has]
        self.bel_age[t][has] = t - info.bel_t[has]
        self.detected[t], self.adj[t] = detected, adj
        if roles is not None:
            self.roles[t] = roles

    def arrays(self, sim: Simulation) -> dict[str, np.ndarray]:
        cfg = sim.cfg
        return {
            "pos": self.pos,
            "alive": self.alive,
            "target": self.target,
            "bel": self.bel,
            "bel_age": self.bel_age,
            "detected": self.detected,
            "roles": self.roles,
            "adj": np.packbits(self.adj, axis=-1),
            "n_agents": np.array(cfg.swarm.n_agents),
            "obstacles": np.asarray(cfg.arena.obstacles, float).reshape(-1, 4),
            "arena": np.array([cfg.arena.width, cfg.arena.height]),
            "sensing_radius": np.array(cfg.sensing.radius),
            "comms_radius": np.array(cfg.comms.radius),
            "capture_radius": np.array(cfg.run.capture_radius),
            "relocation_steps": sim.target.relocation_steps,
        }


def run_scenario(cfg: ScenarioCfg, seed: int) -> RunResult:
    return Simulation(cfg).run(seed)
