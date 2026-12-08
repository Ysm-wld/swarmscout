"""Swarm state, kinematic integration (speed limit, bounds, obstacles) and failure injection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SwarmCfg
from .world.arena import Arena


@dataclass
class SwarmState:
    pos: np.ndarray  # (N, 2)
    vel: np.ndarray  # (N, 2) last applied velocity (after clipping and obstacle cancellation)
    alive: np.ndarray  # (N,) bool
    path_len: np.ndarray  # (N,) cumulative distance travelled

    @property
    def n(self) -> int:
        return len(self.pos)

    def copy(self) -> SwarmState:
        return SwarmState(self.pos.copy(), self.vel.copy(), self.alive.copy(), self.path_len.copy())


def init_swarm(cfg: SwarmCfg, arena: Arena, rng: np.random.Generator) -> SwarmState:
    pos = arena.sample_free(rng, cfg.n_agents, margin=cfg.init_margin, clearance=cfg.radius)
    vel = rng.uniform(-cfg.v_max, cfg.v_max, size=(cfg.n_agents, 2))  # v3-style random start
    return SwarmState(
        pos=pos,
        vel=clip_velocity(vel, cfg),
        alive=np.ones(cfg.n_agents, dtype=bool),
        path_len=np.zeros(cfg.n_agents),
    )


def clip_velocity(v: np.ndarray, cfg: SwarmCfg) -> np.ndarray:
    if cfg.speed_clip == "axis":
        return np.clip(v, -cfg.v_max, cfg.v_max)
    speed = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.where(speed > cfg.v_max, cfg.v_max / np.maximum(speed, 1e-12), 1.0)
    return v * scale


def integrate(state: SwarmState, v_des: np.ndarray, cfg: SwarmCfg, arena: Arena) -> SwarmState:
    """Apply desired velocities: clip speed, move, clamp to bounds, slide along obstacles."""
    v = clip_velocity(np.asarray(v_des, dtype=float), cfg)
    v[~state.alive] = 0.0
    p_new, bx, by = arena.resolve_motion(state.pos, state.pos + v)
    v[bx, 0] = 0.0
    v[by, 1] = 0.0
    step = np.linalg.norm(p_new - state.pos, axis=1)
    return SwarmState(pos=p_new, vel=v, alive=state.alive.copy(), path_len=state.path_len + step)


def failure_schedule(cfg: SwarmCfg, rng: np.random.Generator) -> tuple[int, np.ndarray]:
    """Which agents fail and when. Always consumes the stream identically (reproducible)."""
    order = rng.permutation(cfg.n_agents)
    if cfg.failure is None or cfg.failure.fraction <= 0:
        return -1, np.zeros(0, dtype=int)
    k = int(round(cfg.failure.fraction * cfg.n_agents))
    return cfg.failure.at_step, np.sort(order[:k])
