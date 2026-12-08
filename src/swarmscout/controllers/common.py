"""Shared steering primitives: separation, fastest feasible velocity, exploration waypoints."""

from __future__ import annotations

import numpy as np

from ..config import SwarmCfg
from ..swarm import clip_velocity
from ..world.arena import Arena


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-12, v / np.maximum(n, 1e-12), 0.0)


def separation(pos: np.ndarray, alive: np.ndarray, radius: float) -> np.ndarray:
    """Reynolds-style repulsion (N,2): sum over neighbours closer than ``radius`` of
    unit(x_i - x_j) * (radius - d_ij) / radius. Dead agents still repel (they are physical)."""
    n = len(pos)
    if radius <= 0 or n < 2:
        return np.zeros((n, 2))
    diff = pos[:, None, :] - pos[None, :, :]
    d = np.sqrt((diff**2).sum(axis=2))
    np.fill_diagonal(d, np.inf)
    close = d < radius
    if not close.any():
        return np.zeros((n, 2))
    w = np.where(close, (radius - d) / radius, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dirs = np.where(close[..., None], diff / np.maximum(d, 1e-9)[..., None], 0.0)
    # exactly coincident agents: push apart along a fixed, index-dependent direction
    coincident = close & (d < 1e-9)
    if coincident.any():
        i, j = np.nonzero(coincident)
        ang = (i - j) * 2.399963  # golden angle, deterministic
        dirs[i, j] = np.column_stack([np.cos(ang), np.sin(ang)])
    rep = (dirs * w[..., None]).sum(axis=1)
    rep[~alive] = 0.0
    return rep


def with_separation(
    v_task: np.ndarray,
    pos: np.ndarray,
    alive: np.ndarray,
    cfg: SwarmCfg,
    gain: float,
    radius: float,
) -> np.ndarray:
    """Clip the task velocity to the speed limit *first*, then add separation scaled by v_max.

    Without the pre-clip, large PSO pulls (hundreds of units) swamp the repulsion before the final
    speed clip and agents pile up (measured during development: ~5 overlapping pairs per step).
    """
    return clip_velocity(v_task, cfg) + gain * cfg.v_max * separation(pos, alive, radius)


def fastest_toward(direction: np.ndarray, dist: np.ndarray, cfg: SwarmCfg) -> np.ndarray:
    """Velocity along ``direction`` at the largest speed the speed limit allows, never overshooting
    ``dist``. Under per-axis clipping the feasible speed depends on heading."""
    u = unit(direction)
    if cfg.speed_clip == "axis":
        m = np.maximum(np.abs(u).max(axis=1), 1e-12)
        vmax = cfg.v_max / m
    else:
        vmax = np.full(len(u), cfg.v_max)
    speed = np.minimum(vmax, dist)
    return u * speed[:, None]


class WaypointExplorer:
    """Per-agent random waypoints in free space; resampled on arrival or when stuck.

    mode="waypoint": uniform free-space waypoints. mode="levy": heavy-tailed flight lengths
    (power-law exponent mu, Viswanathan et al. 1999) in a uniformly random direction.
    """

    def __init__(
        self,
        n: int,
        arena: Arena,
        rng: np.random.Generator,
        mode: str = "waypoint",
        tol: float = 20.0,
        stuck_steps: int = 15,
        levy_mu: float = 2.0,
        levy_min: float = 40.0,
    ):
        self.arena, self.rng, self.mode = arena, rng, mode
        self.tol, self.stuck_steps = tol, stuck_steps
        self.levy_mu, self.levy_min = levy_mu, levy_min
        self.wp = np.zeros((n, 2))
        self.stuck = np.zeros(n, dtype=int)
        self.last = None
        self.resamples = 0

    def _sample(self, pos: np.ndarray, idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        self.resamples += len(idx)
        if self.mode == "waypoint":
            self.wp[idx] = self.arena.sample_free(self.rng, len(idx), margin=20.0)
            return
        diag = float(np.hypot(self.arena.width, self.arena.height))
        u = self.rng.random(len(idx))
        length = np.minimum(self.levy_min * u ** (-1.0 / (self.levy_mu - 1.0)), diag)
        ang = self.rng.uniform(0, 2 * np.pi, len(idx))
        cand = pos[idx] + length[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
        cand = np.clip(cand, 20.0, self.arena.bounds - 20.0)
        bad = self.arena.inside_obstacle(cand)
        if bad.any():
            cand[bad] = self.arena.sample_free(self.rng, int(bad.sum()), margin=20.0)
        self.wp[idx] = cand

    def init(self, pos: np.ndarray) -> None:
        self._sample(pos, np.arange(len(pos)))
        self.last = pos.copy()

    def update(self, pos: np.ndarray, active: np.ndarray) -> np.ndarray:
        """Advance waypoint state for ``active`` agents; return (unnormalised) directions."""
        moved = np.linalg.norm(pos - self.last, axis=1)
        self.stuck = np.where(active & (moved < 0.5), self.stuck + 1, 0)
        reached = np.linalg.norm(self.wp - pos, axis=1) < self.tol
        resample = active & (reached | (self.stuck >= self.stuck_steps))
        self._sample(pos, np.flatnonzero(resample))
        self.stuck[resample] = 0
        self.last = pos.copy()
        return self.wp - pos
