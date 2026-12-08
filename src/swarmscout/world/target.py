"""Target motion: the v3 rules (constant velocity, wall bounce, periodic relocation) plus obstacles.

The whole trajectory is precomputed from the target's own random stream, so every controller sees
an identical target path for a given seed (common random numbers) and the target is, by
construction, non-adversarial (independent of the agents).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import TargetCfg
from .arena import Arena


@dataclass(frozen=True)
class TargetTrajectory:
    positions: np.ndarray  # (T, 2): target position at step t = 0..T-1 (after that step's update)
    relocation_steps: np.ndarray  # (k,) step indices t at which the target was relocated


def target_trajectory(
    cfg: TargetCfg, arena: Arena, steps: int, rng: np.random.Generator
) -> TargetTrajectory:
    W, H, m = arena.width, arena.height, cfg.wall_margin
    p = np.array([0.7 * W, 0.4 * H], dtype=float)  # v3 start
    if arena.inside_obstacle(p[None])[0]:
        p = arena.sample_free(rng, 1, margin=cfg.reloc_margin)[0]
    v = np.array(cfg.v0, dtype=float)
    out = np.empty((steps, 2))
    relocs: list[int] = []
    for t in range(steps):
        cand = p + v * cfg.speed_scale
        if arena.n_obstacles and arena.segments_blocked(p[None], cand[None])[0]:
            # reflect the component(s) whose axis would enter an obstacle; stay put this step
            x_only = np.array([cand[0], p[1]])
            y_only = np.array([p[0], cand[1]])
            bx = arena.segments_blocked(p[None], x_only[None])[0]
            by = arena.segments_blocked(p[None], y_only[None])[0]
            if bx:
                v[0] = -v[0]
            if by:
                v[1] = -v[1]
            if not bx and not by:  # pure corner hit
                v = -v
        else:
            p = cand
        # v3 wall rule: flip velocity once outside the margin band (position is not reflected)
        if p[0] < m or p[0] > W - m:
            v[0] = -v[0]
        if p[1] < m or p[1] > H - m:
            v[1] = -v[1]
        step_no = t + 1  # v3 counts steps from 1
        if step_no % cfg.relocation_interval == 0:
            v = rng.uniform(-cfg.reloc_speed, cfg.reloc_speed, 2) * cfg.reloc_scale
            p = arena.sample_free(rng, 1, margin=cfg.reloc_margin)[0]
            relocs.append(t)
        out[t] = p
    return TargetTrajectory(positions=out, relocation_steps=np.asarray(relocs, dtype=int))
