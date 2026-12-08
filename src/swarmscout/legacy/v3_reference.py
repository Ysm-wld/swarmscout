"""Verbatim port of the original v3 PSO simulation (``Swarm_Final_Project.ipynb`` cells 5 and 9).

This module exists only to anchor the upgrade to the original behaviour. It deliberately keeps
the original's global ``random`` / ``np.random`` seeding and call order, its "global best reset
every tick" rule and its stale personal-best memory, because those are what the parity test pins.
Rendering, seaborn and pandas code from the notebook are omitted (they do not affect the state).

Do not use this module for experiments: see ``swarmscout.controllers.legacy`` for the framework
version that runs under the shared, per-instance-seeded simulator.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

import numpy as np

SHARED_SEED = 42


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class MovingTargetEnv:
    """Shared environment with obstacles and a bouncing/relocating target (v3: no obstacles)."""

    W, H = 1000, 650
    OBSTACLES: list[tuple[float, float, float, float]] = []

    def __init__(self, seed=SHARED_SEED, steps_per_reloc=120):
        random.seed(seed); np.random.seed(seed)
        self.target = np.array([self.W * 0.7, self.H * 0.4], dtype=float)
        self.t_vel = np.array([2.2, 1.8], dtype=float)
        self.step = 0
        self.steps_per_reloc = steps_per_reloc

    def update(self):
        self.target += self.t_vel
        if self.target[0] < 50 or self.target[0] > self.W - 50: self.t_vel[0] *= -1
        if self.target[1] < 50 or self.target[1] > self.H - 50: self.t_vel[1] *= -1
        self.step += 1
        if self.step % self.steps_per_reloc == 0:
            self.t_vel = np.random.uniform(-3.0, 3.0, 2) * 0.85
            self.target = np.array([random.uniform(120, self.W - 120),
                                    random.uniform(120, self.H - 120)])

    def in_obstacle(self, pos):
        x, y = pos
        for (ox, oy, ow, oh) in self.OBSTACLES:
            if ox <= x <= ox + ow and oy <= y <= oy + oh:
                return True
        return False


class MetricTracker:
    def __init__(self):
        self.best_fitness: list[float] = []
        self.avg_distance: list[float] = []
        self.swarm_spread: list[float] = []
        self.success_rate: list[float] = []
        self.coverage: list[float] = []

    def record(self, drones_pos, target_pos, best_fit, heatmap=None, hmap_size=None):
        dists = [dist(tuple(p), tuple(target_pos)) for p in drones_pos]
        self.best_fitness.append(best_fit)
        self.avg_distance.append(float(np.mean(dists)))
        self.swarm_spread.append(float(np.std(dists)))
        self.success_rate.append(float(np.mean([d < 50 for d in dists]) * 100))
        if heatmap is not None and hmap_size:
            self.coverage.append(np.count_nonzero(heatmap) / hmap_size)


@dataclass
class PSO1Config:
    drone_count: int = 22
    inertia: float = 0.70
    c1: float = 1.4
    c2: float = 1.7
    max_vel: float = 5.5
    max_iter: int = 300
    seed: int = SHARED_SEED
    capture_radius: int = 50
    heatmap_bins: int = 45


class PSODrone:
    def __init__(self, pos, cfg: PSO1Config):
        self.pos = np.array(pos, dtype=float)
        self.vel = np.random.uniform(-cfg.max_vel, cfg.max_vel, 2)
        self.pbest = self.pos.copy()
        self.pbest_fit = float("inf")

    def fitness(self, target):
        return dist(tuple(self.pos), tuple(target))

    def update_pbest(self, target):
        f = self.fitness(target)
        if f < self.pbest_fit:
            self.pbest_fit = f
            self.pbest = self.pos.copy()
        return f

    def step(self, gbest, cfg: PSO1Config):
        r1, r2 = np.random.rand(), np.random.rand()
        self.vel = (cfg.inertia * self.vel
                    + cfg.c1 * r1 * (self.pbest - self.pos)
                    + cfg.c2 * r2 * (gbest - self.pos))
        self.vel = np.clip(self.vel, -cfg.max_vel, cfg.max_vel)
        self.pos += self.vel
        self.pos[0] = clamp(self.pos[0], 0, MovingTargetEnv.W)
        self.pos[1] = clamp(self.pos[1], 0, MovingTargetEnv.H)


class PSO1Simulation:
    def __init__(self, cfg: PSO1Config):
        self.cfg = cfg
        random.seed(cfg.seed); np.random.seed(cfg.seed)
        self.env = MovingTargetEnv(seed=cfg.seed)
        self.drones = [PSODrone(
            (random.uniform(80, MovingTargetEnv.W - 80),
             random.uniform(80, MovingTargetEnv.H - 80)), cfg)
            for _ in range(cfg.drone_count)]
        self.gbest = np.array([MovingTargetEnv.W / 2, MovingTargetEnv.H / 2], dtype=float)
        self.gbest_fit = float("inf")
        self.metrics = MetricTracker()
        self.heatmap = np.zeros((cfg.heatmap_bins, cfg.heatmap_bins))
        self.iteration = 0

    def _update_heatmap(self):
        for d in self.drones:
            gx = int((d.pos[0] / MovingTargetEnv.W) * (self.cfg.heatmap_bins - 1))
            gy = int((d.pos[1] / MovingTargetEnv.H) * (self.cfg.heatmap_bins - 1))
            self.heatmap[gy, gx] += 1

    def tick(self):
        self.gbest_fit = float("inf")
        self.env.update()
        # if target just relocated, reset all personal bests so drones re-learn
        if self.env.step % self.env.steps_per_reloc == 0:
            for d in self.drones:
                d.pbest_fit = float("inf")
        for d in self.drones:
            f = d.update_pbest(self.env.target)
            if f < self.gbest_fit:
                self.gbest_fit = f
                self.gbest = d.pos.copy()
        for d in self.drones:
            d.step(self.gbest, self.cfg)
            if self.env.in_obstacle(d.pos):
                d.pos -= d.vel * 0.75
                d.vel *= -0.35
        self._update_heatmap()
        pos_list = [d.pos.copy() for d in self.drones]
        self.metrics.record(pos_list, self.env.target, self.gbest_fit,
                            self.heatmap, self.heatmap.size)
        self.iteration += 1

    def run(self) -> PSO1Simulation:
        while self.iteration < self.cfg.max_iter:
            self.tick()
        return self


def metric_hash(m: MetricTracker) -> str:
    """Hash used in the Phase 1 baseline (best_fitness ‖ avg_distance ‖ success_rate)."""
    arr = np.array(m.best_fitness + m.avg_distance + m.success_rate)
    return hashlib.md5(arr.tobytes()).hexdigest()[:12]


def run_reference(seed: int = SHARED_SEED, **kw) -> PSO1Simulation:
    return PSO1Simulation(PSO1Config(seed=seed, **kw)).run()
