"""Per-step metric accumulation computed from actual simulation events, plus the run summary."""

from __future__ import annotations

import math

import numpy as np

from .config import RunCfg
from .world.arena import Arena


class MetricsAccumulator:
    def __init__(
        self,
        n_agents: int,
        steps: int,
        run: RunCfg,
        arena: Arena,
        agent_radius: float,
        relocation_steps: np.ndarray,
        comms_modeled: bool = True,
    ):
        self.n, self.steps, self.run, self.arena = n_agents, steps, run, arena
        self.comms_modeled = comms_modeled
        self.collide_dist = 2.0 * agent_radius
        self.reloc = np.asarray(relocation_steps, dtype=int)
        self.ks = tuple(int(k) for k in run.k_observers)
        self.t_done = 0
        # time series (observability)
        self.n_within = np.zeros(steps, dtype=np.int32)  # alive agents within capture radius
        self.min_dist = np.full(steps, np.nan)
        self.any_detect = np.zeros(steps, dtype=bool)
        self.n_detect = np.zeros(steps, dtype=np.int32)
        self.collisions = np.zeros(steps, dtype=np.int32)
        self.obstacle_violations = np.zeros(steps, dtype=np.int32)
        self.messages = np.zeros(steps, dtype=np.int64)
        self.n_alive = np.zeros(steps, dtype=np.int32)
        self.n_pursuers = np.full(steps, -1, dtype=np.int32)  # -1: controller has no roles
        self.components = np.zeros(steps, dtype=np.int32)  # comm-graph connected components (alive)
        self.path_len = np.zeros(n_agents)

    def update(
        self,
        t: int,
        pos: np.ndarray,
        alive: np.ndarray,
        target: np.ndarray,
        detected: np.ndarray,
        messages: int,
        adjacency: np.ndarray,
        roles: np.ndarray | None,
        path_len: np.ndarray,
    ) -> None:
        d = np.linalg.norm(pos - target, axis=1)
        self.n_alive[t] = int(alive.sum())
        if alive.any():
            self.min_dist[t] = float(d[alive].min())
        self.n_within[t] = int((alive & (d <= self.run.capture_radius)).sum())
        self.any_detect[t] = bool(detected.any())
        self.n_detect[t] = int(detected.sum())
        if self.n > 1 and self.collide_dist > 0:
            iu, ju = np.triu_indices(self.n, 1)
            pd = np.linalg.norm(pos[iu] - pos[ju], axis=1)
            involve_alive = alive[iu] | alive[ju]
            self.collisions[t] = int(((pd < self.collide_dist) & involve_alive).sum())
        self.obstacle_violations[t] = int(self.arena.inside_obstacle(pos).sum())
        self.messages[t] = messages
        self.components[t] = _components(adjacency, alive)
        if roles is not None:
            self.n_pursuers[t] = int(((roles == 1) & alive).sum())
        self.path_len = path_len
        self.t_done = t + 1

    # ------------------------------------------------------------------ summary
    def observed(self, k: int) -> np.ndarray:
        return self.n_within[: self.t_done] >= k

    def reacquisition(self) -> tuple[list[int], int]:
        """Steps from each relocation until >=1 agent is within capture radius again.

        An event is censored if the target is not re-acquired before the next relocation (or the
        end of the run). Returns (uncensored times, number censored).
        """
        obs = self.observed(1)
        times, censored = [], 0
        events = [int(r) for r in self.reloc if r < self.t_done]
        for i, r in enumerate(events):
            end = events[i + 1] if i + 1 < len(events) else self.t_done
            hit = np.flatnonzero(obs[r:end])
            if hit.size:
                times.append(int(hit[0]))
            else:
                censored += 1
        return times, censored

    def summary(self) -> dict[str, float]:
        T = self.t_done
        out: dict[str, float] = {"steps_completed": float(T)}
        for k in self.ks:
            out[f"obs_rate_k{k}"] = float(self.observed(k).mean()) if T else math.nan
        first = np.flatnonzero(self.any_detect[:T])
        out["first_detection"] = float(first[0]) if first.size else math.nan
        first_obs = np.flatnonzero(self.observed(1))
        out["first_capture"] = float(first_obs[0]) if first_obs.size else math.nan
        times, censored = self.reacquisition()
        n_ev = len(times) + censored
        out["reacq_events"] = float(n_ev)
        out["reacq_median"] = float(np.median(times)) if times else math.nan
        out["reacq_censored_frac"] = float(censored / n_ev) if n_ev else math.nan
        md = self.min_dist[:T]
        out["track_err_mean"] = float(np.nanmean(md)) if np.isfinite(md).any() else math.nan
        out["collisions_total"] = float(self.collisions[:T].sum())
        out["obstacle_violations"] = float(self.obstacle_violations[:T].sum())
        out["msgs_per_agent_step"] = (
            float(self.messages[:T].sum() / (T * self.n)) if T and self.comms_modeled else math.nan
        )
        out["path_per_agent_step"] = float(self.path_len.mean() / T) if T else math.nan
        out["mean_components"] = float(self.components[:T].mean()) if T else math.nan
        pur = self.n_pursuers[:T]
        out["mean_pursuers"] = float(pur.mean()) if T and (pur >= 0).all() else math.nan
        return out

    def timeseries(self) -> dict[str, np.ndarray]:
        T = self.t_done
        return {
            "n_within": self.n_within[:T],
            "min_dist": self.min_dist[:T],
            "n_detect": self.n_detect[:T],
            "collisions": self.collisions[:T],
            "messages": self.messages[:T],
            "n_alive": self.n_alive[:T],
            "n_pursuers": self.n_pursuers[:T],
            "components": self.components[:T],
        }


def _components(adj: np.ndarray, alive: np.ndarray) -> int:
    """Number of connected components among alive agents (isolated agents count as one each)."""
    idx = np.flatnonzero(alive)
    if idx.size == 0:
        return 0
    sub = adj[np.ix_(idx, idx)]
    seen = np.zeros(len(idx), dtype=bool)
    comps = 0
    for s in range(len(idx)):
        if seen[s]:
            continue
        comps += 1
        frontier = [s]
        seen[s] = True
        while frontier:
            nb = np.flatnonzero(sub[frontier].any(axis=0) & ~seen)
            seen[nb] = True
            frontier = nb.tolist()
    return comps
