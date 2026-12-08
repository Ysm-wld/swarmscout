"""Information layer: local sensing, the communication graph and one-hop gossip of target estimates.

Owned by the simulation, not by controllers (ADR-004), so every local controller sees identical
information and none can read the true target position.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CommsCfg, SensingCfg
from .world.arena import Arena

NO_INFO = -(10**9)  # timestamp meaning "never observed"


@dataclass
class InfoState:
    own_pos: np.ndarray  # (N,2) agent's own last sighting (cognitive memory)
    own_t: np.ndarray  # (N,) int step of that sighting, NO_INFO if none
    bel_pos: np.ndarray  # (N,2) freshest known estimate (own or received)
    bel_t: np.ndarray  # (N,) int step that estimate was measured

    @classmethod
    def empty(cls, n: int) -> InfoState:
        return cls(
            own_pos=np.full((n, 2), np.nan),
            own_t=np.full(n, NO_INFO, dtype=np.int64),
            bel_pos=np.full((n, 2), np.nan),
            bel_t=np.full(n, NO_INFO, dtype=np.int64),
        )

    def copy(self) -> InfoState:
        return InfoState(
            self.own_pos.copy(), self.own_t.copy(), self.bel_pos.copy(), self.bel_t.copy()
        )


def sense(
    pos: np.ndarray,
    alive: np.ndarray,
    target: np.ndarray,
    arena: Arena,
    cfg: SensingCfg,
    rng: np.random.Generator,
    info: InfoState,
    t: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect the target locally and update own/belief memories in place.

    Random numbers are drawn for all N agents every step so stream consumption does not depend on
    agent positions (keeps common random numbers aligned across methods).
    Returns (detected mask, measured positions).
    """
    n = len(pos)
    u = rng.random(n)
    noise = rng.normal(0.0, cfg.noise_std, size=(n, 2)) if cfg.noise_std > 0 else np.zeros((n, 2))
    d = np.linalg.norm(pos - target, axis=1)
    eligible = alive & (d <= cfg.radius)
    if cfg.occlusion and arena.n_obstacles and eligible.any():
        idx = np.flatnonzero(eligible)
        eligible[idx] = arena.line_of_sight(pos[idx], target)
    detected = eligible & (u < cfg.p_detect)
    meas = target + noise
    info.own_pos[detected] = meas[detected]
    info.own_t[detected] = t
    info.bel_pos[detected] = meas[detected]
    info.bel_t[detected] = t
    return detected, meas


def comm_graph(pos: np.ndarray, alive: np.ndarray, cfg: CommsCfg, arena: Arena) -> np.ndarray:
    """Symmetric (N,N) adjacency: alive pairs within radius (and line of sight if occluded)."""
    n = len(pos)
    if cfg.radius <= 0 or n < 2:
        return np.zeros((n, n), dtype=bool)
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=2))
    adj = (dist <= cfg.radius) & alive[:, None] & alive[None, :]
    np.fill_diagonal(adj, False)
    if cfg.occlusion and arena.n_obstacles and adj.any():
        iu, ju = np.nonzero(np.triu(adj, 1))  # only test pairs already within radio range
        blocked = arena.segments_blocked(pos[iu], pos[ju])
        adj[iu[blocked], ju[blocked]] = False
        adj[ju[blocked], iu[blocked]] = False
    return adj


def gossip(info: InfoState, adj: np.ndarray, rng: np.random.Generator, cfg: CommsCfg) -> int:
    """Synchronous one-hop exchange of (estimate, timestamp); adopt a neighbour's fresher estimate.

    Uses the beliefs as they were at the start of the step, so information travels exactly one
    hop per step. Updates ``info`` in place and returns the number of messages transmitted
    (every informed agent broadcasts to each current neighbour; lost messages still count).
    """
    n = len(info.bel_t)
    delivered = rng.random((n, n)) >= cfg.p_loss  # drawn every step for stream alignment
    if not adj.any():
        return 0
    snap_t = info.bel_t.copy()
    snap_pos = info.bel_pos.copy()
    informed = snap_t > NO_INFO
    sent = adj & informed[None, :]  # sent[i, j]: j transmits to i
    messages = int(sent.sum())
    recv = sent & delivered
    cand_t = np.where(recv, snap_t[None, :], NO_INFO)
    best_j = cand_t.argmax(axis=1)
    best_t = cand_t[np.arange(n), best_j]
    upd = best_t > info.bel_t
    info.bel_t[upd] = best_t[upd]
    info.bel_pos[upd] = snap_pos[best_j[upd]]
    return messages
