"""Bounded 2D arena with static axis-aligned rectangular obstacles (vectorized geometry)."""

from __future__ import annotations

import numpy as np

from ..config import ArenaCfg

_EPS = 1e-12


class Arena:
    """Arena geometry. Obstacle *interiors* are forbidden; their boundaries are free space."""

    def __init__(self, cfg: ArenaCfg):
        self.width = float(cfg.width)
        self.height = float(cfg.height)
        r = np.asarray(cfg.obstacles, dtype=float).reshape(-1, 4)
        self.rects = r
        self.lo = r[:, :2]  # (R, 2) lower corners
        self.hi = r[:, :2] + r[:, 2:]  # (R, 2) upper corners

    @property
    def n_obstacles(self) -> int:
        return len(self.rects)

    @property
    def bounds(self) -> np.ndarray:
        return np.array([self.width, self.height])

    # ------------------------------------------------------------ point queries
    def inside_obstacle(self, P: np.ndarray) -> np.ndarray:
        """(N,2) -> (N,) True where a point lies strictly inside any obstacle."""
        P = np.atleast_2d(P)
        if self.n_obstacles == 0:
            return np.zeros(len(P), dtype=bool)
        inside = (P[:, None, :] > self.lo[None]) & (P[:, None, :] < self.hi[None])
        return inside.all(axis=2).any(axis=1)

    def in_bounds(self, P: np.ndarray) -> np.ndarray:
        P = np.atleast_2d(P)
        return (P >= 0).all(axis=1) & (P[:, 0] <= self.width) & (P[:, 1] <= self.height)

    # ------------------------------------------------------------ segment queries
    def segments_blocked(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """(N,2),(N,2) -> (N,) True where segment A_i->B_i passes through an obstacle interior.

        Slab method with strict inequalities: grazing an edge or touching a corner is not blocked.
        """
        A = np.atleast_2d(A).astype(float)
        B = np.atleast_2d(B).astype(float)
        n = len(A)
        if self.n_obstacles == 0 or n == 0:
            return np.zeros(n, dtype=bool)
        D = B - A  # (N,2)
        a = A[:, None, :]  # (N,1,2)
        d = D[:, None, :]
        lo, hi = self.lo[None], self.hi[None]  # (1,R,2)
        parallel = np.abs(d) < _EPS
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - a) / np.where(parallel, 1.0, d)
            t2 = (hi - a) / np.where(parallel, 1.0, d)
        tnear = np.where(parallel, -np.inf, np.minimum(t1, t2))
        tfar = np.where(parallel, np.inf, np.maximum(t1, t2))
        # a parallel axis only overlaps if the coordinate is strictly inside the slab
        par_ok = ~parallel | ((a > lo) & (a < hi))
        tmin = np.maximum(tnear.max(axis=2), 0.0)
        tmax = np.minimum(tfar.min(axis=2), 1.0)
        hit = par_ok.all(axis=2) & (tmin < tmax - 1e-12)
        return hit.any(axis=1)

    def line_of_sight(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """(N,2), (2,) -> (N,) True where the segment from A_i to b is unobstructed."""
        A = np.atleast_2d(A)
        return ~self.segments_blocked(A, np.broadcast_to(np.asarray(b, float), A.shape))

    def pairwise_line_of_sight(self, P: np.ndarray) -> np.ndarray:
        """(N,2) -> (N,N) symmetric matrix of unobstructed pairs (diagonal True)."""
        n = len(P)
        los = np.ones((n, n), dtype=bool)
        if self.n_obstacles == 0 or n < 2:
            return los
        iu, ju = np.triu_indices(n, 1)
        ok = ~self.segments_blocked(P[iu], P[ju])
        los[iu, ju] = ok
        los[ju, iu] = ok
        return los

    # ------------------------------------------------------------ motion
    def resolve_motion(
        self, P_old: np.ndarray, P_new: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Clamp to bounds, then forbid any segment through an obstacle using axis sliding.

        Returns (resolved positions, x_blocked, y_blocked). A blocked axis means that component of
        the motion was cancelled (callers zero the corresponding velocity component).
        """
        P_new = np.clip(P_new, 0.0, self.bounds)
        out = P_new.copy()
        bx = np.zeros(len(P_new), dtype=bool)
        by = np.zeros(len(P_new), dtype=bool)
        if self.n_obstacles == 0:
            return out, bx, by
        hit = self.segments_blocked(P_old, P_new)
        if not hit.any():
            return out, bx, by
        idx = np.flatnonzero(hit)
        old, new = P_old[idx], P_new[idx]
        x_only = np.column_stack([new[:, 0], old[:, 1]])
        y_only = np.column_stack([old[:, 0], new[:, 1]])
        ok_x = ~self.segments_blocked(old, x_only)
        ok_y = ~self.segments_blocked(old, y_only)
        res = old.copy()
        res[ok_x] = x_only[ok_x]  # slide along x, y motion cancelled
        use_y = ~ok_x & ok_y
        res[use_y] = y_only[use_y]  # slide along y, x motion cancelled
        out[idx] = res
        by[idx] = ok_x | ~ok_y  # y cancelled when sliding in x or when fully blocked
        bx[idx] = ~ok_x  # x cancelled when sliding in y or fully blocked
        return out, bx, by

    # ------------------------------------------------------------ sampling
    def sample_free(
        self, rng: np.random.Generator, n: int, margin: float = 0.0, clearance: float = 0.0
    ) -> np.ndarray:
        """Uniform samples in [margin, W-margin] x [margin, H-margin] outside inflated obstacles."""
        lo = np.array([margin, margin], float)
        hi = np.array([self.width - margin, self.height - margin], float)
        out = np.empty((0, 2))
        for _ in range(1000):
            need = n - len(out)
            if need <= 0:
                break
            cand = rng.uniform(lo, hi, size=(max(need * 2, 8), 2))
            ok = ~self._inside_inflated(cand, clearance)
            out = np.vstack([out, cand[ok]])
        if len(out) < n:
            raise RuntimeError("could not sample enough free-space points; arena too cluttered")
        return out[:n]

    def _inside_inflated(self, P: np.ndarray, clearance: float) -> np.ndarray:
        if self.n_obstacles == 0:
            return np.zeros(len(P), dtype=bool)
        lo, hi = self.lo - clearance, self.hi + clearance
        inside = (P[:, None, :] >= lo[None]) & (P[:, None, :] <= hi[None])
        return inside.all(axis=2).any(axis=1)
