"""Statistics for paired, seed-matched comparisons (ADR-013).

* bootstrap_ci        percentile bootstrap CI of the mean (fixed RNG -> reproducible tables)
* paired_wilcoxon     Wilcoxon signed-rank on per-seed differences
* holm                Holm-Bonferroni step-down adjustment within a family of tests
* prob_improvement    P(A > B) over seeds, ties counted as 1/2
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats


def bootstrap_ci(
    x: Sequence[float], level: float = 0.95, n_resamples: int = 10_000, seed: int = 12345
) -> tuple[float, float, float]:
    """Return (mean, low, high)."""
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (np.nan, np.nan, np.nan)
    if a.size == 1 or np.all(a == a[0]):
        return (float(a.mean()), float(a.mean()), float(a.mean()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_resamples, a.size))
    means = a[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return (float(a.mean()), float(lo), float(hi))


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same length (matched by seed)")
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    out = {
        "n": float(ok.sum()),
        "mean_diff": float(d.mean()) if d.size else np.nan,
        "median_diff": float(np.median(d)) if d.size else np.nan,
    }
    if d.size == 0 or np.all(d == 0):
        out.update(statistic=np.nan, p=1.0)
        return out
    res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    out.update(statistic=float(res.statistic), p=float(res.pvalue))
    return out


def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def prob_improvement(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return np.nan
    return float(((a[ok] > b[ok]) + 0.5 * (a[ok] == b[ok])).mean())
