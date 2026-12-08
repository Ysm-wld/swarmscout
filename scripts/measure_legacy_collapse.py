"""Measure the original v3 PSO's collapse over seeds 0-99 (evidence for the regression threshold).

Usage:  python scripts/measure_legacy_collapse.py [out_csv]
"""

from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

from swarmscout.legacy.v3_reference import run_reference


def main(out: str = "results/legacy/collapse.csv") -> None:
    rows = []
    for seed in range(100):
        sim = run_reference(seed)
        m = sim.metrics
        pos = np.array([d.pos for d in sim.drones])
        pairs = itertools.combinations(range(len(pos)), 2)
        pair_d = [np.linalg.norm(pos[i] - pos[j]) for i, j in pairs]
        rows.append(
            {
                "seed": seed,
                "final_spread": m.swarm_spread[-1],
                "final_avg_distance": m.avg_distance[-1],
                "final_success_pct": m.success_rate[-1],
                "mean_success_pct": float(np.mean(m.success_rate)),
                "pairs_within_2px": int(sum(d < 2.0 for d in pair_d)),
                "min_pair_distance": float(min(pair_d)),
            }
        )
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    spreads = np.array([r["final_spread"] for r in rows])
    print(
        f"wrote {path} | final spread median={np.median(spreads):.2f} "
        f"p90={np.percentile(spreads, 90):.2f} max={spreads.max():.2f} | "
        f"median pairs<2px={np.median([r['pairs_within_2px'] for r in rows]):.0f}/231"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
