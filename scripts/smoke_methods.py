"""Development smoke run of every method in both scenarios (dev seeds only; not evaluation data).

Usage:  python scripts/smoke_methods.py [seed ...]      (default seeds: 500 501)
"""

from __future__ import annotations

import sys

from swarmscout.config import load_scenario
from swarmscout.experiments.methods import METHODS
from swarmscout.sim import run_scenario


def main(seeds: list[int]) -> None:
    for sc in ("open", "obstacles"):
        for name, overrides in METHODS.items():
            if name == "local_gated_tuned":
                continue
            cfg = load_scenario(f"configs/scenarios/{sc}.yaml", overrides)
            for seed in seeds:
                r = run_scenario(cfg, seed)
                m = r.metrics
                print(
                    f"{sc:9s} {name:17s} s{seed} O1={m['obs_rate_k1']:.3f} "
                    f"O3={m['obs_rate_k3']:.3f} coll={m['collisions_total']:.0f} "
                    f"viol={m['obstacle_violations']:.0f} msgs={m['msgs_per_agent_step']:.2f} "
                    f"t={r.wall_time_s:.2f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [500, 501])
