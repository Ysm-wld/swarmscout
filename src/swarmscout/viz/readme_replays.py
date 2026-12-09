"""Build the README replays: share-all vs gated, same seed, side by side, both scenarios.

The seed is fixed in advance (the first evaluation seed, 1000) rather than picked for looks.
Usage:  python -m swarmscout.viz.readme_replays [seed]
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
OUT = Path("docs/figures")
LOGS = Path("results/replays")


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    for scenario in ("open", "obstacles"):
        paths = []
        for method in ("local_share_all", "local_gated"):
            npz = LOGS / f"{scenario}_{method}_s{SEED}.npz"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "swarmscout.cli",
                    "run",
                    f"configs/scenarios/{scenario}.yaml",
                    "--method",
                    method,
                    "--seed",
                    str(SEED),
                    "--log",
                    str(npz),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            paths.append(str(npz))
        gif = OUT / f"replay_{scenario}_shareall_vs_gated.gif"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "swarmscout.cli",
                "replay",
                *paths,
                "-o",
                str(gif),
                "--every",
                "3",
                "--fps",
                "15",
                "--max-steps",
                "360",
                "--labels",
                "share-all (every informed agent pursues)",
                "gated (only nearby agents pursue)",
            ],
            check=True,
        )
        print(gif)


if __name__ == "__main__":
    main()
