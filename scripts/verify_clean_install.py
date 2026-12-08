"""Clean-install verification: fresh venv -> pinned requirements -> package -> documented commands.

Usage:  python scripts/verify_clean_install.py [work_dir]
Creates a throwaway virtual environment in work_dir (default: a temp dir), installs
requirements.txt and the package (non-editable), then runs the README quick-start commands with a
reduced seed count and checks their outputs exist. Exits non-zero on any failure.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:], sep="\n")
        raise SystemExit(f"FAILED: {' '.join(cmd)}")
    return r


def main(work: str | None = None) -> None:
    work_dir = Path(work or tempfile.mkdtemp(prefix="swarmscout_clean_"))
    env_dir = work_dir / "venv"
    venv.EnvBuilder(with_pip=True, clear=True).create(env_dir)
    py = env_dir / ("Scripts" if os.name == "nt" else "bin") / "python"
    env = {
        **os.environ,
        "PYTHONNOUSERSITE": "1",
        "PYTHONIOENCODING": "utf-8",
        "SDL_VIDEODRIVER": "dummy",
        "PYGAME_HIDE_SUPPORT_PROMPT": "1",
    }
    sh([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"], env=env)
    sh([str(py), "-m", "pip", "install", "-q", "-r", str(REPO / "requirements.txt")], env=env)
    sh([str(py), "-m", "pip", "install", "-q", str(REPO)], env=env)
    cli = [str(py), "-m", "swarmscout.cli"]
    sh([*cli, "--help"], env=env)
    run = sh(
        [
            *cli,
            "run",
            str(REPO / "configs/scenarios/obstacles.yaml"),
            "--method",
            "local_gated",
            "--seed",
            "1000",
        ],
        env=env,
    )
    metrics = json.loads(run.stdout)
    assert metrics["obstacle_violations"] == 0 and metrics["steps_completed"] == 600
    out = work_dir / "results" / "e1_main"
    sh(
        [
            *cli,
            "sweep",
            str(REPO / "configs/experiments/e1_main.yaml"),
            "--root",
            str(REPO),
            "--seeds",
            "2",
            "--workers",
            "2",
            "--out",
            str(out),
        ],
        env=env,
    )
    sh(
        [
            *cli,
            "report",
            str(out),
            "--summary-dir",
            str(work_dir / "summary"),
            "--figures",
            str(work_dir / "figures"),
        ],
        env=env,
    )
    npz = work_dir / "replay.npz"
    sh(
        [
            *cli,
            "run",
            str(REPO / "configs/scenarios/open.yaml"),
            "--seed",
            "1000",
            "--log",
            str(npz),
            "--set",
            "run.steps=60",
        ],
        env=env,
    )
    sh([*cli, "replay", str(npz), "-o", str(work_dir / "replay.gif")], env=env)
    expected = [
        out / "results.csv",
        out / "manifest.json",
        work_dir / "summary" / "e1_main_summary.csv",
        work_dir / "figures" / "f1_main_comparison.png",
        work_dir / "replay.gif",
    ]
    missing = [str(p) for p in expected if not p.exists()]
    if missing:
        raise SystemExit(f"FAILED: missing outputs {missing}")
    versions = sh(
        [
            str(py),
            "-c",
            "import sys,numpy,scipy,pandas,swarmscout;"
            "print(sys.version.split()[0],numpy.__version__,scipy.__version__,"
            "pandas.__version__,swarmscout.__version__)",
        ],
        env=env,
    ).stdout.strip()
    print(f"CLEAN INSTALL OK in {work_dir} (python numpy scipy pandas swarmscout = {versions})")


if __name__ == "__main__":
    main(*sys.argv[1:])
