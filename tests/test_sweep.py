import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from swarmscout.experiments.sweep import expand_jobs, load_experiment, run_sweep
from swarmscout.report import write_tables

from .conftest import ROOT


def _tiny_experiment(tmp_path: Path, **extra) -> Path:
    data = {
        "name": "tiny",
        "scenarios": ["configs/scenarios/open.yaml", "configs/scenarios/obstacles.yaml"],
        "methods": ["local_share_all", "local_gated"],
        "grid": {"comms.radius": [0, 200]},
        "seeds": {"start": 1000, "count": 3},
        "overrides": {"run.steps": 60},
        "analysis": {
            "comparisons": [
                {
                    "by": ["scenario", "method"],
                    "vary": "comms.radius",
                    "reference_value": 0,
                    "metrics": ["obs_rate_k1"],
                }
            ]
        },
        **extra,
    }
    p = tmp_path / "tiny.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_grid_expansion_count(tmp_path):
    spec = load_experiment(_tiny_experiment(tmp_path), root=ROOT)
    jobs = expand_jobs(spec)
    assert len(jobs) == 2 * 2 * 2 * 3
    assert {j.cell for j in jobs} == {"comms.radius=0", "comms.radius=200"}
    # grid overrides beat method defaults; shared overrides reach the scenario
    j = next(j for j in jobs if j.cell == "comms.radius=200")
    assert j.scenario_data["comms"]["radius"] == 200 and j.scenario_data["run"]["steps"] == 60


def test_unknown_experiment_key_rejected(tmp_path):
    from swarmscout.config import ConfigError

    with pytest.raises(ConfigError):
        load_experiment(_tiny_experiment(tmp_path, bogus=1), root=ROOT)


def test_serial_and_parallel_are_byte_identical(tmp_path):
    spec = load_experiment(_tiny_experiment(tmp_path), root=ROOT)
    a = run_sweep(spec, tmp_path / "serial", workers=1, repo_root=ROOT)
    b = run_sweep(spec, tmp_path / "parallel", workers=3, repo_root=ROOT)
    assert a.read_bytes() == b.read_bytes()
    again = run_sweep(spec, tmp_path / "again", workers=1, repo_root=ROOT)
    assert again.read_bytes() == a.read_bytes()


def test_manifest_and_report(tmp_path):
    spec = load_experiment(_tiny_experiment(tmp_path), root=ROOT)
    out = run_sweep(spec, tmp_path / "res", workers=1, repo_root=ROOT).parent
    man = json.loads((out / "manifest.json").read_text())
    for key in ("experiment", "n_runs", "seeds", "git", "environment", "configs", "analysis"):
        assert key in man
    assert man["n_runs"] == 24 and man["n_not_ok"] == 0
    assert {"numpy", "python", "swarmscout"} <= set(man["environment"])
    df = pd.read_csv(out / "results.csv")
    assert (df["status"] == "ok").all() and set(df["config_hash"]) <= set(man["configs"])
    paths = write_tables(out, tmp_path / "summary")
    summ = pd.read_csv(paths[0])
    assert {"obs_rate_k1_mean", "obs_rate_k1_lo", "obs_rate_k1_hi", "n_ok"} <= set(summ.columns)
    comp = pd.read_csv(paths[1])
    assert len(comp) == 4 and comp["p_holm"].between(0, 1).all()
