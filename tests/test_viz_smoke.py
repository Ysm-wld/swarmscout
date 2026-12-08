import json

import numpy as np
import pytest
import yaml

from swarmscout.config import load_scenario
from swarmscout.experiments.sweep import load_experiment, run_sweep
from swarmscout.sim import run_scenario

from .conftest import ROOT, SCENARIOS


def _save_log(tmp_path, method_overrides, name):
    cfg = load_scenario(
        SCENARIOS / "obstacles.yaml",
        {**method_overrides, "run.steps": 12, "run.log_trajectory": True},
    )
    res = run_scenario(cfg, 1)
    p = tmp_path / f"{name}.npz"
    np.savez_compressed(p, **res.trajectory, label=np.array(name), seed=np.array(1))
    return p


def test_replay_renders_side_by_side_gif(tmp_path):
    pytest.importorskip("pygame")
    iio = pytest.importorskip("imageio.v3")
    from swarmscout.viz.replay import render_replay

    a = _save_log(tmp_path, {}, "gated")
    b = _save_log(tmp_path, {"controller.params.pursuit_radius": float("inf")}, "share-all")
    out = render_replay([str(a), str(b)], str(tmp_path / "r.gif"), every=4)
    frames = iio.imread(out)
    assert frames.shape[0] == 3 and frames.shape[2] > frames.shape[1]  # 3 frames, wide canvas


def test_figures_from_csv_only(tmp_path):
    from swarmscout.viz.figures import make_all_figures

    exp = tmp_path / "e1_main.yaml"
    exp.write_text(
        yaml.safe_dump(
            {
                "name": "e1_main",
                "scenarios": ["configs/scenarios/open.yaml", "configs/scenarios/obstacles.yaml"],
                "methods": ["local_gated", "local_share_all", "local_nocomm"],
                "seeds": {"start": 1000, "count": 3},
                "overrides": {"run.steps": 40},
            }
        )
    )
    out = run_sweep(load_experiment(exp, root=ROOT), tmp_path / "e1", repo_root=ROOT).parent
    figs = make_all_figures(tmp_path / "summary", [out], tmp_path / "figs")
    names = {p.name for p in figs}
    assert {"f1_main_comparison.png", "f3_timeline_open.png"} <= names
    assert all(p.stat().st_size > 10_000 for p in figs)
    assert json.loads((out / "manifest.json").read_text())["experiment"] == "e1_main"
