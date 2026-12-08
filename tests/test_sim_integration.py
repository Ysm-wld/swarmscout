import math

import numpy as np
import pytest

from swarmscout.config import load_scenario
from swarmscout.experiments.methods import METHODS, method_overrides
from swarmscout.sim import Simulation, run_scenario

from .conftest import SCENARIOS

ALL = [m for m in METHODS if m != "local_gated_tuned"]


@pytest.mark.parametrize("scenario", ["open", "obstacles"])
@pytest.mark.parametrize("method", ALL)
def test_every_method_runs_end_to_end(scenario, method):
    cfg = load_scenario(
        SCENARIOS / f"{scenario}.yaml", method_overrides(method, {"run.steps": 150})
    )
    r = run_scenario(cfg, 7)
    m = r.metrics
    for key in (
        "obs_rate_k1",
        "obs_rate_k3",
        "track_err_mean",
        "collisions_total",
        "obstacle_violations",
        "first_detection",
        "reacq_events",
    ):
        assert key in m
    assert m["steps_completed"] == 150
    assert m["obstacle_violations"] == 0
    assert 0.0 <= m["obs_rate_k1"] <= 1.0 and m["obs_rate_k3"] <= m["obs_rate_k1"]
    if method.startswith("oracle") or method.startswith("legacy"):
        assert math.isnan(m["msgs_per_agent_step"])
    elif method == "local_nocomm":
        assert m["msgs_per_agent_step"] == 0.0


def test_same_seed_is_deterministic(obstacles_cfg):
    a = run_scenario(obstacles_cfg, 11)
    b = run_scenario(obstacles_cfg, 11)
    assert a.metrics == b.metrics
    for k in a.timeseries:
        assert np.array_equal(a.timeseries[k], b.timeseries[k])


def test_target_trajectory_identical_across_methods():
    trajs = []
    for method in ("legacy_v3_pso", "local_gated", "local_nocomm"):
        cfg = load_scenario(SCENARIOS / "obstacles.yaml", method_overrides(method))
        sim = Simulation(cfg)
        sim.reset(21)
        trajs.append(sim.target.positions)
    assert all(np.array_equal(trajs[0], t) for t in trajs[1:])


def test_failures_reduce_alive_count_at_scheduled_step(open_cfg):
    cfg = load_scenario(
        SCENARIOS / "open.yaml",
        {"swarm.failure": {"at_step": 50, "fraction": 0.5}, "run.steps": 80},
    )
    r = run_scenario(cfg, 2)
    alive = r.timeseries["n_alive"]
    assert (alive[:50] == 22).all() and (alive[50:] == 11).all()


def test_trajectory_logging_shapes():
    cfg = load_scenario(SCENARIOS / "obstacles.yaml", {"run.steps": 40, "run.log_trajectory": True})
    tr = run_scenario(cfg, 1).trajectory
    assert tr["pos"].shape == (40, 22, 2) and tr["target"].shape == (40, 2)
    assert tr["roles"].shape == (40, 22) and tr["obstacles"].shape == (5, 4)
    adj = np.unpackbits(tr["adj"], axis=-1, count=22).astype(bool)
    assert adj.shape == (40, 22, 22) and (adj == adj.transpose(0, 2, 1)).all()


def test_local_controller_sees_only_sensed_or_shared_information():
    """With sensing radius 0, local agents can never learn anything: no pursuers, no messages."""
    cfg = load_scenario(SCENARIOS / "open.yaml", {"sensing.radius": 0, "run.steps": 100})
    r = run_scenario(cfg, 4)
    assert (r.timeseries["n_pursuers"] == 0).all() and (r.timeseries["messages"] == 0).all()
    assert math.isnan(r.metrics["first_detection"])
