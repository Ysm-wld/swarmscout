import math

import numpy as np
import pytest
from scipy import stats

from swarmscout.config import ConfigError, ControllerCfg, load_scenario
from swarmscout.controllers import REGISTRY, Observation, make_controller
from swarmscout.controllers.common import WaypointExplorer, fastest_toward, separation
from swarmscout.controllers.pso import ROLE_PURSUE, ROLE_SEARCH
from swarmscout.information import InfoState
from swarmscout.legacy.v3_reference import run_reference
from swarmscout.sim import Simulation
from swarmscout.world.arena import Arena

from .conftest import SCENARIOS


def _obs(pos, t=100, info=None, vel=None, target=None):
    n = len(pos)
    return Observation(
        t=t,
        pos=np.asarray(pos, float),
        vel=np.zeros((n, 2)) if vel is None else vel,
        alive=np.ones(n, bool),
        info=info or InfoState.empty(n),
        adjacency=np.zeros((n, n), bool),
        detected=np.zeros(n, bool),
        oracle_target=target,
    )


def _local(open_cfg, **params):
    base = {"w": 0.0, "c1": 0.0, "c2": 1.0, "sep_gain": 0.0, "explore_gain": 0.0}
    c = make_controller(ControllerCfg("local_pso", {**base, **params}))
    c.reset(open_cfg, Arena(open_cfg.arena), np.random.default_rng(0))
    return c


def test_registry_and_validation():
    assert {"legacy_v3_pso", "oracle_pso_fixed", "oracle_greedy", "local_pso"} <= set(REGISTRY)
    with pytest.raises(ConfigError, match="unknown controller"):
        make_controller(ControllerCfg("nope", {}))
    with pytest.raises(ConfigError, match="unknown parameter"):
        make_controller(ControllerCfg("local_pso", {"speed": 3}))
    with pytest.raises(ConfigError, match="w must be"):
        make_controller(ControllerCfg("local_pso", {"w": 1.5}))
    with pytest.raises(ConfigError, match="pursuit_radius"):
        make_controller(ControllerCfg("local_pso", {"pursuit_radius": 0}))


def test_uninformed_agents_search_only(open_cfg):
    c = _local(open_cfg)
    c.act(_obs([[100, 100], [500, 300]]))
    assert (c.diagnostics()["role"] == ROLE_SEARCH).all()


def _info_with_belief(n, bel_xy, bel_t):
    info = InfoState.empty(n)
    info.bel_pos[:] = bel_xy
    info.bel_t[:] = bel_t
    return info


def test_gating_by_distance_and_share_all(open_cfg):
    pos = [[100.0, 100.0], [400.0, 100.0]]
    info = _info_with_belief(2, [150.0, 100.0], 100)
    gated = _local(open_cfg, pursuit_radius=150.0)
    v = gated.act(_obs(pos, t=100, info=info))
    assert gated.diagnostics()["role"].tolist() == [ROLE_PURSUE, ROLE_SEARCH]
    assert v[0, 0] > 0  # pursuer pulled towards the estimate (to its right)
    share_all = _local(open_cfg, pursuit_radius=math.inf)
    share_all.act(_obs(pos, t=100, info=info))
    assert (share_all.diagnostics()["role"] == ROLE_PURSUE).all()


def test_belief_expires_after_age_max(open_cfg):
    pos = [[100.0, 100.0]]
    info = _info_with_belief(1, [120.0, 100.0], 60)
    c = _local(open_cfg, age_max=40)
    c.act(_obs(pos, t=100, info=info))  # age 40 -> still fresh
    assert c.diagnostics()["role"][0] == ROLE_PURSUE
    c.act(_obs(pos, t=101, info=info))  # age 41 -> expired
    assert c.diagnostics()["role"][0] == ROLE_SEARCH


def test_local_controller_never_needs_oracle(open_cfg):
    c = _local(open_cfg)
    assert not c.requires_oracle
    c.act(_obs([[1.0, 1.0]], target=None))  # must not raise without the true target


def _record_oracle_field(sim: Simulation, steps: int) -> list:
    """Wrap the controller's act() and record what it received as ``oracle_target``."""
    seen: list = []
    inner = sim.controller.act

    def spy(obs):
        seen.append(obs.oracle_target)
        return inner(obs)

    sim.controller.act = spy
    for _ in range(steps):
        sim.step()
    return seen


def test_no_oracle_leak_in_simulation(open_cfg, obstacles_cfg):
    for cfg in (open_cfg, obstacles_cfg):
        sim = Simulation(cfg)
        sim.reset(3)
        seen = _record_oracle_field(sim, 30)
        assert seen and all(x is None for x in seen)
    oracle = load_scenario(SCENARIOS / "open.yaml", {"controller.name": "oracle_greedy"})
    sim = Simulation(oracle)
    sim.reset(3)
    got = _record_oracle_field(sim, 1)
    assert got[0] is not None and np.allclose(got[0], sim.target.positions[0])


def test_separation_pushes_apart_symmetrically():
    pos = np.array([[100.0, 100.0], [105.0, 100.0], [500.0, 500.0]])
    rep = separation(pos, np.ones(3, bool), radius=20.0)
    assert rep[0, 0] < 0 < rep[1, 0] and np.allclose(rep[0], -rep[1]) and np.allclose(rep[2], 0)
    same = separation(np.array([[1.0, 1.0], [1.0, 1.0]]), np.ones(2, bool), 20.0)
    assert np.isfinite(same).all() and np.linalg.norm(same[0]) > 0


def test_dead_agents_get_no_separation_but_still_repel():
    pos = np.array([[100.0, 100.0], [105.0, 100.0]])
    rep = separation(pos, np.array([True, False]), radius=20.0)
    assert rep[0, 0] < 0 and np.allclose(rep[1], 0)


def test_fastest_toward_does_not_overshoot(open_cfg):
    d = np.array([[3.0, 0.0], [100.0, 100.0]])
    v = fastest_toward(d, np.linalg.norm(d, axis=1), open_cfg.swarm)
    assert np.allclose(v[0], [3.0, 0.0])
    assert np.allclose(v[1], [5.5, 5.5])  # per-axis clip allows the full diagonal


def test_waypoint_explorer_resamples_when_stuck(open_cfg):
    ex = WaypointExplorer(1, Arena(open_cfg.arena), np.random.default_rng(1), stuck_steps=5)
    pos = np.array([[300.0, 300.0]])
    ex.init(pos)
    ex.wp[:] = [900.0, 600.0]
    first = ex.wp.copy()
    for _ in range(5):
        ex.update(pos, np.array([True]))
    assert not np.allclose(ex.wp, first) and ex.resamples == 2  # init + 1 stuck resample


def test_oracle_greedy_moves_toward_target(open_cfg):
    c = make_controller(ControllerCfg("oracle_greedy", {"sep_gain": 0.0}))
    c.reset(open_cfg, Arena(open_cfg.arena), np.random.default_rng(0))
    v = c.act(_obs([[100.0, 100.0]], target=np.array([200.0, 100.0])))
    assert v[0, 0] == pytest.approx(5.5) and v[0, 1] == pytest.approx(0.0)


def _mean_distance_per_run(cfg, seed):
    sim = Simulation(cfg)
    sim.reset(seed)
    ds = []
    while sim.t < cfg.run.steps:
        t = sim.t
        sim.step()
        ds.append(np.linalg.norm(sim.state.pos - sim.target.positions[t], axis=1).mean())
    return float(np.mean(ds))


@pytest.mark.slow
def test_framework_legacy_matches_reference_in_distribution():
    """The framework port of v3 must behave like the original (same rules, different RNG)."""
    cfg = load_scenario(
        SCENARIOS / "open.yaml",
        {"controller.name": "legacy_v3_pso", "run.steps": 300, "swarm.init_margin": 80},
    )
    framework = [_mean_distance_per_run(cfg, s) for s in range(100)]
    reference = [float(np.mean(run_reference(s).metrics.avg_distance)) for s in range(100)]
    p = stats.ks_2samp(framework, reference).pvalue
    assert p > 0.01, f"KS p={p:.4f}: framework legacy differs from the original"
