import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmscout.config import ArenaCfg, FailureCfg, SwarmCfg
from swarmscout.swarm import clip_velocity, failure_schedule, init_swarm, integrate
from swarmscout.world.arena import Arena

from .conftest import V2_OBSTACLES

OBST = Arena(ArenaCfg(obstacles=V2_OBSTACLES))


def test_axis_and_norm_clipping():
    v = np.array([[10.0, -10.0], [3.0, 4.0]])
    assert np.allclose(clip_velocity(v, SwarmCfg(v_max=5.5)), [[5.5, -5.5], [3.0, 4.0]])
    n = clip_velocity(v, SwarmCfg(v_max=5.0, speed_clip="norm"))
    assert np.allclose(np.linalg.norm(n, axis=1), [5.0, 5.0])


def test_init_in_free_space():
    s = init_swarm(SwarmCfg(n_agents=200), OBST, np.random.default_rng(0))
    assert not OBST.inside_obstacle(s.pos).any() and s.alive.all()


def test_dead_agents_do_not_move():
    cfg = SwarmCfg(n_agents=4)
    s = init_swarm(cfg, OBST, np.random.default_rng(1))
    s.alive[[0, 2]] = False
    s2 = integrate(s, np.full((4, 2), 3.0), cfg, OBST)
    assert np.array_equal(s2.pos[[0, 2]], s.pos[[0, 2]])
    assert not np.array_equal(s2.pos[[1, 3]], s.pos[[1, 3]])
    assert (s2.vel[[0, 2]] == 0).all()


def test_failure_schedule_reproducible_and_sized():
    cfg = SwarmCfg(n_agents=20, failure=FailureCfg(at_step=50, fraction=0.25))
    a = failure_schedule(cfg, np.random.default_rng(3))
    b = failure_schedule(cfg, np.random.default_rng(3))
    assert a[0] == 50 and len(a[1]) == 5 and np.array_equal(a[1], b[1])
    assert failure_schedule(SwarmCfg(n_agents=20), np.random.default_rng(3))[1].size == 0


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 10_000), st.sampled_from(["axis", "norm"]))
def test_property_invariants_over_random_walks(seed, clip):
    """Random commanded velocities for 60 steps: in bounds, never inside, speed limited."""
    cfg = SwarmCfg(n_agents=16, speed_clip=clip)
    rng = np.random.default_rng(seed)
    s = init_swarm(cfg, OBST, rng)
    for _ in range(60):
        s_new = integrate(s, rng.normal(0, 8, size=(16, 2)), cfg, OBST)
        assert OBST.in_bounds(s_new.pos).all()
        assert not OBST.inside_obstacle(s_new.pos).any()
        assert not OBST.segments_blocked(s.pos, s_new.pos).any()
        if clip == "axis":
            assert (np.abs(s_new.vel) <= cfg.v_max + 1e-12).all()
        else:
            assert (np.linalg.norm(s_new.vel, axis=1) <= cfg.v_max + 1e-9).all()
        assert np.isfinite(s_new.pos).all()
        s = s_new
