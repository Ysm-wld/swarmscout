import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmscout.config import ArenaCfg, TargetCfg
from swarmscout.legacy.v3_reference import MovingTargetEnv
from swarmscout.world.arena import Arena
from swarmscout.world.target import target_trajectory

from .conftest import V2_OBSTACLES

OPEN = Arena(ArenaCfg())
OBST = Arena(ArenaCfg(obstacles=V2_OBSTACLES))


def _continuous_segments(traj):
    """Consecutive position pairs, excluding the teleport segments that end at a relocation."""
    P = traj.positions
    keep = np.ones(len(P) - 1, dtype=bool)
    ends = traj.relocation_steps[traj.relocation_steps >= 1]
    keep[ends - 1] = False
    return P[:-1][keep], P[1:][keep]


def test_matches_v3_motion_before_first_relocation():
    """Between relocations the motion rule is exactly v3's (relocation draws use a new stream)."""
    traj = target_trajectory(TargetCfg(), OPEN, 119, np.random.default_rng(0))
    env = MovingTargetEnv(seed=0)
    ref = []
    for _ in range(119):
        env.update()
        ref.append(env.target.copy())
    assert np.allclose(traj.positions, np.array(ref))


def test_relocation_timing():
    traj = target_trajectory(TargetCfg(relocation_interval=50), OPEN, 600, np.random.default_rng(1))
    assert traj.relocation_steps.tolist() == list(range(49, 600, 50))


def test_same_seed_same_trajectory():
    a = target_trajectory(TargetCfg(), OBST, 600, np.random.default_rng(5))
    b = target_trajectory(TargetCfg(), OBST, 600, np.random.default_rng(5))
    assert np.array_equal(a.positions, b.positions)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 100_000), st.floats(0.5, 2.5))
def test_property_target_stays_valid(seed, speed_scale):
    traj = target_trajectory(
        TargetCfg(speed_scale=speed_scale), OBST, 2500, np.random.default_rng(seed)
    )
    P = traj.positions
    assert not OBST.inside_obstacle(P).any()
    assert OBST.in_bounds(P).all()
    A, B = _continuous_segments(traj)
    assert not OBST.segments_blocked(A, B).any()


def test_long_run_never_crosses_obstacles():
    traj = target_trajectory(TargetCfg(), OBST, 20_000, np.random.default_rng(123))
    A, B = _continuous_segments(traj)
    assert not OBST.segments_blocked(A, B).any()
    assert not OBST.inside_obstacle(traj.positions).any()
    assert OBST.in_bounds(traj.positions).all()
