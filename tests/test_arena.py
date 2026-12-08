import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmscout.config import ArenaCfg
from swarmscout.world.arena import Arena

from .conftest import V2_OBSTACLES

ARENA = Arena(ArenaCfg(obstacles=V2_OBSTACLES))
BOX = Arena(ArenaCfg(obstacles=((100, 100, 100, 100),)))


def test_inside_is_strict_interior():
    P = np.array([[150, 150], [100, 150], [200, 200], [99, 150], [150, 201]], float)
    assert BOX.inside_obstacle(P).tolist() == [True, False, False, False, False]


def test_segment_blocking_cases():
    A = np.array([[50, 150], [50, 100], [50, 50], [150, 50], [50, 50]], float)
    B = np.array([[250, 150], [250, 100], [100, 100], [150, 99], [250, 250]], float)
    # through, along edge (grazing), touching corner, stops short, diagonal through
    assert BOX.segments_blocked(A, B).tolist() == [True, False, False, False, True]


def test_line_of_sight_and_pairwise_symmetry():
    P = np.array([[50, 150], [250, 150], [150, 50]], float)
    los = BOX.pairwise_line_of_sight(P)
    assert (los == los.T).all() and los.diagonal().all()
    assert not los[0, 1] and los[0, 2] and los[1, 2]
    assert BOX.line_of_sight(P, np.array([150.0, 20.0])).tolist() == [True, True, True]


def test_resolve_motion_slides_along_wall():
    old = np.array([[95.0, 150.0]])
    new = np.array([[105.0, 155.0]])  # moving right into the box's left wall and slightly up
    out, bx, by = BOX.resolve_motion(old, new)
    assert np.allclose(out, [[95.0, 155.0]]) and bx[0] and not by[0]


def test_resolve_motion_clamps_bounds():
    out, _, _ = BOX.resolve_motion(np.array([[5.0, 5.0]]), np.array([[-10.0, 700.0]]))
    assert np.allclose(out, [[0.0, 650.0]])


def test_sample_free_respects_obstacles_and_margin():
    rng = np.random.default_rng(0)
    P = ARENA.sample_free(rng, 2000, margin=80, clearance=5)
    assert not ARENA.inside_obstacle(P).any()
    assert (P >= 80).all() and (P[:, 0] <= 920).all() and (P[:, 1] <= 570).all()


@settings(max_examples=300, deadline=None)
@given(
    st.integers(0, 10_000),
    st.floats(-5.5, 5.5),
    st.floats(-5.5, 5.5),
)
def test_property_resolved_motion_never_enters_obstacle(seed, vx, vy):
    rng = np.random.default_rng(seed)
    P = ARENA.sample_free(rng, 64)
    out, _, _ = ARENA.resolve_motion(P, P + np.array([vx, vy]))
    assert not ARENA.inside_obstacle(out).any()
    assert ARENA.in_bounds(out).all()
    assert not ARENA.segments_blocked(P, out).any()
