import numpy as np
from scipy import stats

from swarmscout.config import ArenaCfg, SensingCfg
from swarmscout.information import NO_INFO, InfoState, sense
from swarmscout.world.arena import Arena

OPEN = Arena(ArenaCfg())
BOX = Arena(ArenaCfg(obstacles=((400, 300, 100, 100),)))
TARGET = np.array([450.0, 200.0])


def _sense(pos, arena=OPEN, alive=None, seed=0, **kw):
    cfg = SensingCfg(**{"radius": 120, "p_detect": 1.0, "noise_std": 0.0, **kw})
    alive = np.ones(len(pos), bool) if alive is None else alive
    info = InfoState.empty(len(pos))
    det, meas = sense(pos, alive, TARGET, arena, cfg, np.random.default_rng(seed), info, t=7)
    return det, meas, info


def test_radius_limit():
    pos = np.array([[450, 200 + 119.9], [450, 200 + 120.0], [450, 200 + 120.1]])
    det, _, _ = _sense(pos)
    assert det.tolist() == [True, True, False]


def test_occlusion_blocks_detection():
    # box spans y 300..400; target at y=200: agent above the box sees it, agent below is occluded
    pos = np.array([[450.0, 290.0], [450.0, 405.0]])
    det, _, _ = _sense(pos, arena=BOX, radius=300)
    assert det.tolist() == [True, False]
    det_no_occ, _, _ = _sense(pos, arena=BOX, radius=300, occlusion=False)
    assert det_no_occ.tolist() == [True, True]


def test_dead_agents_never_detect():
    pos = np.array([[450.0, 210.0], [450.0, 190.0]])
    det, _, info = _sense(pos, alive=np.array([False, True]))
    assert det.tolist() == [False, True]
    assert info.own_t[0] == NO_INFO and info.own_t[1] == 7


def test_detection_rate_matches_p():
    pos = np.tile(TARGET + [0, 10], (20_000, 1))
    det, _, _ = _sense(pos, p_detect=0.9, seed=11)
    lo, hi = stats.binomtest(int(det.sum()), len(det), 0.9).proportion_ci(0.99)
    assert lo <= 0.9 <= hi


def test_noise_statistics_and_memory_update():
    pos = np.tile(TARGET, (20_000, 1))
    det, meas, info = _sense(pos, noise_std=8.0, seed=3)
    err = meas[det] - TARGET
    assert np.allclose(err.mean(axis=0), 0, atol=0.3)
    assert np.allclose(err.std(axis=0), 8.0, rtol=0.03)
    assert np.array_equal(info.bel_pos[det], meas[det]) and (info.bel_t[det] == 7).all()


def test_rng_consumption_independent_of_positions():
    """Same seed, different agent positions -> the stream is left in the same state."""
    rng_a, rng_b = np.random.default_rng(1), np.random.default_rng(1)
    cfg = SensingCfg()
    near = np.tile(TARGET, (10, 1))
    far = np.zeros((10, 2))
    sense(near, np.ones(10, bool), TARGET, OPEN, cfg, rng_a, InfoState.empty(10), 0)
    sense(far, np.ones(10, bool), TARGET, OPEN, cfg, rng_b, InfoState.empty(10), 0)
    assert rng_a.random() == rng_b.random()
