import numpy as np
import pytest

from swarmscout.stats import bootstrap_ci, holm, paired_wilcoxon, prob_improvement


def test_identical_samples_give_p_one():
    x = np.arange(20, dtype=float)
    r = paired_wilcoxon(x, x)
    assert r["p"] == 1.0 and r["mean_diff"] == 0.0


def test_clear_shift_is_detected():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 100)
    r = paired_wilcoxon(a + 0.5, a + rng.normal(0, 0.1, 100))
    assert r["p"] < 1e-6 and r["mean_diff"] > 0.4


def test_holm_matches_hand_computation():
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone max -> 0.06
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_bootstrap_ci_coverage_seeded():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(200):
        _, lo, hi = bootstrap_ci(
            rng.normal(0, 1, 50), n_resamples=2000, seed=int(rng.integers(1e9))
        )
        hits += lo <= 0 <= hi
    assert 0.90 <= hits / 200 <= 0.99  # nominal 95%


def test_bootstrap_ci_handles_nan_and_constant():
    m, lo, hi = bootstrap_ci([1.0, np.nan, 1.0])
    assert m == lo == hi == 1.0
    assert all(np.isnan(v) for v in bootstrap_ci([np.nan]))


def test_prob_improvement_ties():
    assert prob_improvement([1, 2, 3], [1, 1, 4]) == pytest.approx((0.5 + 1 + 0) / 3)


def test_paired_requires_equal_length():
    with pytest.raises(ValueError):
        paired_wilcoxon([1, 2], [1, 2, 3])
