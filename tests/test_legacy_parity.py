"""Regression anchor: the port must reproduce the original v3 notebook exactly."""

import numpy as np
import pytest

from swarmscout.legacy.v3_reference import metric_hash, run_reference

PHASE1_HASH_SEED42 = "e2124e949736"


def test_v3_reference_reproduces_phase1_hash():
    sim = run_reference(42)
    assert metric_hash(sim.metrics) == PHASE1_HASH_SEED42


def test_v3_reference_known_final_state():
    m = run_reference(42).metrics
    assert len(m.avg_distance) == 300
    assert m.avg_distance[-1] == pytest.approx(112.4615740370, abs=1e-9)
    assert m.success_rate[-1] == 0.0


@pytest.mark.slow
def test_v3_collapse_is_reproduced_across_seeds():
    """The documented v3 failure mode: the swarm collapses onto itself.

    Threshold derived from the measured reference distribution
    (``python -m swarmscout.legacy.collapse``, 2026-10-21): over seeds 0-99 the final spread had
    median 2.56 px, p90 6.60 px, max 39.2 px.
    The bound of 10 px on the median leaves margin while still failing if the collapse disappears.
    """
    spreads = np.array([run_reference(s).metrics.swarm_spread[-1] for s in range(100)])
    assert np.median(spreads) < 10.0
