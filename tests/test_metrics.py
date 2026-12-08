import math

import numpy as np

from swarmscout.config import ArenaCfg, RunCfg
from swarmscout.metrics import MetricsAccumulator, _components
from swarmscout.world.arena import Arena

ARENA = Arena(ArenaCfg())


def _acc(n=3, steps=10, reloc=(), ks=(1, 2)):
    return MetricsAccumulator(
        n, steps, RunCfg(steps=steps, k_observers=ks), ARENA, 5.0, np.array(reloc, int)
    )


def _update(acc, t, pos, target, alive=None, msgs=0):
    n = len(pos)
    acc.update(
        t,
        np.asarray(pos, float),
        np.ones(n, bool) if alive is None else alive,
        np.asarray(target, float),
        np.zeros(n, bool),
        msgs,
        np.zeros((n, n), bool),
        None,
        np.zeros(n),
    )


def test_observation_rates_hand_computed():
    acc = _acc(n=3, steps=4)
    far, tgt = [900, 600], [100, 100]
    _update(acc, 0, [[100, 100], [110, 100], far], tgt)  # 2 within 50
    _update(acc, 1, [[100, 100], far, far], tgt)  # 1 within
    _update(acc, 2, [far, far, far], tgt)  # 0
    _update(acc, 3, [[100, 149], [100, 151], far], tgt)  # boundary: 49 within, 51 out
    s = acc.summary()
    assert s["obs_rate_k1"] == 0.75 and s["obs_rate_k2"] == 0.25
    assert s["first_capture"] == 0.0


def test_reacquisition_with_censoring():
    acc = _acc(n=1, steps=12, reloc=(2, 6, 10))
    tgt, near, far = [100, 100], [[100, 100]], [[900, 600]]
    seq = [near, near, far, far, near, near, far, far, far, far, far, far]
    for t, p in enumerate(seq):
        _update(acc, t, p, tgt)
    times, censored = acc.reacquisition()
    # reloc at 2 -> first observed at 4 (2 steps); reloc at 6 -> none before 10 (censored);
    # reloc at 10 -> none before end (censored)
    assert times == [2] and censored == 2
    s = acc.summary()
    assert s["reacq_median"] == 2.0 and math.isclose(s["reacq_censored_frac"], 2 / 3)


def test_collisions_exclude_dead_pairs_and_messages():
    acc = _acc(n=3, steps=1)
    pos = [[100, 100], [104, 100], [108, 100]]  # pairs (0,1)=4, (1,2)=4, (0,2)=8 all < 10
    _update(acc, 0, pos, [500, 500], alive=np.array([True, False, False]), msgs=6)
    s = acc.summary()
    assert s["collisions_total"] == 2.0  # (0,1) and (0,2); dead-dead (1,2) excluded
    assert s["msgs_per_agent_step"] == 2.0


def test_components():
    adj = np.zeros((4, 4), bool)
    adj[0, 1] = adj[1, 0] = True
    assert _components(adj, np.ones(4, bool)) == 3
    assert _components(adj, np.array([True, True, False, False])) == 1
    assert _components(adj, np.zeros(4, bool)) == 0
