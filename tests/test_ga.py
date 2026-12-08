import json

import numpy as np
import pytest
import yaml

from swarmscout.config import ConfigError
from swarmscout.experiments.sweep import load_experiment
from swarmscout.tuning.ga import GAConfig, GeneSpec, GeneticTuner, assert_disjoint

from .conftest import ROOT

GENES = (GeneSpec("a", -5, 5), GeneSpec("b", -5, 5), GeneSpec("n", 1, 10, integer=True))


def _cfg(**kw):
    return GAConfig(
        name="t", scenarios=(), base_method="local_gated", genes=GENES, train_seeds=(0,), **kw
    )


def _fitness(pop):  # known optimum at a=1, b=-2, n=7
    return -((pop[:, 0] - 1) ** 2 + (pop[:, 1] + 2) ** 2 + (pop[:, 2] - 7) ** 2)


def _run(cfg, gens):
    t = GeneticTuner(cfg)
    pop = t.initial_population()
    best = []
    for _ in range(gens):
        f = _fitness(pop)
        best.append(f.max())
        pop = t.next_generation(pop, f)
    return np.array(best), pop


def test_ga_improves_and_elitism_is_monotone():
    best, pop = _run(_cfg(pop_size=30, ga_seed=1), 40)
    assert (np.diff(best) >= 0).all()  # elitism: best never lost
    assert best[-1] > best[0] and best[-1] > -1.0


def test_bounds_and_integer_genes_respected():
    _, pop = _run(_cfg(pop_size=20, mutation_rate=1.0, mutation_sigma_frac=2.0), 10)
    assert (pop[:, :2] >= -5).all() and (pop[:, :2] <= 5).all()
    assert np.array_equal(pop[:, 2], np.round(pop[:, 2])) and pop[:, 2].min() >= 1


def test_deterministic_for_fixed_seed():
    a = _run(_cfg(ga_seed=3), 5)[1]
    b = _run(_cfg(ga_seed=3), 5)[1]
    assert np.array_equal(a, b)


def test_tournament_prefers_fitter():
    t = GeneticTuner(_cfg(tourney_k=4))
    pop = np.arange(8, dtype=float)[:, None].repeat(3, axis=1)
    fit = np.arange(8, dtype=float)
    picks = [t.tournament(pop, fit)[0] for _ in range(300)]
    assert np.mean(picks) > 4.5  # better than uniform (3.5)


def test_seed_disjointness_enforced(tmp_path):
    assert_disjoint((0, 29), tuple(range(10000, 10100)))
    with pytest.raises(ConfigError, match="overlap"):
        assert_disjoint((0, 29), (28, 29, 30))
    tuned = tmp_path / "best.json"
    tuned.write_text(json.dumps({"params": {"w": 0.5}, "train_seeds": [0, 29]}))
    exp = tmp_path / "e.yaml"
    exp.write_text(
        yaml.safe_dump(
            {
                "name": "e",
                "scenarios": ["configs/scenarios/open.yaml"],
                "methods": ["local_gated_tuned"],
                "method_params": {"local_gated_tuned": str(tuned)},
                "seeds": {"start": 20, "count": 5},
            }
        )
    )
    with pytest.raises(ConfigError, match="overlap"):
        load_experiment(exp, root=ROOT)
