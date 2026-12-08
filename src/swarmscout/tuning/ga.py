"""GA tuning of the gated local policy, re-using the original v3 GA operators (ADR-011).

Operators (from the v3 notebook's GA2Simulation): tournament selection (k=4), uniform crossover
(per gene), Gaussian mutation (per-gene probability, sigma = 10% of the range, clipped to bounds),
elitism (top 20% copied). The chromosome is the controller's parameter vector, not drone
positions, so the GA does offline policy tuning instead of teleporting agents.

Fitness = mean ``obs_rate_k3`` over the TRAINING seeds in every listed scenario (common random
numbers: every candidate sees the same seeds). The held-out evaluation lives in a separate
experiment (e4_heldout.yaml) on disjoint seeds; ``load_experiment`` refuses overlapping seeds.
Separation parameters are deliberately NOT tuned (they trade safety for tracking).
"""

from __future__ import annotations

import csv
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ConfigError, apply_overrides, load_yaml, scenario_from_dict
from ..experiments.manifest import environment, git_state
from ..experiments.methods import method_overrides
from ..sim import run_scenario

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GeneSpec:
    name: str
    low: float
    high: float
    integer: bool = False


@dataclass(frozen=True)
class GAConfig:
    name: str
    scenarios: tuple[str, ...]
    base_method: str
    genes: tuple[GeneSpec, ...]
    train_seeds: tuple[int, ...]
    metric: str = "obs_rate_k3"
    pop_size: int = 20
    generations: int = 15
    tourney_k: int = 4
    crossover_rate: float = 1.0
    mutation_rate: float = 0.15
    mutation_sigma_frac: float = 0.10
    elite_frac: float = 0.20
    ga_seed: int = 7
    seed_with_default: bool = True
    overrides: dict | None = None


def load_ga_config(path: str | Path, root: str | Path = ".") -> GAConfig:
    d = load_yaml(path)
    root = Path(root)
    genes = tuple(
        GeneSpec(g["name"], float(g["low"]), float(g["high"]), bool(g.get("integer", False)))
        for g in d["genes"]
    )
    s = d["train_seeds"]
    seeds = tuple(range(int(s["start"]), int(s["start"]) + int(s["count"])))
    kw = {
        k: d[k]
        for k in (
            "metric",
            "pop_size",
            "generations",
            "tourney_k",
            "crossover_rate",
            "mutation_rate",
            "mutation_sigma_frac",
            "elite_frac",
            "ga_seed",
            "seed_with_default",
        )
        if k in d
    }
    return GAConfig(
        name=d.get("name", Path(path).stem),
        scenarios=tuple(str(root / p) for p in d["scenarios"]),
        base_method=d.get("base_method", "local_gated"),
        genes=genes,
        train_seeds=seeds,
        overrides=d.get("overrides") or {},
        **kw,
    )


# ------------------------------------------------------------------------- GA operators (v3)
class GeneticTuner:
    def __init__(self, cfg: GAConfig, defaults: dict[str, float] | None = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.ga_seed)
        self.lo = np.array([g.low for g in cfg.genes])
        self.hi = np.array([g.high for g in cfg.genes])
        self.integer = np.array([g.integer for g in cfg.genes])
        self.defaults = defaults

    def repair(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, self.lo, self.hi)
        return np.where(self.integer, np.round(x), x)

    def initial_population(self) -> np.ndarray:
        pop = self.rng.uniform(self.lo, self.hi, size=(self.cfg.pop_size, len(self.lo)))
        if self.cfg.seed_with_default and self.defaults is not None:
            pop[0] = [self.defaults[g.name] for g in self.cfg.genes]
        return np.array([self.repair(p) for p in pop])

    def tournament(self, pop: np.ndarray, fit: np.ndarray) -> np.ndarray:
        k = min(self.cfg.tourney_k, len(pop))
        idx = self.rng.choice(len(pop), size=k, replace=False)
        return pop[idx[np.argmax(fit[idx])]].copy()  # maximize

    def crossover(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.rng.random() >= self.cfg.crossover_rate:
            return a.copy()
        mask = self.rng.random(len(a)) < 0.5
        return np.where(mask, a, b)

    def mutate(self, x: np.ndarray) -> np.ndarray:
        sigma = self.cfg.mutation_sigma_frac * (self.hi - self.lo)
        hit = self.rng.random(len(x)) < self.cfg.mutation_rate
        return self.repair(x + hit * self.rng.normal(0.0, sigma))

    def next_generation(self, pop: np.ndarray, fit: np.ndarray) -> np.ndarray:
        n_elite = max(1, int(len(pop) * self.cfg.elite_frac))
        elite = pop[np.argsort(-fit)[:n_elite]].copy()
        children = [
            self.mutate(self.crossover(self.tournament(pop, fit), self.tournament(pop, fit)))
            for _ in range(len(pop) - n_elite)
        ]
        return np.vstack([elite, *children]) if children else elite


# ------------------------------------------------------------------------- evaluation
def _eval_job(job: tuple[dict, int, str]) -> float:
    data, seed, metric = job
    return float(run_scenario(scenario_from_dict(data), seed).metrics[metric])


def _key(x: np.ndarray) -> tuple:
    return tuple(round(float(v), 6) for v in x)


class Evaluator:
    def __init__(self, cfg: GAConfig, workers: int):
        self.cfg, self.workers = cfg, workers
        self.cache: dict[tuple, float] = {}
        self.bases = []
        for p in cfg.scenarios:
            d = load_yaml(p)
            d.setdefault("name", Path(p).stem)
            self.bases.append(
                apply_overrides(d, {**cfg.overrides, **method_overrides(cfg.base_method)})
            )
        self.n_runs = 0
        self.pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None

    def params(self, x: np.ndarray) -> dict[str, Any]:
        out = {}
        for g, v in zip(self.cfg.genes, x, strict=True):
            out[g.name] = int(v) if g.integer else float(v)
        return out

    def evaluate(self, pop: np.ndarray) -> np.ndarray:
        todo = [x for x in {_key(x): x for x in pop}.values() if _key(x) not in self.cache]
        jobs, owners = [], []
        for x in todo:
            ov = {f"controller.params.{k}": v for k, v in self.params(x).items()}
            for base in self.bases:
                data = apply_overrides(base, ov)
                scenario_from_dict(data)  # validate early
                for s in self.cfg.train_seeds:
                    jobs.append((data, s, self.cfg.metric))
                    owners.append(_key(x))
        if jobs:
            vals = (
                list(self.pool.map(_eval_job, jobs, chunksize=8))
                if self.pool
                else [_eval_job(j) for j in jobs]
            )
            self.n_runs += len(jobs)
            acc: dict[tuple, list[float]] = {}
            for k, v in zip(owners, vals, strict=True):
                acc.setdefault(k, []).append(v)
            for k, vs in acc.items():
                self.cache[k] = float(np.mean(vs))
        return np.array([self.cache[_key(x)] for x in pop])

    def close(self):
        if self.pool:
            self.pool.shutdown()


def run_tuning(
    config_path: str | Path, out_dir: str | Path, workers: int = 1, root: str | Path = "."
) -> Path:
    from ..controllers.pso import LocalPSO

    cfg = load_ga_config(config_path, root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tuner = GeneticTuner(cfg, defaults=LocalPSO.defaults)
    ev = Evaluator(cfg, workers)
    t0 = time.perf_counter()
    history = []
    try:
        pop = tuner.initial_population()
        for gen in range(cfg.generations + 1):
            fit = ev.evaluate(pop)
            b = int(np.argmax(fit))
            history.append(
                {
                    "generation": gen,
                    "best": float(fit[b]),
                    "mean": float(fit.mean()),
                    "std": float(fit.std()),
                    "evaluated_unique": len(ev.cache),
                    "runs": ev.n_runs,
                    **{f"best_{k}": v for k, v in ev.params(pop[b]).items()},
                }
            )
            log.info("gen %d best=%.4f mean=%.4f runs=%d", gen, fit[b], fit.mean(), ev.n_runs)
            if gen < cfg.generations:
                pop = tuner.next_generation(pop, fit)
    finally:
        ev.close()
    best_key = max(ev.cache, key=ev.cache.get)
    best = ev.params(np.array(best_key))
    default_key = _key(np.array([LocalPSO.defaults[g.name] for g in cfg.genes]))
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    with (out / "all_evaluations.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([g.name for g in cfg.genes] + [f"train_{cfg.metric}"])
        for k, v in sorted(ev.cache.items(), key=lambda kv: -kv[1]):
            w.writerow([*k, v])
    result = {
        "params": best,
        "train_fitness": ev.cache[best_key],
        "default_train_fitness": ev.cache.get(default_key),
        "metric": cfg.metric,
        "train_seeds": [min(cfg.train_seeds), max(cfg.train_seeds)],
        "scenarios": [Path(s).name for s in cfg.scenarios],
        "base_method": cfg.base_method,
        "ga": {
            k: getattr(cfg, k)
            for k in (
                "pop_size",
                "generations",
                "tourney_k",
                "crossover_rate",
                "mutation_rate",
                "mutation_sigma_frac",
                "elite_frac",
                "ga_seed",
            )
        },
        "genes": [g.__dict__ for g in cfg.genes],
        "simulation_runs": ev.n_runs,
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "git": git_state(root),
        "environment": environment(),
    }
    (out / "best_params.json").write_text(json.dumps(result, indent=2))
    return out / "best_params.json"


def assert_disjoint(train: tuple[int, int], eval_seeds: tuple[int, ...]) -> None:
    lo, hi = train
    clash = [s for s in eval_seeds if lo <= s <= hi]
    if clash:
        raise ConfigError(f"evaluation seeds overlap tuning seeds {lo}-{hi}: {clash[:5]}...")
