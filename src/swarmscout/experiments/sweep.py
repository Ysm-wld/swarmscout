"""Experiment sweeps: scenarios x methods x grid x seeds -> results.csv + manifest.json.

Determinism: rows are written in a fixed order with full-precision floats, and wall-clock timing
goes to a separate file, so serial and parallel executions produce byte-identical results.csv.
Failed runs are recorded with status="failed" and NaN metrics; they are never silently dropped
and never counted as successes.
"""

from __future__ import annotations

import csv
import itertools
import json
import logging
import math
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import (
    ConfigError,
    apply_overrides,
    config_hash,
    load_yaml,
    scenario_from_dict,
    scenario_to_dict,
)
from ..sim import run_scenario
from .manifest import environment, git_state
from .methods import method_overrides

log = logging.getLogger(__name__)

ID_COLUMNS = ["experiment", "scenario", "method", "cell", "seed", "config_hash", "status"]


@dataclass(frozen=True)
class Job:
    index: int
    experiment: str
    scenario: str
    method: str
    cell: str
    grid: tuple[tuple[str, Any], ...]
    seed: int
    scenario_data: Mapping[str, Any]  # fully resolved scenario dict (picklable)


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    scenarios: tuple[str, ...]
    methods: tuple[str, ...]
    grid: Mapping[str, list]
    seeds: tuple[int, ...]
    overrides: Mapping[str, Any]
    method_params: Mapping[str, Mapping[str, Any]]
    keep_timeseries: bool = True
    analysis: Mapping[str, Any] | None = None
    description: str = ""


def _seeds(spec: Any) -> tuple[int, ...]:
    if isinstance(spec, Mapping):
        return tuple(range(int(spec["start"]), int(spec["start"]) + int(spec["count"])))
    if isinstance(spec, list | tuple):
        return tuple(int(s) for s in spec)
    raise ConfigError("seeds must be {start, count} or a list")


def load_experiment(path: str | Path, root: str | Path | None = None) -> ExperimentSpec:
    data = load_yaml(path)
    allowed = {
        "name",
        "scenarios",
        "methods",
        "grid",
        "seeds",
        "overrides",
        "method_params",
        "keep_timeseries",
        "description",
        "analysis",
    }
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"{path}: unknown experiment key(s) {sorted(unknown)}")
    root = Path(root) if root else Path(path).resolve().parents[2]
    seeds = _seeds(data["seeds"])
    method_params: dict[str, dict[str, Any]] = {}
    for m, val in (data.get("method_params") or {}).items():
        if isinstance(val, str):  # path to a JSON file of controller params (e.g. GA output)
            p = root / val
            if not p.exists():
                raise ConfigError(f"method_params.{m}: file {p} not found (run the tuning first)")
            tuned = json.loads(p.read_text())
            if "train_seeds" in tuned:  # never evaluate a tuned policy on its training seeds
                from ..tuning.ga import assert_disjoint

                assert_disjoint(tuple(tuned["train_seeds"]), seeds)
            val = tuned["params"]
        method_params[m] = {f"controller.params.{k}": v for k, v in dict(val).items()}
    return ExperimentSpec(
        name=str(data.get("name", Path(path).stem)),
        scenarios=tuple(str(root / s) for s in data["scenarios"]),
        methods=tuple(data["methods"]),
        grid=dict(data.get("grid") or {}),
        seeds=seeds,
        overrides=dict(data.get("overrides") or {}),
        method_params=method_params,
        keep_timeseries=bool(data.get("keep_timeseries", True)),
        analysis=data.get("analysis"),
        description=str(data.get("description", "")),
    )


def _fmt(v: Any) -> str:
    if isinstance(v, float) and math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return str(v)


def expand_jobs(spec: ExperimentSpec) -> list[Job]:
    keys = list(spec.grid)
    combos = list(itertools.product(*[spec.grid[k] for k in keys])) or [()]
    jobs: list[Job] = []
    for scen_path in spec.scenarios:
        base = load_yaml(scen_path)
        base.setdefault("name", Path(scen_path).stem)
        for method in spec.methods:
            for combo in combos:
                grid = tuple(zip(keys, combo, strict=True))
                ov = {
                    **spec.overrides,
                    **method_overrides(method),
                    **spec.method_params.get(method, {}),
                    **dict(grid),
                }
                data = apply_overrides(base, ov)
                cfg = scenario_from_dict(data)  # validate once, up front
                cell = ";".join(f"{k}={_fmt(v)}" for k, v in grid) or "default"
                for seed in spec.seeds:
                    jobs.append(
                        Job(
                            len(jobs),
                            spec.name,
                            cfg.name,
                            method,
                            cell,
                            grid,
                            seed,
                            scenario_to_dict(cfg),
                        )
                    )
    return jobs


def _run_job(job: Job) -> tuple[dict[str, Any], dict[str, np.ndarray] | None, float]:
    t0 = time.perf_counter()
    cfg = scenario_from_dict(job.scenario_data)
    row: dict[str, Any] = {
        "experiment": job.experiment,
        "scenario": job.scenario,
        "method": job.method,
        "cell": job.cell,
        "seed": job.seed,
        "config_hash": config_hash(cfg),
    }
    for k, v in job.grid:
        row[k] = v
    try:
        res = run_scenario(cfg, job.seed)
        row["status"] = "ok" if res.metrics["steps_completed"] == cfg.run.steps else "incomplete"
        row.update(res.metrics)
        ts = {k: res.timeseries[k] for k in ("n_within", "n_pursuers", "components", "messages")}
    except Exception as exc:  # recorded, never hidden
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        ts = None
    return row, ts, time.perf_counter() - t0


def run_sweep(
    spec: ExperimentSpec, out_dir: str | Path, workers: int = 1, repo_root: str | Path = "."
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = expand_jobs(spec)
    log.info("%s: %d runs (%d workers)", spec.name, len(jobs), workers)
    t0 = time.perf_counter()
    results: list[tuple[dict[str, Any], dict | None, float]] = [None] * len(jobs)  # type: ignore
    done = 0
    if workers <= 1:
        it: Iterable = map(_run_job, jobs)
        for i, r in enumerate(it):
            results[i] = r
            done += 1
            _progress(done, len(jobs), t0)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(
                ex.map(_run_job, jobs, chunksize=max(1, len(jobs) // (workers * 8)))
            ):
                results[i] = r
                done += 1
                _progress(done, len(jobs), t0)
    rows = [r[0] for r in results]
    _write_rows(out / "results.csv", rows, spec)
    with (out / "timing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "wall_time_s"])
        w.writerows([[i, f"{r[2]:.4f}"] for i, r in enumerate(results)])
    if spec.keep_timeseries:
        _write_timeseries(out / "timeseries_mean.csv", jobs, results)
    n_failed = sum(r["status"] != "ok" for r in rows)
    configs = {}
    for job in jobs:
        h = config_hash(scenario_from_dict(job.scenario_data))
        configs.setdefault(h, job.scenario_data)
    manifest = {
        "experiment": spec.name,
        "description": spec.description,
        "n_runs": len(jobs),
        "n_not_ok": n_failed,
        "analysis": spec.analysis,
        "seeds": [min(spec.seeds), max(spec.seeds), len(spec.seeds)],
        "scenarios": [Path(s).name for s in spec.scenarios],
        "methods": list(spec.methods),
        "grid": {k: [_fmt(v) for v in vs] for k, vs in spec.grid.items()},
        "overrides": spec.overrides,
        "workers": workers,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "git": git_state(repo_root),
        "environment": environment(),
        "configs": configs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_fmt))
    if n_failed:
        log.warning("%s: %d run(s) not ok; see status/error columns", spec.name, n_failed)
    return out / "results.csv"


def _progress(done: int, total: int, t0: float) -> None:
    if done == total or done % max(1, total // 20) == 0:
        el = time.perf_counter() - t0
        log.info(
            "  %d/%d runs (%.0f%%) elapsed %.0fs eta %.0fs",
            done,
            total,
            100 * done / total,
            el,
            el / done * (total - done),
        )


def _write_rows(path: Path, rows: list[dict[str, Any]], spec: ExperimentSpec) -> None:
    metric_cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in ID_COLUMNS and k not in spec.grid and k != "error" and k not in metric_cols:
                metric_cols.append(k)
    cols = ID_COLUMNS + list(spec.grid) + sorted(metric_cols) + ["error"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c, "")) if r.get(c, "") != "" else "" for c in cols})


def _write_timeseries(path: Path, jobs: list[Job], results) -> None:
    groups: dict[tuple, list[dict[str, np.ndarray]]] = {}
    for job, (row, ts, _) in zip(jobs, results, strict=True):
        if ts is not None and row["status"] == "ok":
            groups.setdefault((job.scenario, job.method, job.cell), []).append(ts)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "scenario",
                "method",
                "cell",
                "t",
                "p_obs_k1",
                "p_obs_k3",
                "mean_pursuers",
                "mean_components",
                "mean_messages",
                "n_runs",
            ]
        )
        for (sc, m, cell), tss in groups.items():
            within = np.stack([t["n_within"] for t in tss])
            pur = np.stack([t["n_pursuers"] for t in tss]).astype(float)
            comp = np.stack([t["components"] for t in tss]).astype(float)
            msg = np.stack([t["messages"] for t in tss]).astype(float)
            p1, p3 = (within >= 1).mean(0), (within >= 3).mean(0)
            mp = np.where((pur >= 0).all(0), pur.mean(0), np.nan)
            for t in range(within.shape[1]):
                w.writerow(
                    [
                        sc,
                        m,
                        cell,
                        t,
                        f"{p1[t]:.4f}",
                        f"{p3[t]:.4f}",
                        f"{mp[t]:.3f}",
                        f"{comp[:, t].mean():.3f}",
                        f"{msg[:, t].mean():.2f}",
                        len(tss),
                    ]
                )
