"""Turn raw sweep results into summary tables and paired statistical comparisons.

Analysis modes (declared in the experiment YAML under ``analysis`` and copied to the manifest):

* ``reference_method``: within each group (e.g. scenario), compare every method against one
  reference method, paired by seed.
* ``vary``: within each group (e.g. scenario x sensing radius x method), compare every level of a
  grid key against a reference level (e.g. comms.radius vs 0), paired by seed.

Holm correction is applied within each (group, metric) family. Only status == "ok" runs enter the
statistics; the number of non-ok runs per cell is reported alongside.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .stats import bootstrap_ci, holm, paired_wilcoxon, prob_improvement

DEFAULT_METRICS = [
    "obs_rate_k1",
    "obs_rate_k3",
    "reacq_median",
    "track_err_mean",
    "collisions_total",
    "msgs_per_agent_step",
]


def load_results(results_dir: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    d = Path(results_dir)
    df = pd.read_csv(d / "results.csv", keep_default_na=True)
    manifest = json.loads((d / "manifest.json").read_text())
    return df, manifest


def _grid_cols(df: pd.DataFrame, manifest: dict) -> list[str]:
    return [c for c in manifest.get("grid", {}) if c in df.columns]


def summarize(df: pd.DataFrame, manifest: dict, metrics: list[str]) -> pd.DataFrame:
    keys = ["scenario", "method", *_grid_cols(df, manifest)]
    rows = []
    for gkey, g in df.groupby(keys, sort=False, dropna=False):
        ok = g[g["status"] == "ok"]
        row = dict(zip(keys, gkey if isinstance(gkey, tuple) else (gkey,), strict=True))
        row["n_ok"] = len(ok)
        row["n_not_ok"] = len(g) - len(ok)
        for m in metrics:
            if m not in ok:
                continue
            mean, lo, hi = bootstrap_ci(ok[m].to_numpy(float))
            row[f"{m}_mean"], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def _paired(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    m = a[["seed", metric]].merge(b[["seed", metric]], on="seed", suffixes=("_a", "_b"))
    return m[f"{metric}_a"].to_numpy(float), m[f"{metric}_b"].to_numpy(float)


def compare(df: pd.DataFrame, manifest: dict, analysis: dict[str, Any]) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    metrics = analysis.get("metrics", DEFAULT_METRICS[:2])
    by = analysis.get("by", ["scenario"])
    out = []
    for gkey, g in ok.groupby(by, sort=False, dropna=False):
        gdict = dict(zip(by, gkey if isinstance(gkey, tuple) else (gkey,), strict=True))
        if "reference_method" in analysis:
            ref_name = analysis["reference_method"]
            ref = g[g["method"] == ref_name]
            others = [(m, g[g["method"] == m]) for m in g["method"].unique() if m != ref_name]
            label_a, label_key = ref_name, "method"
        else:
            key, ref_level = analysis["vary"], analysis["reference_value"]
            vals = g[key].astype(float).to_numpy()
            is_ref = np.isclose(vals, float(ref_level))  # isclose(inf, inf) is True
            ref = g[is_ref]
            levels = [v for v in pd.unique(vals[~is_ref])]
            others = [(v, g[np.isclose(vals, v)]) for v in levels]
            label_a, label_key = f"{key}={ref_level}", key
        for metric in metrics:
            fam = []
            for level, other in others:
                a, b = _paired(other, ref, metric)  # A = alternative, B = reference
                w = paired_wilcoxon(a, b)
                fam.append(
                    {
                        **gdict,
                        "metric": metric,
                        label_key: level,
                        "reference": label_a,
                        "n_pairs": w["n"],
                        "mean_alt": float(np.nanmean(a)) if a.size else np.nan,
                        "mean_ref": float(np.nanmean(b)) if b.size else np.nan,
                        "mean_diff": w["mean_diff"],
                        "median_diff": w["median_diff"],
                        "diff_lo": bootstrap_ci(a - b)[1] if a.size else np.nan,
                        "diff_hi": bootstrap_ci(a - b)[2] if a.size else np.nan,
                        "p": w["p"],
                        "p_improve": prob_improvement(a, b),
                    }
                )
            if fam:
                adj = holm([f["p"] for f in fam])
                for f, p in zip(fam, adj, strict=True):
                    f["p_holm"] = float(p)
                out.extend(fam)
    return pd.DataFrame(out)


def write_tables(results_dir: str | Path, summary_dir: str | Path) -> list[Path]:
    df, manifest = load_results(results_dir)
    name = manifest["experiment"]
    sdir = Path(summary_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    analysis = manifest.get("analysis") or {}
    metrics = analysis.get("summary_metrics", DEFAULT_METRICS)
    written = []
    summ = summarize(df, manifest, [m for m in metrics if m in df.columns])
    p = sdir / f"{name}_summary.csv"
    summ.to_csv(p, index=False, float_format="%.6g")
    written.append(p)
    for i, a in enumerate(analysis.get("comparisons", [])):
        comp = compare(df, manifest, a)
        p = sdir / f"{name}_comparisons{'' if i == 0 else f'_{i}'}.csv"
        comp.to_csv(p, index=False, float_format="%.6g")
        written.append(p)
    return written
