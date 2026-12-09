"""Result figures generated only from result/summary CSVs (no simulation code runs here).

Colour follows the method (entity), assigned in a fixed order from a palette checked for
colour-vision deficiency (adjacent CVD dE 9.1, normal-vision dE 19.6 on the light surface). Three
slots sit below 3:1 contrast, so every chart carries direct labels and the numbers are also in
the summary tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..stats import bootstrap_ci  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
METHOD_COLORS = {  # fixed entity -> colour; never re-assigned by rank or count
    "local_gated": "#2a78d6",
    "local_share_all": "#eb6834",
    "local_nocomm": "#1baf7a",
    "oracle_pso_fixed": "#eda100",
    "oracle_greedy": "#e87ba4",
    "legacy_v3_pso": "#008300",
    "local_gated_tuned": "#6250d6",
}
METHOD_LABELS = {
    "legacy_v3_pso": "legacy v3 PSO (oracle)",
    "oracle_pso_fixed": "fixed PSO (oracle)",
    "oracle_greedy": "greedy pursuit (oracle)",
    "local_nocomm": "local, no comms",
    "local_share_all": "local, share-all",
    "local_gated": "local, gated",
    "local_gated_tuned": "local, gated (GA-tuned)",
}
METHOD_ORDER = list(METHOD_LABELS)
SCENARIO_MARKERS = {"open": "o", "obstacles": "s"}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "lines.linewidth": 2.0,
            "legend.frameon": False,
        }
    )


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _end_labels(ax, x, items: list[tuple[float, str]], min_gap_frac: float = 0.045) -> None:
    """Direct labels at the line ends, nudged apart vertically so they never overlap."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items)
    ys = [items[0][0]]
    for y, _ in items[1:]:
        ys.append(max(y, ys[-1] + gap))
    for (_, text), y in zip(items, ys, strict=True):
        ax.text(x, y, text, va="center", fontsize=8, color=INK2, clip_on=False)


def _ci(series: pd.Series) -> tuple[float, float, float]:
    return bootstrap_ci(series.to_numpy(float), n_resamples=4000)


def _ok(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "ok"]


# ------------------------------------------------------------------------------------- F1
def fig_main_comparison(e1: pd.DataFrame, out: Path) -> Path:
    df = _ok(e1)
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(methods) + 1.6), sharey=True)
    for ax, (metric, title) in zip(
        axes,
        [
            ("obs_rate_k1", "Target observed by >= 1 agent"),
            ("obs_rate_k3", "Target observed by >= 3 agents"),
        ],
        strict=True,
    ):
        for i, m in enumerate(methods):
            for j, (sc, mk) in enumerate(SCENARIO_MARKERS.items()):
                s = df[(df["method"] == m) & (df["scenario"] == sc)][metric]
                if s.empty:
                    continue
                mean, lo, hi = _ci(s)
                y = i + (j - 0.5) * 0.28
                ax.errorbar(
                    mean,
                    y,
                    xerr=[[mean - lo], [hi - mean]],
                    fmt=mk,
                    ms=7,
                    color=METHOD_COLORS[m],
                    mfc=METHOD_COLORS[m] if sc == "open" else SURFACE,
                    mew=1.8,
                    elinewidth=1.6,
                    capsize=0,
                )
                ax.annotate(
                    f"{mean:.2f}",
                    (hi, y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=INK2,
                )
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("fraction of time steps (mean, 95% bootstrap CI, 100 seeds)")
    axes[0].set_yticks(range(len(methods)), [METHOD_LABELS[m] for m in methods])
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=INK2, ms=7, label="open arena"),
        plt.Line2D(
            [],
            [],
            marker="s",
            ls="",
            color=INK2,
            mfc=SURFACE,
            mew=1.8,
            ms=7,
            label="obstacle arena",
        ),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
    fig.suptitle(
        "E1: tracking a relocating target (same target path for every method per seed)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    return _save(fig, out)


# ------------------------------------------------------------------------------------- F2
def fig_comm_sweep(e2: pd.DataFrame, out: Path, metric: str) -> Path:
    df = _ok(e2).copy()
    df["rc"] = df["comms.radius"].astype(float)
    radii = sorted(df["rc"].unique(), key=lambda v: (np.isinf(v), v))
    xs = np.arange(len(radii))
    xlab = ["inf" if np.isinf(r) else f"{r:g}" for r in radii]
    scen = [s for s in SCENARIO_MARKERS if s in set(df["scenario"])]
    sens = sorted(df["sensing.radius"].unique())
    fig, axes = plt.subplots(
        len(scen),
        len(sens),
        figsize=(5.2 * len(sens), 3.4 * len(scen)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for r, sc in enumerate(scen):
        for c, rs in enumerate(sens):
            ax = axes[r, c]
            for m in ("local_gated", "local_share_all"):
                sub = df[
                    (df["scenario"] == sc) & (df["sensing.radius"] == rs) & (df["method"] == m)
                ]
                if sub.empty:
                    continue
                stats = [_ci(sub[np.isclose(sub["rc"], rc)][metric]) for rc in radii]
                mean = np.array([s[0] for s in stats])
                lo, hi = np.array([s[1] for s in stats]), np.array([s[2] for s in stats])
                col = METHOD_COLORS[m]
                ax.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0)
                ax.plot(xs, mean, color=col, marker="o", ms=5)
                ax.annotate(
                    METHOD_LABELS[m].replace("local, ", ""),
                    (xs[-1], mean[-1]),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8.5,
                    color=INK2,
                )
            ax.set_title(f"{sc} arena, sensing radius {rs:g}", loc="left")
            ax.set_xticks(xs, xlab)
            if r == len(scen) - 1:
                ax.set_xlabel("communication radius (0 = no communication)")
            if c == 0:
                ax.set_ylabel(
                    {
                        "obs_rate_k1": "P(observed by >= 1)",
                        "obs_rate_k3": "P(observed by >= 3)",
                    }.get(metric, metric)
                )
            ax.set_xlim(-0.3, len(xs) - 0.4)
    handles = [
        plt.Line2D([], [], color=METHOD_COLORS[m], marker="o", label=METHOD_LABELS[m])
        for m in ("local_gated", "local_share_all")
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.03))
    k = metric[-1]
    fig.suptitle(
        f"E2: does sharing information help? (k = {k}; mean, 95% CI band, 100 seeds)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, out)


# ------------------------------------------------------------------------------------- F3
def fig_timeline(
    ts: pd.DataFrame,
    out: Path,
    scenario: str = "open",
    methods=("local_gated", "local_share_all", "local_nocomm"),
    relocation_interval: int = 120,
) -> Path:
    fig, ax = plt.subplots(figsize=(11, 3.6))
    T = 0
    for m in methods:
        sub = ts[(ts["scenario"] == scenario) & (ts["method"] == m)]
        if sub.empty:
            continue
        ax.plot(sub["t"], sub["p_obs_k1"], color=METHOD_COLORS[m], lw=1.6)
        T = max(T, int(sub["t"].max()) + 1)
    for t in range(relocation_interval - 1, T, relocation_interval):
        ax.axvline(t, color=INK2, lw=0.8, ls=":")
    ax.text(
        relocation_interval + 2,
        0.03,
        "dotted: target relocates",
        fontsize=8,
        color=INK2,
        transform=ax.get_xaxis_transform(),
    )
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, T)
    ax.set_xlabel("time step")
    ax.set_ylabel("P(target observed)")
    ax.set_title(
        f"How often the target is observed over time ({scenario} arena, 100 seeds)", loc="left"
    )
    handles = [plt.Line2D([], [], color=METHOD_COLORS[m], label=METHOD_LABELS[m]) for m in methods]
    ax.legend(handles=handles, loc="lower right", ncol=3, fontsize=8.5)
    return _save(fig, out)


# ------------------------------------------------------------------------------------- F4
def fig_tuning(history: pd.DataFrame, heldout: pd.DataFrame, out: Path) -> Path:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    a.plot(
        history["generation"],
        history["best"],
        color=METHOD_COLORS["local_gated_tuned"],
        marker="o",
        ms=4,
        label="best (training seeds)",
    )
    a.plot(
        history["generation"], history["mean"], color=INK2, lw=1.4, ls="--", label="population mean"
    )
    a.set_xlabel("GA generation")
    a.set_ylabel("mean P(observed by >= 3)\non training seeds 0-29")
    a.set_title("GA tuning (v3 operators)", loc="left")
    a.legend(loc="lower right")
    df = _ok(heldout)
    scen = [s for s in SCENARIO_MARKERS if s in set(df["scenario"])]
    for i, sc in enumerate(scen):
        for j, m in enumerate(("local_gated", "local_gated_tuned")):
            s = df[(df["scenario"] == sc) & (df["method"] == m)]["obs_rate_k3"]
            if s.empty:
                continue
            mean, lo, hi = _ci(s)
            x = i + (j - 0.5) * 0.3
            b.errorbar(
                x,
                mean,
                yerr=[[mean - lo], [hi - mean]],
                fmt="o",
                ms=7,
                color=METHOD_COLORS[m],
                elinewidth=1.6,
            )
            b.annotate(
                f"{mean:.3f}",
                (x, hi),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK2,
            )
    b.set_xticks(range(len(scen)), [f"{s} arena" for s in scen])
    b.set_ylabel("P(observed by >= 3)")
    b.set_title("Held-out seeds 10000-10099", loc="left")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=METHOD_COLORS[m], label=METHOD_LABELS[m])
        for m in ("local_gated", "local_gated_tuned")
    ]
    b.legend(handles=handles, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out)


# ------------------------------------------------------------------------------------- F5
def fig_failures(e5: pd.DataFrame, out: Path, metric: str = "obs_rate_k1") -> Path:
    df = _ok(e5)
    scen = [s for s in SCENARIO_MARKERS if s in set(df["scenario"])]
    fr = sorted(df["swarm.failure.fraction"].unique())
    fig, axes = plt.subplots(
        1, len(scen), figsize=(5.6 * len(scen), 3.8), sharey=True, squeeze=False
    )
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    for ax, sc in zip(axes[0], scen, strict=True):
        ends = []
        for m in methods:
            sub = df[(df["scenario"] == sc) & (df["method"] == m)]
            stats = [_ci(sub[np.isclose(sub["swarm.failure.fraction"], f)][metric]) for f in fr]
            mean = np.array([s[0] for s in stats])
            ax.fill_between(
                fr,
                [s[1] for s in stats],
                [s[2] for s in stats],
                color=METHOD_COLORS[m],
                alpha=0.15,
                lw=0,
            )
            ax.plot(fr, mean, color=METHOD_COLORS[m], marker="o", ms=5)
            ends.append((float(mean[-1]), METHOD_LABELS[m]))
        ax.set_title(f"{sc} arena", loc="left")
        _end_labels(ax, fr[-1] + 0.02, ends)
        ax.set_xticks(fr, [f"{f:.0%}" for f in fr])
        ax.set_xlim(fr[0] - 0.03, fr[-1] + 0.22)
        ax.set_xlabel("agents failed at step 200")
    axes[0, 0].set_ylabel("P(observed by >= 1)")
    fig.suptitle(
        "E5: graceful degradation under agent failures (mean, 95% CI, 100 seeds)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, out)


# ------------------------------------------------------------------------------------- driver
def make_all_figures(
    summary_dir: str | Path, results_dirs: list[str | Path], out_dir: str | Path
) -> list[Path]:
    _style()
    out = Path(out_dir)
    found: dict[str, Path] = {}
    for d in results_dirs:
        d = Path(d)
        man = json.loads((d / "manifest.json").read_text())
        found[man["experiment"]] = d
    written = []
    if "e1_main" in found:
        e1 = pd.read_csv(found["e1_main"] / "results.csv")
        written.append(fig_main_comparison(e1, out / "f1_main_comparison.png"))
        ts = found["e1_main"] / "timeseries_mean.csv"
        if ts.exists():
            tdf = pd.read_csv(ts)
            for sc in ("open", "obstacles"):
                written.append(fig_timeline(tdf, out / f"f3_timeline_{sc}.png", scenario=sc))
    if "e2_comm" in found:
        e2 = pd.read_csv(found["e2_comm"] / "results.csv")
        for metric in ("obs_rate_k1", "obs_rate_k3"):
            written.append(fig_comm_sweep(e2, out / f"f2_comm_sweep_{metric}.png", metric))
    if "e4_heldout" in found:
        hist = Path(found["e4_heldout"]).parent / "e4_tune" / "history.csv"
        if hist.exists():
            written.append(
                fig_tuning(
                    pd.read_csv(hist),
                    pd.read_csv(found["e4_heldout"] / "results.csv"),
                    out / "f4_tuning.png",
                )
            )
    if "e5_failures" in found:
        e5 = pd.read_csv(found["e5_failures"] / "results.csv")
        written.append(fig_failures(e5, out / "f5_failures.png"))
    return written
