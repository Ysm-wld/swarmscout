"""swarmscout command-line interface.

swarmscout run       SCENARIO [--method M] [--seed S] [--set key=value ...] [--log out.npz]
swarmscout sweep     EXPERIMENT [--out DIR] [--workers N] [--seeds K]
swarmscout report    RESULTS_DIR [RESULTS_DIR ...] [--summary-dir DIR] [--figures DIR]
swarmscout tune      TUNING_CONFIG [--out DIR] [--workers N]
swarmscout replay    NPZ [NPZ ...] -o OUT.gif [--every K] [--labels A B]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from . import __version__
from .config import ConfigError

log = logging.getLogger("swarmscout")


def _parse_sets(items: list[str]) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ConfigError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def _json_default(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def cmd_run(a: argparse.Namespace) -> int:
    from .config import load_scenario
    from .experiments.methods import method_overrides
    from .sim import run_scenario

    ov = method_overrides(a.method) if a.method else {}
    ov.update(_parse_sets(a.set))
    if a.log:
        ov["run.log_trajectory"] = True
    cfg = load_scenario(a.scenario, ov)
    res = run_scenario(cfg, a.seed)
    out = {
        "scenario": res.scenario,
        "method": a.method or cfg.controller.name,
        "seed": res.seed,
        "config_hash": res.config_hash,
        "wall_time_s": round(res.wall_time_s, 3),
        **res.metrics,
    }
    print(json.dumps(out, indent=2, default=_json_default))
    if a.log:
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            a.log,
            **res.trajectory,
            label=np.array(a.method or cfg.controller.name),
            seed=np.array(res.seed),
        )
        log.info("trajectory written to %s", a.log)
    return 0


def cmd_sweep(a: argparse.Namespace) -> int:
    from .experiments.sweep import load_experiment, run_sweep

    spec = load_experiment(a.experiment, root=a.root)
    if a.seeds:
        spec = dataclasses.replace(spec, seeds=spec.seeds[: a.seeds])
    out = a.out or str(Path(a.root) / "results" / spec.name)
    path = run_sweep(spec, out, workers=a.workers, repo_root=a.root)
    print(path)
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from .report import write_tables

    for d in a.results:
        for p in write_tables(d, a.summary_dir):
            print(p)
    if a.figures:
        from .viz.figures import make_all_figures

        for p in make_all_figures(a.summary_dir, a.results, a.figures):
            print(p)
    return 0


def cmd_tune(a: argparse.Namespace) -> int:
    from .tuning.ga import run_tuning

    out = run_tuning(a.config, a.out, workers=a.workers, root=a.root)
    print(out)
    return 0


def cmd_replay(a: argparse.Namespace) -> int:
    from .viz.replay import render_replay

    render_replay(a.npz, a.output, every=a.every, labels=a.labels, fps=a.fps, max_steps=a.max_steps)
    print(a.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="swarmscout", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--version", action="version", version=f"swarmscout {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command")

    r = sub.add_parser("run", help="run one scenario/method/seed and print its metrics")
    r.add_argument("scenario")
    r.add_argument("--method", default=None, help="named method (see experiments/methods.py)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted override, e.g. --set comms.radius=0",
    )
    r.add_argument("--log", default=None, metavar="OUT.npz", help="save trajectory for replay")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("sweep", help="run an experiment (scenarios x methods x grid x seeds)")
    s.add_argument("experiment")
    s.add_argument("--out", default=None)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--seeds", type=int, default=None, help="use only the first K seeds (smoke)")
    s.add_argument("--root", default=".", help="repository root for relative paths")
    s.set_defaults(func=cmd_sweep)

    rep = sub.add_parser("report", help="summary tables (+ figures) from sweep results")
    rep.add_argument("results", nargs="+")
    rep.add_argument("--summary-dir", default="results/summary")
    rep.add_argument("--figures", default=None, metavar="DIR")
    rep.set_defaults(func=cmd_report)

    t = sub.add_parser("tune", help="GA tuning of the gated local policy (training seeds only)")
    t.add_argument("config")
    t.add_argument("--out", default="results/e4_tune")
    t.add_argument("--workers", type=int, default=1)
    t.add_argument("--root", default=".")
    t.set_defaults(func=cmd_tune)

    rp = sub.add_parser("replay", help="render saved trajectories (.npz) to a GIF")
    rp.add_argument("npz", nargs="+")
    rp.add_argument("-o", "--output", required=True)
    rp.add_argument("--every", type=int, default=3, help="render every K-th step")
    rp.add_argument("--fps", type=int, default=15)
    rp.add_argument("--max-steps", type=int, default=None)
    rp.add_argument("--labels", nargs="*", default=None)
    rp.set_defaults(func=cmd_replay)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s"
    )
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
