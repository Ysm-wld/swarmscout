<div align="center">

# swarmscout

**A reproducible simulation study of drone swarms that must find and follow a target using only what they can see and what their neighbours tell them.**

[![CI](https://github.com/Ysm-wld/swarmscout/actions/workflows/ci.yml/badge.svg)](https://github.com/Ysm-wld/swarmscout/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![share-all vs gated sharing, same seed](docs/figures/replay_open_shareall_vs_gated.gif)

*The same swarm, seed and target path under two information policies. **Left (share-all):** every drone that hears about the target chases it, so the whole swarm piles onto an old sighting and nobody finds the target after it jumps. **Right (gated):** only drones already close to a sighting chase it; the rest keep searching. Blue = searching, orange = pursuing, × = shared sighting, lines = radio links, red = target.*

</div>

## Overview

### The scenario

A team of 22 drones is searching an area for a moving target. The target travels steadily across the arena, and every so often it disappears and reappears somewhere else, the way a real search loses track of what it is following. No drone has a map of where the target is. Each one can only see what is close to it, and can only talk to the drones within its radio range. In the harder version of the arena, obstacles block the drones' movement, their line of sight and their radio links.

### The question

When one drone spots the target, should it tell the others?

At first glance the answer seems obviously yes: more drones heading toward the target should mean better tracking. But every drone that turns to chase a sighting is a drone that stops searching. If the target then moves on, the whole swarm can end up gathered around a place where the target *used to be*. swarmscout sets out to measure that trade-off carefully, rather than assume it away.

### The approach

Each drone is steered by **Particle Swarm Optimisation (PSO)**, a classic algorithm inspired by flocking, adapted here for robots that only know what they have seen or been told. The project compares different *information policies*, that is, different rules for who should act on a shared sighting. A **Genetic Algorithm (GA)** is then used to tune the controller's settings. Every policy is tested on the same 100 randomly generated worlds, and the differences are checked with confidence intervals and significance tests, so the conclusions rest on evidence rather than on a few lucky runs.

### What it found

Sharing every sighting with everyone turns out to *hurt*: the swarm crowds onto old information and loses the target when it moves. Sharing *selectively*, where only drones already close to a sighting respond while the rest keep searching, works well, and it helps most when the task needs several drones watching the target at once. With this gated sharing, a swarm that never knows the target's true position has at least one drone close to it **88.6 %** of the time in the open arena. A PSO swarm that is *told* the exact position manages **69.0 %**.

The sections below explain the ideas behind these results, how the algorithms are used, and the evidence for each finding.

> **Simulation only.** This is an abstract 2D kinematic simulation. It has not been tested on real drones, and its numbers are not performance claims for hardware.

## Highlights

| | |
|---|---|
| **Decentralised beats omniscient** | Gated local swarm: 88.6 % of time with ≥1 drone on the target, vs 69.0 % for a repaired PSO and 35.0 % for the original course PSO, both of which know where the target is (Holm-corrected p < 1e-4) |
| **Sharing everything backfires** | Broadcasting every sighting cuts single-drone tracking by 0.24–0.32 and makes the swarm ~8× slower to re-find a relocated target |
| **Selective sharing pays off** | For tasks needing 3 drones on the target, gated sharing adds +0.16 to +0.18 over no radio (p < 1e-4) |
| **Robust to failures** | With half the drones failing mid-run, the gated swarm still tracks the target 81–82 % of the time |
| **Rigorous statistics** | 100 seeds per condition, identical target paths across methods, 95 % bootstrap CIs, paired Wilcoxon tests with Holm correction, GA tuned on training seeds and judged on unseen seeds, >20,000 simulated runs |
| **Exactly reproducible** | Serial and parallel runs produce byte-identical results; every sweep records configs, seeds, git state and versions; the original course code is reproduced to a pinned hash |
| **Tested like production code** | 104 tests: unit, property-based, integration, determinism, regression and smoke tests, with CI on every push |

**Stack:** Python · NumPy · SciPy · pandas · Matplotlib · PyYAML · pygame (headless replays) · pytest · Hypothesis · ruff · GitHub Actions

---

## Key concepts

A short glossary, so the rest of this page reads easily.

| Term | Meaning here |
|---|---|
| **Swarm, agent** | The 22 simulated drones. Each is a point whose speed is capped at 5.5 units per step along each axis. |
| **Local sensing** | A drone detects the target only within its sensing radius **R_s** (120, or 60 in some experiments), with 90 % probability per step and noisy position (σ = 8). Obstacles block line of sight. |
| **Radio and gossip** | Drones within radio range **R_c** (default 200, swept from 0 to unlimited) exchange their freshest timestamped sighting, one hop per step. Obstacles block links. |
| **Oracle** | A baseline that is simply *given* the true target position. It exists to show what perfect information buys. |
| **Information policy** | Who acts on a shared sighting. **No-comm:** radio off. **Share-all:** every drone that hears a fresh sighting chases it. **Gated:** only drones already within 150 units of the sighting chase it; the rest keep searching. |
| **Observation rate (k = 1, k = 3)** | The fraction of time steps with at least *k* live drones within 50 units of the target. k = 1 is "someone is watching it"; k = 3 is "a team is on it". |
| **Re-acquisition time** | How many steps the swarm needs to find the target again after it jumps. |
| **Seed** | One random world: start positions and target path. Every method is run on the same 100 seeds, so comparisons are paired. |
| **Bootstrap CI, Wilcoxon, Holm** | 95 % confidence intervals by resampling seeds; a paired test of whether two methods differ on the same seeds; and a correction that keeps the error rate honest when many comparisons are made at once. |

## The algorithms and how they are used

### Particle Swarm Optimisation (PSO): the drone controller

**What PSO is.** PSO is an optimisation method inspired by flocking. Each "particle" moves through a space, and its velocity blends three pulls: keep going (inertia), return to the best point *it* has found (cognitive term), and move toward the best point *anyone* has found (social term).

**How it is used here.** Each drone is a particle, and the "best point" becomes the latest sighting of the target. Every step, a drone that is pursuing updates its velocity as

```
v ← w·v  +  c1·r1·(own last sighting − x)  +  c2·r2·(freshest shared sighting − x)
```

with `w = 0.70`, `c1 = 1.4`, `c2 = 1.7` (the original project's values) and random factors `r1`, `r2` in [0, 1].

Unlike textbook PSO, the drones do **not** know the target's position. They know only their own sightings and what neighbours have relayed. Three additions make that work:

1. **Two roles.** A drone *pursues* only if it holds a fresh sighting (at most 40 steps old). Otherwise it *searches*, flying to random free-space waypoints (or Lévy flights, as an option).
2. **The gate.** A drone with a fresh sighting pursues only if the sighting is within `pursuit_radius` of it. Set to 150 this is the **gated** policy; set to infinity it is **share-all**. This one parameter is the experiment's main variable.
3. **Separation.** A short-range repulsion keeps drones apart, which the original PSO lacked (its swarm collapsed into one point).

All local policies (no-comm, share-all, gated, tuned) are this **same class with different parameters**, so any difference in results comes from the information policy, not from different code.

### Genetic Algorithm (GA): tuning the controller

**What a GA is.** A GA searches for good parameter settings by evolution: it keeps a population of candidates, scores each one, and breeds the best through selection, crossover (mixing two parents) and mutation (small random changes).

**How it is used here.** The GA tunes six controller parameters of the gated policy: `w`, `c1`, `c2`, `pursuit_radius`, the sighting age limit, and the search speed. Its fitness is the 3-drone observation rate on **training seeds 0–29**. It reuses the original project's operators: tournament selection (k = 4), uniform crossover, Gaussian mutation and 20 % elitism, with a population of 20 over 15 generations. Separation is deliberately *not* tuned, because trading collision safety for tracking would be a bad deal.

The tuned policy is then judged on **unseen seeds 10000–10099**, and the experiment loader refuses to evaluate on any seed used in training. That separation is what makes the tuning result trustworthy.

> In the original course project, the "GA→PSO hybrid" used the GA to teleport drones next to the target using perfect information. That shortcut is retired; the GA now tunes behaviour offline.

## The simulated world

| Parameter | Value |
|---|---|
| Arena | 1000 × 650; the *obstacle* arena adds five rectangular no-fly zones that block movement, sight and radio |
| Swarm | 22 drones, speed capped at 5.5 per step on each axis, collision radius 5 |
| Target | Moves at constant speed and bounces off walls; relocates to a random free point every 120 steps. Its path is precomputed per seed, so every method faces the identical target. |
| Sensing | Radius 120 (or 60), detection probability 0.9, position noise σ = 8, blocked by obstacles |
| Radio | Radius 200 by default (swept 0, 50, 100, 200, 400, unlimited), one-hop gossip, blocked by obstacles |
| Run | 600 steps; "on target" means within 50 units |

Each step runs in a fixed order: apply any drone failures → every drone senses → drones in range exchange sightings → the controller sets velocities → speed limits and obstacle sliding are applied → metrics are recorded from what actually happened.

```mermaid
flowchart LR
  CFG[YAML scenario + experiment] --> SIM[Simulator]
  SIM --> TGT[Target path<br/>precomputed per seed]
  SIM --> INFO[Information layer<br/>sensing · occlusion<br/>radio graph · gossip]
  INFO --> CTRL[Controller<br/>sees only its observation]
  CTRL --> DYN[Dynamics<br/>speed limit · walls · obstacles]
  DYN --> MET[Metrics from events]
  MET --> SWEEP[Sweeps → CSV + manifest] --> REP[Statistics, tables, figures]
  GA[GA tuner<br/>training seeds only] --> SWEEP
```

## What is compared

| Method | Knows the target? | Description |
|---|---|---|
| `legacy_v3_pso` | yes (oracle) | The original course PSO rules, run in the new simulator |
| `oracle_pso_fixed` | yes (oracle) | The same PSO with its two defects fixed (stale memory, no separation) |
| `oracle_greedy` | yes (oracle) | Every drone flies straight at the target (a reference point) |
| `local_nocomm` | no | Local PSO with the radio off |
| `local_share_all` | no | Every drone with a fresh sighting chases it |
| `local_gated` | no | Only drones within 150 of a sighting chase it |
| `local_gated_tuned` | no | Gated policy with GA-tuned parameters |

| Experiment | Question | What varies | Runs |
|---|---|---|---|
| **E1** main comparison | Can local swarms compete with oracle PSO? | Six methods (all but the tuned one), both arenas | 1,200 |
| **E2** communication sweep | When does radio help or hurt? | Radio range × sensing radius × policy | 4,800 |
| **E4** GA tuning | Does tuning help, and does it generalise? | Train on seeds 0–29, test on 10000–10099 | 10,860 + 400 |
| **E5** failures | How gracefully does performance degrade? | 0 %, 25 % or 50 % of drones fail permanently at step 200 | 3,000 |

## Results

All results use evaluation seeds 1000–1099 (100 per condition) and are reported as mean with 95 % bootstrap CI; comparisons use paired Wilcoxon tests with Holm correction. Full tables: [`results/summary/`](results/summary); the hypotheses and method: [`docs/REPORT.md`](docs/REPORT.md).

**1. Can a swarm with only local information beat one that knows where the target is? Yes.**
The gated local swarm keeps at least one drone on the target **88.6 %** of the time in the open arena. The repaired oracle PSO manages **69.0 %**, and the original course PSO **35.0 %**, despite both being told the target's exact position (Holm p < 1e-4; [figure](docs/figures/f1_main_comparison.png)). Finding 4 shows what went wrong with the original.

**2. Does sharing every sighting help? No, it hurts.**
With share-all pursuit, any radio range of 200 or more *lowers* single-drone tracking by **0.24–0.32** compared with no radio at all, in both arenas and at both sensing radii. The swarm herds onto a stale sighting and is left behind when the target jumps: at radio range 200 and sensing radius 120, re-finding it takes ≈40 steps instead of ≈5 ([figure](docs/figures/f2_comm_sweep_obs_rate_k1.png), [timeline](docs/figures/f3_timeline_open.png)).

**3. Can sharing be made useful? Yes, if it is gated, and for the right task.**
When the task needs **three** drones on the target and sensing is short (R_s = 60), gated sharing with radio range ≥ 200 adds **+0.16 to +0.18** over no radio (Holm p < 1e-4). With longer sensing (R_s = 120) the gain shrinks to +0.03–0.045 and is significant only with obstacles. For single-drone tracking, no radio is as good or better (−0.02 to −0.075) ([figure](docs/figures/f2_comm_sweep_obs_rate_k3.png)).

**4. Why did the original PSO do so badly? Its swarm collapses.**
Over 100 seeds, the original code ends with a median swarm spread of just 2.6 units and ~98,000 overlapping drone-pair steps per run. Every method with separation averages fewer than 3 overlapping pair-steps per run, the gated swarm has none at all in 87 % (open) and 80 % (obstacles) of runs, and no drone ever entered an obstacle.

**5. Does GA tuning help? Modestly, and only part of it transfers.**
On the training seeds, tuning raised the 3-drone rate from 0.725 to 0.763. On unseen seeds the gain is **+0.026** in the open arena (95 % CI +0.004 to +0.048, Holm p = 0.045) and +0.002 (not significant) with obstacles: an honest example of a training gain that partly fails to generalise ([figure](docs/figures/f4_tuning.png)).

**6. What happens when drones fail? The swarm degrades gracefully.**
With **half** the drones failing permanently at step 200 of 600, the gated swarm still keeps a drone on the target 81–82 % of the time, more than the repaired oracle PSO achieves with *no* failures (69–71 %). Losses are largest for 3-drone tracking (−0.14 to −0.19).

<table>
<tr>
<td><img src="docs/figures/f5_failures.png" alt="Tracking under drone failures"></td>
<td><img src="docs/figures/f2_comm_sweep_obs_rate_k3.png" alt="Communication sweep for 3-drone tracking"></td>
</tr>
</table>

The same contrast in the obstacle arena, where walls block movement, sight and radio:

![share-all vs gated, obstacle arena](docs/figures/replay_obstacles_shareall_vs_gated.gif)

## Engineering and reproducibility

- **Paired, fair comparisons.** Every method faces the same target path for a given seed, and each run uses independent named random streams, so differences come from the method, not from luck.
- **Byte-identical results.** The same configuration and seeds give byte-identical `results.csv` whether run serially or in parallel; a test checks this.
- **Self-describing experiments.** Each sweep writes one row per run (failed runs kept and marked), a `manifest.json` with resolved configs, seeds, git state and package versions, and timings.
- **Faithful to the original.** The course notebook is ported verbatim and pinned by a regression test (metric hash `e2124e949736`), so "the original PSO" in the results really is the original.
- **104 tests:** unit tests for every component; property-based tests (Hypothesis) proving drones never enter obstacles, never leave the arena and never exceed the speed limit; integration tests confirming local controllers never receive the true target; determinism, regression, visualisation and notebook smoke tests. CI runs lint, formatting and the fast suite on every push.

## Reproduce

Requires Python 3.11+ (developed on 3.12.9, Windows 11).

```bash
git clone https://github.com/Ysm-wld/swarmscout && cd swarmscout
python -m venv .venv
source .venv/Scripts/activate          # Windows Git Bash; use .venv/bin/activate on Linux/macOS
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

One run, printing its metrics as JSON:

```bash
swarmscout run configs/scenarios/obstacles.yaml --method local_gated --seed 1000
```

Every experiment, then the tables and figures (timings on a 12-core laptop):

```bash
swarmscout sweep configs/experiments/e1_main.yaml     --workers 10   # 1,200 runs, ~2 min
swarmscout sweep configs/experiments/e2_comm.yaml     --workers 10   # 4,800 runs, ~12 min
swarmscout tune  configs/experiments/e4_tune.yaml     --workers 11   # 10,860 runs on training seeds, ~27 min
swarmscout sweep configs/experiments/e4_heldout.yaml  --workers 11   # 400 runs, ~1 min
swarmscout sweep configs/experiments/e5_failures.yaml --workers 11   # 3,000 runs, ~9 min
swarmscout report results/e1_main results/e2_comm results/e4_heldout results/e5_failures \
    --summary-dir results/summary --figures docs/figures
python scripts/make_replays.py        # the GIFs above (seed 1000, fixed in advance)
```

Tests and checks:

```bash
python -m pytest -q                   # full suite, including slow statistical tests
python -m pytest -q -m "not slow"     # what CI runs
python -m ruff check . && python -m ruff format --check .
```

`requirements-lock.txt` pins the full verified environment.

## Repository layout

```
src/swarmscout/   world/ (arena, target) · information (sensing, radio, gossip) · controllers/
                  (local PSO, oracle, legacy) · sim · metrics · experiments/ (sweeps, manifest)
                  · tuning/ga · stats · report · viz/ (figures, replays) · legacy/ · cli
configs/          scenarios (open, obstacles) and experiments (E1, E2, E4, E5)
tests/            pytest suite
scripts/          replays, legacy collapse measurement, notebook builder, clean-install check
results/summary/  summary and comparison tables (raw runs are regenerable)
docs/             technical report, figures and GIFs
notebooks/        results.ipynb: a read-only view of the summaries
```

## Limitations

- Drones are 2D points with a per-axis speed limit: no acceleration, energy, heading or field of view.
- One non-adversarial target; its jump every 120 steps is a stylised "loss of track".
- Idealised radio: a disk with line-of-sight blocking, no latency, one sighting per drone and no uncertainty estimate.
- Collisions are discouraged and *counted*, not physically resolved.
- One obstacle layout and one arena size; results hold for the ranges swept.
- Byte-identical reproduction is verified on Windows with the pinned environment; other platforms may differ in the last floating-point bits.

## Origins and credits

The project began as a university Swarm Intelligence course project (May 2026): a single notebook in which PSO, GA and a GA→PSO hybrid chased a target whose exact position every drone knew. The rebuild reproduced that code exactly, measured its failure modes (swarm collapse, stale memory, and a headline conclusion that held in only 10 of 20 seeds), and turned it into a tested package around a sharper question.

- **Original course notebook** (ported verbatim in `src/swarmscout/legacy/`): Yasmin Walid and Jasser Medhat.
- **swarmscout** (research question, simulator, information layer, controllers, experiments, statistics, GA tuner, tests, figures, report): Yasmin Walid.

## References

- M. S. Talamali, A. Saha, J. A. R. Marshall, A. Reina. When less is more: robot swarms adapt better to changes with constrained communication. *Science Robotics* 6(56), 2021.
- T. Blackwell, J. Branke. Multiswarms, exclusion, and anti-convergence in dynamic environments. *IEEE Trans. Evolutionary Computation* 10(4), 2006.
- J. Pugh, A. Martinoli. Distributed scalable multi-robot learning using particle swarm optimization. *Swarm Intelligence*, 2009.
- T. H. Chung, G. A. Hollinger, V. Isler. Search and pursuit-evasion in mobile robotics: a survey. *Autonomous Robots* 31(4), 2011.
- C. W. Reynolds. Flocks, herds, and schools: a distributed behavioral model. *SIGGRAPH* 1987.
- R. Agarwal et al. Deep reinforcement learning at the edge of the statistical precipice. *NeurIPS* 2021 (reporting practice).

## License

[MIT](LICENSE).
