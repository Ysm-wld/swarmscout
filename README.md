# swarmscout

**When should a search swarm share information?**
A reproducible simulation study of decentralized, PSO-based drone swarms that search for and track a relocating target using **only local sensing and range-limited communication**, with obstacles that block both movement, sensing, and radio.

![share-all vs gated sharing, same seed](docs/figures/replay_open_shareall_vs_gated.gif)

*Same seed, same target path. **Left (share-all):** every agent holding a fresh estimate pursues it, so the swarm herds onto a stale estimate and nobody is left to find the relocated target. **Right (gated):** only agents near an estimate pursue, and the rest keep searching. Blue = searching, orange = pursuing, × = shared estimate, lines = live radio links, red = target with capture radius.*

> **Simulation only.** swarmscout is an abstract 2D kinematic simulation. It has not been validated on hardware or in the field, and its results should not be read as performance claims for real drones.

---

## The question and the answer so far

Sharing a sighting pulls helpers toward the target, but it also pulls them away from the search. Constrained communication has been shown to *improve* collective adaptation in robot swarms ([Talamali et al., *Science Robotics* 2021](https://eprints.whiterose.ac.uk/179392)). swarmscout tests the same trade-off in a different task: **search and track of a target that periodically disappears and reappears elsewhere**.

All results below come from 100 evaluation seeds per condition (seeds 1000–1099). Every method sees the identical target path for a given seed, and results are reported as mean with 95% bootstrap CI. Comparisons use paired Wilcoxon tests with Holm correction. The full tables are in [`results/summary/`](results/summary).

| Finding | Evidence |
|---|---|
| **Decentralized swarms with local sensing beat the original oracle PSO by a wide margin.** The gated local swarm keeps ≥1 agent on the target **88.6%** of the time (open arena) against **35.0%** for the original v3 PSO and **69.0%** for a repaired oracle PSO, even though both oracle methods know the target's exact position. | E1, [F1](docs/figures/f1_main_comparison.png); Holm p < 1e-4 |
| **Sharing everything hurts.** With share-all pursuit, any radio range ≥ 200 cuts single-observer tracking by **0.24–0.32** (absolute) against no communication, in both arenas and at both sensing radii. The swarm herds onto stale estimates and re-acquires a relocated target far later (per-run median re-acquisition time, averaged over seeds: ≈40 steps for share-all vs ≈5 with no communication, at R_c = 200 and R_s = 120). | E2, [F2](docs/figures/f2_comm_sweep_obs_rate_k1.png), [F3](docs/figures/f3_timeline_open.png) |
| **Gated sharing turns communication from a liability into a tool, but only for some tasks.** When the task needs **≥3 observers** and sensing is short-range (R_s = 60), gated communication with radio range ≥ 200 raises the 3-observer rate by **+0.16 to +0.18** over no communication (Holm p < 1e-4). With longer sensing (R_s = 120) the gain is small (+0.03 to +0.045) and significant only in the obstacle arena. For **single-observer** tracking, no communication is as good or better (communication costs −0.02 to −0.075). | E2, [F2 (k=3)](docs/figures/f2_comm_sweep_obs_rate_k3.png) |
| **The original PSO's swarm collapses.** Over 100 seeds, the v3 code ends with a median swarm spread of 2.6 px and ~98,000 overlapping agent-pair steps per run. Every separating method averages below 3, and the gated swarm has no overlap at all in 87% (open) / 80% (obstacles) of runs. No agent ever entered an obstacle in any run. | M1 parity study, E1 |
| **GA tuning helps modestly, and part of the training gain does not transfer.** Tuned on seeds 0–29, the 3-observer rate rose from 0.725 to 0.763 on the training seeds. On held-out seeds 10000–10099 the gain is **+0.026** in the open arena (95% CI +0.004 to +0.048, Holm p = 0.045) and **+0.002** (not significant) in the obstacle arena. Single-observer tracking is unchanged. | E4, [F4](docs/figures/f4_tuning.png) |
| **Graceful degradation under failures.** With **50% of agents** failing permanently mid-run, the gated swarm still keeps ≥1 agent on the target 81–82% of the time. That is above the repaired oracle PSO with *no* failures (69–71%). Losses grow with the failure fraction for every local method, and are largest for 3-observer tracking (−0.14 to −0.19). | E5, [F5](docs/figures/f5_failures.png) |

![Failures](docs/figures/f5_failures.png)

![Communication sweep, k = 3](docs/figures/f2_comm_sweep_obs_rate_k3.png)

The same contrast with obstacles, which block movement, sensing and radio links:

![share-all vs gated, obstacle arena](docs/figures/replay_obstacles_shareall_vs_gated.gif)

---

## How it works

```mermaid
flowchart LR
  CFG[YAML scenario / experiment] --> SIM[Simulation]
  SIM --> TGT[Target trajectory<br/>precomputed per seed]
  SIM --> INFO[Information layer<br/>local sensing + occlusion<br/>radio graph + one-hop gossip]
  INFO --> CTRL[Controller<br/>sees an Observation;<br/>no true target unless oracle]
  CTRL --> DYN[Dynamics<br/>speed limit, bounds,<br/>obstacle sliding]
  DYN --> MET[Metrics from events]
  MET --> SWEEP[Sweeps: CSV + manifest] --> REP[Stats, tables, figures]
  SIM -. optional .-> LOG[(trajectory .npz)] --> GIF[pygame replay to GIF]
  GA[GA tuner<br/>training seeds only] --> SWEEP
```

Each step proceeds in this order:
1. failures are applied;
2. every agent senses the target (radius, detection probability, Gaussian noise; obstacles block line of sight);
3. agents in radio range (also blocked by obstacles) exchange their freshest timestamped estimate, one hop per step;
4. the controller produces velocities;
5. the dynamics apply the speed limit and slide agents along obstacle walls;
6. metrics are recorded.

**The local controller** (`local_pso`) is the original PSO update applied to robots:
- the **cognitive term** pulls toward the agent's own last sighting;
- the **social term** pulls toward the freshest estimate received from neighbours;
- a **gate** decides who pursues: only agents within `pursuit_radius` of a fresh estimate. Everyone else explores (random free-space waypoints, or Lévy flights as an option);
- a **separation** term keeps agents apart.

All local methods are the *same class* with different parameters, so differences come from the information policy, not from code differences.

| Method | Target information | What it is |
|---|---|---|
| `legacy_v3_pso` | oracle | The original project's PSO rules (stale memory, no separation), run in the shared simulator |
| `oracle_pso_fixed` | oracle | The same PSO with memory re-evaluation + separation (the Phase 1 fixes) |
| `oracle_greedy` | oracle | Every agent flies straight at the true target (reference) |
| `local_nocomm` | local sensing | Local PSO, radio off |
| `local_share_all` | local + radio | Every agent with a fresh estimate pursues it |
| `local_gated` | local + radio | Only agents within 150 of the estimate pursue |
| `local_gated_tuned` | local + radio | Gated policy with GA-tuned parameters |

**The GA** reuses the original project's operators (tournament k=4, uniform crossover, Gaussian mutation, 20% elitism). It now tunes controller parameters **offline** on training seeds 0–29, instead of teleporting drones to the target as the original "hybrid" did. The experiment loader refuses to evaluate a tuned policy on seeds that overlap its training seeds.

---

## Reproduce

Requires Python 3.11+ (developed on 3.12.9, Windows 11).

```bash
python -m venv .venv
source .venv/Scripts/activate          # Windows Git Bash; use .venv/bin/activate on Linux/macOS
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

One run, printing its metrics as JSON:
```bash
swarmscout run configs/scenarios/obstacles.yaml --method local_gated --seed 1000
```

Every experiment, then the tables and figures. Timings were measured on a 12-core laptop.
```bash
swarmscout sweep configs/experiments/e1_main.yaml   --workers 10   # 1,200 runs, ~2 min
swarmscout sweep configs/experiments/e2_comm.yaml   --workers 10   # 4,800 runs, ~12 min
swarmscout tune  configs/experiments/e4_tune.yaml   --workers 11   # 10,860 runs on training seeds, ~27 min
swarmscout sweep configs/experiments/e4_heldout.yaml --workers 11  # 400 runs, ~1 min
swarmscout sweep configs/experiments/e5_failures.yaml --workers 11 # 3,000 runs, ~9 min
swarmscout report results/e1_main results/e2_comm results/e4_heldout results/e5_failures \
    --summary-dir results/summary --figures docs/figures
python scripts/make_replays.py      # README GIFs (seed 1000, fixed in advance)
```

Every sweep writes `results.csv` (one row per run, failed runs included and marked), `manifest.json` (resolved configs, seeds, git state, package versions) and `timing.csv`. With the same configuration and seeds, serial and parallel runs produce **byte-identical** `results.csv` files. The test suite checks this.

---

## Tests

```bash
python -m pytest -q              # full suite (includes slow statistical tests)
python -m pytest -q -m "not slow"
python -m ruff check . && python -m ruff format --check .
```

The suite covers:
- **unit tests** for config, RNG, geometry, target, dynamics, sensing, gossip, controllers, metrics, statistics and the GA;
- **property-based tests**: agents never enter obstacles, stay in bounds and respect the speed limit;
- **integration tests**: every method runs in both arenas, and local controllers never receive the true target;
- **determinism tests**;
- **regression tests**: the port reproduces the original notebook's metric hash `e2124e949736`, and the framework legacy controller matches it in distribution;
- **visualization and notebook smoke tests**.

---

## Repository layout

```
src/swarmscout/   config, rng, world/ (arena, target), swarm, information, controllers/,
                  metrics, sim, experiments/ (methods, sweep, manifest), tuning/ga, stats,
                  report, viz/ (figures, replay), legacy/v3_reference, cli
configs/          scenarios/ (open, obstacles) and experiments/ (e1, e2, e4, e5)
tests/            pytest suite
scripts/          legacy collapse measurement, replays, notebook builder, dev smoke run
results/summary/  committed summary + comparison tables (raw runs are regenerable)
docs/figures/     figures and GIFs used here
notebooks/        results.ipynb: read-only view of the summaries
```

## Limitations

- 2D point agents with a per-axis speed limit (as in the original). No acceleration, energy, heading or field of view.
- A single non-adversarial target. Relocation every 120 steps stylizes loss of track.
- Idealized radio: a disk graph with binary line-of-sight blocking and no latency. One estimate per agent, with no uncertainty.
- Collisions are discouraged by a steering rule and *counted*, not physically resolved.
- One obstacle layout and one arena size. Results hold for the swept ranges only.
- Byte-identical reproduction is verified on the pinned environment on Windows; other platforms may differ in the last floating-point bits.

## Origins

The project began as a university Swarm Intelligence course project (May 2026): a single Jupyter notebook in which PSO, GA and a GA→PSO hybrid chased a moving target with perfect knowledge of its position. The upgrade:
1. reproduced that code exactly (parity hash);
2. measured its failure modes (swarm collapse, stale memory, single-seed conclusions that did not survive 20 seeds);
3. rebuilt it as a tested package around a sharper question.

The original rules survive as `legacy_v3_pso`.

## References

- M. S. Talamali, A. Saha, J. A. R. Marshall, A. Reina. When less is more: robot swarms adapt better to changes with constrained communication. *Science Robotics* 6(56), 2021.
- T. Blackwell, J. Branke. Multiswarms, exclusion, and anti-convergence in dynamic environments. *IEEE Trans. Evolutionary Computation* 10(4), 2006.
- J. Pugh, A. Martinoli. Distributed scalable multi-robot learning using particle swarm optimization. *Swarm Intelligence*, 2009.
- T. H. Chung, G. A. Hollinger, V. Isler. Search and pursuit-evasion in mobile robotics: a survey. *Autonomous Robots* 31(4), 2011.
- C. W. Reynolds. Flocks, herds, and schools: a distributed behavioral model. *SIGGRAPH* 1987.
- R. Agarwal et al. Deep reinforcement learning at the edge of the statistical precipice. *NeurIPS* 2021 (reporting practice).

## License

Not yet chosen.
