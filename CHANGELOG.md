# Changelog

All notable changes. The project started as a single-seed Jupyter notebook course project
(PSO / GA / hybrid drone pursuit, May 2026); `0.1.0` is the rebuilt, tested package.

## [0.1.0] - 2026-10-21

### Added
- `swarmscout` package (`src/` layout) with the CLI commands `run`, `sweep`, `report`, `tune` and `replay`.
- Arena with static rectangular obstacles that block movement (axis-slide resolution), sensing line of sight, and communication links.
- Target model with the original motion rules (constant velocity, wall bounce, relocation every 120 steps) plus obstacle reflection. The trajectory is precomputed from its own random stream, so every method sees the same target path for a given seed.
- Information layer:
  - local sensing (radius, detection probability, Gaussian noise, occlusion);
  - a communication disk graph (with occlusion and message loss);
  - synchronous one-hop gossip of timestamped estimates, with message counting.
- Controllers:
  - `local_pso`: decentralized PSO with search/pursue roles, pursuit gating, belief expiry, waypoint or Lévy exploration, and separation;
  - `oracle_pso_fixed`;
  - `oracle_greedy`;
  - `legacy_v3_pso` (the original rules inside the shared simulator).
- `legacy/v3_reference.py`: a faithful port of the original notebook PSO, pinned by a parity test (metric hash `e2124e949736`, seed 42).
- Metrics computed from simulation events:
  - observation rates (k = 1, 3), re-acquisition time with censoring, first detection and first capture;
  - tracking error, collisions, obstacle violations;
  - messages per agent per step, communication-graph components, pursuer counts.
- Experiment sweeps:
  - scenarios × methods × grid × seeds;
  - serial and parallel runs give byte-identical `results.csv`;
  - failed runs are recorded, not dropped;
  - a manifest records configs, git state and versions.
- Statistics: bootstrap CIs, paired Wilcoxon, Holm correction, probability of improvement.
- GA tuner reusing the original GA operators (tournament k=4, uniform crossover, Gaussian mutation, 20% elitism) to tune the gated policy on training seeds only. The experiment loader refuses evaluation seeds that overlap the tuning seeds.
- Experiments E1 (main comparison), E2 (communication-radius × sensing-radius sweep), E4 (GA tuning + held-out evaluation) and E5 (agent failures).
- CSV-driven figures and side-by-side trajectory replays (pygame, headless) rendered to GIF.
- A slim results notebook (reads summaries only).
- Test suite: unit, property-based (hypothesis), integration, determinism, regression, statistics, visualization smoke, and notebook execution.

### Changed (relative to the original notebook)
- Each run has independent named RNG streams instead of the global `random`/`np.random` state.
- Rendering is separated from simulation: experiments run headless; pygame is an optional extra.
- The original GA→PSO "hybrid", which teleported agents to the target using perfect information, is retired. The GA now tunes controller parameters offline.

### Fixed (defects found in the original, reproduced before fixing)
- **Swarm collapse:** the original PSO had no separation, and its personal-best memory went stale under target motion. Over 100 seeds, the median final spread was 2.6 px. Fixed in `oracle_pso_fixed` (memory re-evaluation + separation) and in the local controllers.
- **Broken install:** `requirements.txt` was a single line of literal `\n`. It is replaced by pinned requirements.
- **Undeclared dependency:** `imageio` was used but not declared.
