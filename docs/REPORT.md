# swarmscout: technical report

## 1. Problem
N = 22 simulated drones search a 1000 × 650 arena for a target, which they must keep under observation. The target moves at constant velocity, bounces off walls, and **relocates to a random free point every 120 steps**.
- **Sensing:** drones detect the target only within radius R_s, with probability 0.9 per step and Gaussian position noise (σ = 8).
- **Communication:** drones talk only within radius R_c.
- **Obstacles:** five rectangular no-fly zones block movement, sensing line of sight and radio links.

The question: **when does sharing target estimates over the radio graph help, and when does it hurt?**

## 2. Starting point and diagnosis
The project began as a course notebook in which a PSO swarm chased a target whose exact position every agent knew.
- **Exact reproduction:** the code was ported verbatim and reproduces the notebook's metric hash `e2124e949736`.
- **Defects measured, matching documented dynamic-PSO failure modes** (Blackwell & Branke 2006):
  - personal-best memory went stale while the target moved;
  - nothing kept agents apart, so the swarm collapsed. Over 100 seeds the median final spread was 2.6 px, with ~62/231 agent pairs within 2 px.
- **Unsupported conclusion:** the original notebook's headline claim (GA-initialized PSO beats PSO) held in only 10/20 seeds.

## 3. Method
- **Information layer:**
  - each step, an agent that detects the target stores a timestamped estimate;
  - neighbours in radio range (with line of sight) exchange their freshest estimate, synchronously and one hop per step.
- **Controller (`local_pso`):** the PSO velocity update applied to robots.
  - The cognitive term pulls toward the agent's own last sighting.
  - The social term pulls toward the freshest received estimate.
  - A **pursuit gate** lets an agent pursue only if a fresh estimate (age ≤ 40) lies within `pursuit_radius`; otherwise it explores free-space waypoints.
  - Separation is added after the task velocity is clipped.
  - All local methods (no-comm, share-all, gated, tuned) are this one class with different parameters.
- **Baselines** run on identical dynamics and target paths: the original rules (`legacy_v3_pso`), the repaired oracle PSO, and oracle greedy pursuit.
- **Tuning:** the original GA operators (tournament k = 4, uniform crossover, Gaussian mutation, 20% elitism) tune 6 controller parameters on seeds 0–29. The tuned policy is evaluated on held-out seeds 10000–10099.
- **Statistics:** 100 seeds per cell with common random numbers; bootstrap CIs; paired Wilcoxon tests with Holm correction. Falsification rules were written before any results.

## 4. Results (details: `results/summary/`, figures in `docs/figures/`)
| Hypothesis | Outcome |
|---|---|
| H1: local swarm beats the oracle PSO | **Supported.** O1 0.886 vs 0.690 (open), 0.891 vs 0.708 (obstacles); vs the original v3 PSO, 0.350 / 0.361 |
| H2: share-all communication hurts | **Supported.** −0.24 to −0.32 O1 at R_c ≥ 200 against no communication, in every cell; agents herd onto stale estimates, and re-acquisition takes ≈40 vs ≈5 steps |
| H3: gated communication helps some tasks | **Conditionally supported.** For 3-observer tracking with short sensing (R_s = 60): +0.16 to +0.18; with R_s = 120: +0.03 to +0.045 (significant with obstacles only). Single-observer tracking does not benefit (−0.02 to −0.075) |
| H4: GA tuning generalizes | **Partially supported.** Held-out gain +0.026 (open, p = 0.045), +0.002 (obstacles, n.s.); the training gain of +0.038 shrank |
| H5: graceful degradation | **Supported.** With 50% of agents failed, O1 is 0.81–0.82, above the oracle PSO with no failures (0.69–0.71) |

**Interpretation.** Communication is not free: it converts searchers into pursuers. For keeping *one* drone near a target that keeps disappearing, a spread-out swarm of independent local searchers is already near the best of these methods, and sharing mostly costs coverage. Sharing pays off when the task needs *several* drones at the target and individual sensing is short-range. Gating who responds to shared information is what makes that trade favourable; without gating, more radio range is strictly harmful in every tested cell. This parallels the "less is more" result of Talamali et al. (2021) for collective decision-making. It is reproduced here in a different task, with no claim of novelty.

## 5. Limitations
- 2D kinematic point agents.
- One non-adversarial target.
- An idealized disk radio with binary occlusion.
- One obstacle layout.
- Soft collision avoidance, which leaves rare overlaps (zero in 80–93% of local-method runs).
- Partial overfitting of the tuned policy.
- Not run: the target-speed and relocation-interval sweep, scaling, and ablations.
- Simulation only; nothing is validated on hardware.
