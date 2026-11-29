# Neuroevolution (NEAT) vs. Deep Reinforcement Learning (DQN & PPO) on Flappy Bird

## Overview

**PPO (Proximal Policy Optimization)** achieved the highest overall reliability and peak score (**59.57 ± 38.39 pipes**, **100 pipes eval cap**, **184 pipes training record**, and **40.83 ± 27.04 pipes across seeds**). Running on-policy actor-critic updates across **8 parallel environments** reduces gradient variance and keeps value estimation stable over long trajectories.

**NEAT (Neuroevolution of Augmenting Topologies)** won on **wall-clock training speed (~20.5 seconds vs. ~4–5 minutes)** and **ablation resilience**, reaching **31.87 ± 28.93 pipes (100 max)** with a compact 5-input, 1-output network. It was also the only method to solve the **sparse-reward setting (16.80 avg, 64 max vs. 0.00 for DQN/PPO)** and retained strong performance under the **no-velocity 4D state ablation (23.93 avg, 100 max)**.

**DQN (Deep Q-Network)** placed third (**15.80 ± 13.12 pipes, 47 max**), limited by Q-value overestimation and replay buffer lag in an environment where a single mistimed flap leads to collision.

---

## 1. Experimental Setup

To compare population-based evolution fairly against gradient-based reinforcement learning, all runs were standardized around four rules:

1. **Aligned Sample Budget (Cumulative Environment Steps):** Instead of comparing generation counts directly against gradient updates, every environment step taken by every genome in the NEAT population was logged and aligned against cumulative environment steps for DQN and PPO (~1.0M–1.5M steps).
2. **Normalized 5D State Space:**
   $$\mathbf{s}_t = \left[\frac{y_{\text{bird}}}{H},\; \frac{v_{y,\text{bird}}}{v_{\max}},\; \frac{\Delta x_{\text{pipe}}}{W},\; \frac{y_{\text{gap,top}}}{H},\; \frac{y_{\text{gap,bot}}}{H}\right] \in \mathbb{R}^5$$
3. **30-Episode Deterministic Evaluation:** Because 5-episode samples have high variance from random gap heights, every model was evaluated over **30 seeded episodes** (`max_pipes=100` cap per episode) using deterministic action selection.
4. **Multi-Seed Evaluation:** Each algorithm was trained and evaluated across **3 random seeds (`42`, `123`, `456`)** to measure sensitivity to initialization and exploration noise.

---

## 2. Main Comparative Results

![Comparative Learning Curves](learning_curve_comparison.png)

| Algorithm | Paradigm | Total Env Steps | Train Peak | Eval Mean ± Std (30 Eps) | Eval Max | Wall-Clock Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PPO** (`n_envs=8`) | On-Policy Policy Gradient | 1,015,808 | **184** | **59.57 ± 38.39** | **100** | ~3.8 min (230s) |
| **NEAT** (`pop=100`) | Neuroevolution | 1,533,253 | 70 | **31.87 ± 28.93** | **100** | **~0.3 min (20.5s)** |
| **DQN** (`buf=100k`) | Off-Policy Value-Based DRL | 1,000,000 | 16 | **15.80 ± 13.12** | 47 | ~5.0 min (298s) |
| **Random Baseline** | Uniform Random (`p=0.5`) | 5,000 | 0 | **0.00 ± 0.00** | 0 | <0.1s |

---

## 3. Controlled Experiments & Ablations

![Ablation Studies & Multi-Seed Stability](ablation_studies.png)

### 3.1 Multi-Seed Stability (Seeds 42, 123, 456)

| Algorithm | Seed 42 Mean | Seed 123 Mean | Seed 456 Mean | Across-Seed Mean ± Std | Peak Max Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PPO** | 59.57 ± 38.39 | **60.33 ± 39.21** | 2.60 ± 2.11 | **40.83 ± 27.04** | **100** |
| **NEAT** | 31.87 ± 28.93 | 1.13 ± 1.02 | 14.07 ± 11.45 | **15.69 ± 12.60** | **100** |
| **DQN** | 15.80 ± 13.12 | 1.17 ± 1.04 | 0.07 ± 0.25 | **5.68 ± 7.17** | **47** |

- **Observation:** PPO converged to a 60+ pipe policy on both Seed 42 and Seed 123 when vectorized across 8 parallel environments. NEAT runs much faster in wall-clock time because forward passes on a 5-node network require no backpropagation, though its evolutionary search depends on early generations finding a pipe-clearing genome before species stagnation.

### 3.2 Reward-Shaping Ablation: Dense vs. Sparse Reward

We compared **Dense Reward** ($+0.1$ survival per frame, $+0.05(1 - d_{\text{center}})$ gap-centering guidance, $+5.0$ per pipe, $-5.0$ on collision) against **Sparse Reward** ($+1.0$ per pipe passed, $0.0$ otherwise):

| Algorithm | Dense Reward (Mean ± Std) | Sparse Reward Only (Mean ± Std) | Relative Change |
| :--- | :---: | :---: | :---: |
| **PPO** | **59.57 ± 38.39** (max 100) | **0.00 ± 0.00** (max 0) | **-100.0%** |
| **DQN** | **15.80 ± 13.12** (max 47) | **0.00 ± 0.00** (max 0) | **-100.0%** |
| **NEAT** | **31.87 ± 28.93** (max 100) | **16.80 ± 14.52** (max 64) | **-47.3%** |

- **Why Deep RL fails on sparse rewards:** An untrained bird survives ~38 frames and crashes well before reaching the first pipe (~95 frames away). Under sparse rewards, nearly every rollout yields a total return of $G_t = 0$, leaving TD errors in DQN and advantage estimates $\hat{A}_t$ in PPO at zero across minibatches.
- **Why NEAT survives sparse rewards:** NEAT selects directly over episodic population fitness without per-step reward gradients. Once a few mutations in the 100-genome population clear the first pipe, elitism and speciation preserve those weights and allow subsequent generations to reach **64 pipes**.

### 3.3 Observation-Space Ablation: Full 5D vs. Reduced 4D (No Vertical Velocity $v_y$)

We removed the bird's vertical velocity (`bird_vy`) from the observation vector, reducing the state space from 5D to 4D `[bird_y, dist_to_pipe, gap_top, gap_bottom]`:

| Algorithm | Full 5D State (With $v_y$) | Reduced 4D State (No $v_y$) | Relative Drop |
| :--- | :---: | :---: | :---: |
| **PPO** | **59.57 ± 38.39** (max 100) | **1.83 ± 1.44** (max 6) | **-96.9%** |
| **DQN** | **15.80 ± 13.12** (max 47) | **4.70 ± 4.18** (max 17) | **-70.3%** |
| **NEAT** | **31.87 ± 28.93** (max 100) | **23.93 ± 24.10** (max 100) | **-24.9%** |

- **Impact of omitting $v_y$:** Flappy Bird has second-order vertical dynamics ($y_{t+1} = y_t + v_{y,t}$). Without $v_y$, a bird rising at $-8\text{ px/frame}$ right after a flap and a bird falling at $+10\text{ px/frame}$ at the same altitude $y_t$ produce identical observations, introducing state aliasing into value targets $V(s_t)$.
- **Why NEAT degrades less:** A simple reactive threshold controller that flaps when $y_{\text{bird}} > y_{\text{gap\_bottom}} - \delta$ can still bound vertical oscillation well enough to pass pipes without learning a value function.

### 3.4 Zero-Shot Difficulty Generalization

We evaluated the models trained on Standard physics (`gap=140, speed=3.5`) zero-shot on **Easy (`gap=160, speed=3.0`)** and **Hard (`gap=115, speed=4.5`)** settings across 30 episodes:

| Difficulty Tier | NEAT (Mean / Max) | DQN (Mean / Max) | PPO (Mean / Max) |
| :--- | :---: | :---: | :---: |
| **Easy (`Gap=160, Speed=3.0`)** | **100.00 / 100** | **95.27 / 100** | 63.23 / 100 |
| **Standard (`Gap=140, Speed=3.5`)** | 25.00 / 100 | 13.87 / 50 | **72.90 / 100** |
| **Hard (`Gap=115, Speed=4.5`)** | **2.80 / 8** | 2.23 / 6 | 1.80 / 8 |

- **Takeaway:** On Easy mode, both NEAT (**100.0 average**) and DQN (**95.3 average**) transfer cleanly because wider gaps tolerate minor altitude overshoot. On Hard mode (`115 px` gap + `4.5 px/frame` speed), all three policies drop to ~2–3 pipes because a single flap impulse (`-8.0 px/frame`, peak arc ~68 px) leaves very little vertical margin inside a 115 px opening at higher horizontal speed.

---

## 4. Practical Takeaways

1. **Sample budget matters for Deep RL (100k vs. 1M steps):** At 60k–100k steps, both DQN and PPO score `<2` pipes while NEAT already scores `70+`. Scaling training to **1,000,000 steps** with **8 parallel environments** allows PPO to overtake NEAT in mean evaluation score (`59.6` vs. `31.9`).
2. **DQN exploration lag:** Because flapping too early hits the top pipe while waiting one frame too long hits the bottom pipe, $\epsilon$-greedy exploration with $\epsilon > 0.1$ interrupts long trajectories. DQN only begins clearing multiple pipes consistently after step ~250,000 once $\epsilon$ decays near `0.02`.
3. **NEAT fitness shaping:** Subtracting distance-to-gap-center on every frame caused early NEAT populations to prefer crashing near the centerline over surviving off-center. Using a positive per-pipe bonus (`+200` on pipe clearance) with a small survival bonus (`+0.5`/frame) eliminated that local optimum.
