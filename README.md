# flappygym

A custom Flappy Bird Gymnasium environment comparing Neuroevolution (**NEAT**) and Deep Reinforcement Learning (**DQN**, **PPO**) across sample-aligned training, multi-seed evaluation, and controlled ablations, with an interactive 24/7 browser simulation and Streamlit dashboard.

[![24/7 Live Web App](https://img.shields.io/badge/Live%20Website-flappygym%2024%2F7%20Web%20App-brightgreen)](https://ajay252005.github.io/flappygym/)
[![Streamlit Cloud](https://img.shields.io/badge/Streamlit%20Dashboard-flappygym.streamlit.app-FF4B4B)](https://flappygym.streamlit.app/)

- **24/7 Live Web App (Never Sleeps — Runs Trained PPO, NEAT & DQN in Browser at 60 FPS):** [https://ajay252005.github.io/flappygym/](https://ajay252005.github.io/flappygym/)
- **Streamlit Cloud Dashboard:** [https://flappygym.streamlit.app/](https://flappygym.streamlit.app/)

![Untrained vs Trained Agents Side-by-Side](docs/untrained_vs_trained_comparison.gif)

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive Streamlit dashboard
streamlit run app.py

# 3. Play manually in Pygame or run the test suite
python3 play.py
pytest tests/ -v
```

## Architecture

```mermaid
flowchart TD
    subgraph Engine["1. Pygame Engine (src/game/)"]
        B["Bird Physics\n(Gravity, Flap Impulse, Rotation)"]
        P["Pipe Pair Generator\n(Seeded Gap Placement & Scrolling)"]
        G["Scrolling Ground & Hitbox Collisions"]
        R["Procedural RGB Renderer\n(60 FPS Window / 52k FPS Headless)"]
    end

    subgraph Gym["2. Gymnasium Wrapper (src/env/)"]
        E["FlappyBird-v0 / -Reduced-v0 / -Sparse-v0\nAction: Discrete(2) | State: Normalized Box(5) or Box(4)"]
        RW["Reward Modes\nDense (+Survival, +Centering, +Pipe, -Death) vs. Sparse (+Pipe Only)"]
    end

    subgraph Agents["3. Agents (src/agents/)"]
        N["NEAT (Neuroevolution)\nPop=100, Speciation & Topology Evolution"]
        D["DQN (Value-Based DRL)\n1M Steps, 100k Replay Buffer, Target Net"]
        PP["PPO (Policy Gradient DRL)\n1M Steps, 8 Parallel Vectorized Envs, GAE"]
    end

    subgraph Eval["4. Evaluation & Dashboard"]
        EV["30-Episode Deterministic Evaluators\n& Multi-Seed Runner (Seeds 42, 123, 456)"]
        PL["Learning Curves, Ablation Plots & Report\n(docs/)"]
        ST["Streamlit Web App\n(app.py)"]
    end

    Engine --> Gym
    Gym --> N & D & PP
    N & D & PP --> Eval
```

## Policy Rollouts: Untrained vs. Trained

| Untrained Random Baseline | NEAT (Neuroevolution) | DQN (Value-Based DRL) | PPO (Policy Gradient DRL) |
| :---: | :---: | :---: | :---: |
| ![Random](docs/random_agent_demo.gif) | ![NEAT](docs/neat_trained_demo.gif) | ![DQN](docs/dqn_trained_demo.gif) | ![PPO](docs/ppo_trained_demo.gif) |
| **0.00 ± 0.00 pipes** (~38 frames) | **31.87 ± 28.93 pipes** (Max: **100**) | **15.80 ± 13.12 pipes** (Max: **47**) | **59.57 ± 38.39 pipes** (Max: **100**) |

## Main Benchmark Results

All agents are aligned on **cumulative environment steps** (~1.0M–1.5M steps) and evaluated over **30 deterministic episodes** (`max_pipes=100` cap per evaluation episode).

![Learning Curve Comparison](docs/learning_curve_comparison.png)

| Algorithm | Paradigm | Total Env Steps | Train Peak | Eval Mean ± Std (30 Eps) | Eval Max | Wall-Clock Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PPO** (`n_envs=8`) | On-Policy Policy Gradient | 1,015,808 | **184** | **59.57 ± 38.39** | **100** | ~3.8 min (230s) |
| **NEAT** (`pop=100`) | Neuroevolution | 1,533,253 | 70 | **31.87 ± 28.93** | **100** | **~20.5 sec** |
| **DQN** (`buf=100k`) | Off-Policy Value-Based DRL | 1,000,000 | 16 | **15.80 ± 13.12** | 47 | ~5.0 min (298s) |
| **Random Agent** | Uniform Random Baseline | 5,000 | 0 | **0.00 ± 0.00** | 0 | <0.1 sec |

## Multi-Seed Stability & Controlled Ablations

![Ablation Studies & Multi-Seed Stability](docs/ablation_studies.png)

### 1. Multi-Seed Stability (Seeds `42`, `123`, `456` — 30 Episodes per Seed)

| Algorithm | Seed 42 Avg | Seed 123 Avg | Seed 456 Avg | Across-Seed Mean ± Std | Peak Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PPO** | 59.57 | **60.33** | 2.60 | **40.83 ± 27.04** | **100** |
| **NEAT** | 31.87 | 1.13 | 14.07 | **15.69 ± 12.60** | **100** |
| **DQN** | 15.80 | 1.17 | 0.07 | **5.68 ± 7.17** | **47** |

### 2. Reward-Shaping & Observation-Space Ablations (30-Episode Deterministic Eval)

| Algorithm | Baseline (Full 5D + Dense) | Sparse Reward Only (+1/pipe) | Reduced 4D State (No Velocity $v_y$) |
| :--- | :---: | :---: | :---: |
| **PPO** | **59.57** (max 100) | **0.00** (max 0) | **1.83** (max 6) |
| **NEAT** | **31.87** (max 100) | **16.80** (max 64) | **23.93** (max 100) |
| **DQN** | **15.80** (max 47) | **0.00** (max 0) | **4.70** (max 17) |

### 3. Zero-Shot Difficulty Generalization (30-Episode Deterministic Eval)

| Difficulty Tier | NEAT (Mean / Max) | DQN (Mean / Max) | PPO (Mean / Max) |
| :--- | :---: | :---: | :---: |
| **Easy (`Gap=160, Speed=3.0`)** | **100.00 / 100** | **95.27 / 100** | 63.23 / 100 |
| **Standard (`Gap=140, Speed=3.5`)** | 25.00 / 100 | 13.87 / 50 | **72.90 / 100** |
| **Hard (`Gap=115, Speed=4.5`)** | **2.80 / 8** | 2.23 / 6 | 1.80 / 8 |

## Key Findings

Full write-up and failure-mode analysis: **[docs/findings_report.md](docs/findings_report.md)**

1. **PPO achieved the strongest policy performance (`59.57 ± 38.39` pipes, `100` eval max, `184` train peak, `40.83` multi-seed mean):** Parallelizing rollouts across **8 vectorized environments** stabilizes on-policy GAE advantage estimates when paired with dense survival + gap-centering rewards and a 5D state vector.
2. **NEAT trained 14× faster (`20.5s` vs. `4–5 min`) and held up best under ablations (`31.87 ± 28.93` pipes, `100` max):** Because NEAT selects over episodic population fitness rather than step-by-step TD bootstrapping, it was the **only method to solve sparse rewards (`16.80` avg, `64` max vs. `0.00` for PPO/DQN)** and had the smallest drop when vertical velocity $v_y$ was removed (`23.93` avg vs. `1.83` for PPO).
3. **Failure modes in Deep RL:** Under **sparse rewards**, untrained birds crash in ~38 frames before reaching the first pipe (~95 frames away), producing zero return ($G_t = 0$) and zero gradient for DQN and PPO. Under **reduced 4D state (no $v_y$)**, rising and falling states at the same altitude $y$ are aliased, breaking the Markov assumption and destabilizing value estimation.

## CLI Usage

### Play Manually
```bash
python3 play.py --gap-size 140 --speed 3.5 --debug
```
- `SPACE` / `UP` / Left-Click: Flap | `D`: Toggle debug hitboxes | `R`: Restart | `ESC`: Quit

### Validate Gymnasium Environment
```bash
python3 verify_env.py --steps 5000
```

### Watch Trained Agents in Pygame
```bash
python3 src/agents/neat/evaluate_neat.py --episodes 5 --render
python3 src/agents/dqn/evaluate_dqn.py --episodes 5 --render
python3 src/agents/ppo/evaluate_ppo.py --episodes 5 --render
```

### Train Agents from Scratch
```bash
# NEAT (~20 sec)
python3 src/agents/neat/train_neat.py --generations 60 --target 50 --seed 42

# DQN (~5 min, 1M steps)
python3 src/agents/dqn/train_dqn.py --timesteps 1000000 --seed 42

# PPO (~4 min, 1M steps, 8 parallel envs)
python3 src/agents/ppo/train_ppo.py --timesteps 1000000 --seed 42
```

### Regenerate Plots & Comparison GIFs
```bash
python3 src/experiments/compare_learning_curves.py
python3 src/experiments/plot_ablations.py
python3 src/experiments/generate_comparison_gif.py
```

## Repository Structure

```
flappygym/
├── app.py                              # Interactive Streamlit web dashboard
├── play.py                             # Human-playable Pygame launcher
├── verify_env.py                       # Gymnasium check_env + 5k-step random agent benchmark
├── pytest.ini                          # Pytest configuration
├── requirements.txt                    # Project dependencies
├── config/
│   ├── neat_config.txt                 # NEAT hyperparameters (5D state)
│   └── neat_config_4d.txt              # NEAT ablation config (4D reduced state)
├── src/
│   ├── game/                           # Core Pygame simulation engine (bird, pipes, ground, renderer)
│   ├── env/                            # Gymnasium environment wrapper (FlappyBird-v0)
│   ├── agents/                         # NEAT, DQN, PPO training/evaluation & SB3 callbacks
│   └── experiments/                    # Learning curves, multi-seed/ablation runner, GIF generator
├── models/                             # Saved model weights (.pkl, .zip) & ablation runs
├── logs/                               # Training/eval JSON logs & TensorBoard event files
├── docs/                               # Plots, demo GIFs, and findings_report.md
└── tests/                              # Unit and integration tests
```
