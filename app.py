"""Interactive Streamlit Web Demo for the Flappy Bird Neuroevolution & Deep RL Benchmark.

Launch with:
    streamlit run app.py
"""

import os
import json
import time
import pickle

# Ensure SDL runs headlessly when invoked inside Streamlit's worker thread on macOS
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import neat
import numpy as np
import pandas as pd
import streamlit as st
from stable_baselines3 import DQN, PPO

import src.env
from src.env.flappy_env import FlappyBirdEnv


# =============================================================================
# PAGE CONFIGURATION & CACHED RESOURCES
# =============================================================================
st.set_page_config(
    page_title="flappygym — Neuroevolution & Deep RL Benchmark",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(html_str: str) -> None:
    """Render HTML via st.markdown without CommonMark 4-space code-block artifacts."""
    cleaned = "\n".join(line.lstrip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


@st.cache_resource
def load_cached_agent(agent_name: str):
    """Cache loaded models in memory for instant Streamlit re-runs."""
    if "NEAT" in agent_name:
        cfg = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            "config/neat_config.txt",
        )
        with open("models/neat_best.pkl", "rb") as f:
            winner = pickle.load(f)
        return ("neat", neat.nn.FeedForwardNetwork.create(winner, cfg))
    elif "PPO" in agent_name:
        return ("sb3", PPO.load("models/ppo_best.zip"))
    elif "DQN" in agent_name:
        return ("sb3", DQN.load("models/dqn_best.zip"))
    return ("random", None)


@st.cache_data
def load_experiment_logs():
    """Load Checkpoint 6 multi-seed and ablation experiment logs if available."""
    if os.path.exists("logs/checkpoint6_experiments.json"):
        with open("logs/checkpoint6_experiments.json", "r") as f:
            return json.load(f)
    return None


POLICY_PROFILES = {
    "PPO (Trained - Best Overall)": {
        "short": "PPO (Actor-Critic)",
        "badge": "🏆 Overall Winner",
        "accent": "#38bdf8",
        "paradigm": "On-Policy Clipped Policy Gradient (8 Vectorized Envs)",
        "eval_score": "59.57 ± 38.39",
        "max_score": "100 (Eval Cap) · 184 (Train)",
        "train_time": "~3.8 min (1.02M steps)",
        "gif": "docs/ppo_trained_demo.gif",
        "desc": "Highest asymptotic reliability and multi-seed stability (40.83 avg across seeds).",
    },
    "NEAT (Trained - Neuroevolution)": {
        "short": "NEAT (Neuroevolution)",
        "badge": "⚡ Speed & Ablation Winner",
        "accent": "#34d399",
        "paradigm": "Population Topology Evolution (Pop=100, 60 Gens)",
        "eval_score": "31.87 ± 28.93",
        "max_score": "100 (Eval Cap) · 70 (Train)",
        "train_time": "~20.5 sec (1.53M steps)",
        "gif": "docs/neat_trained_demo.gif",
        "desc": "14.5× faster training than DRL and the only method to survive sparse rewards (16.80 avg / 64 max).",
    },
    "DQN (Trained - Value Based)": {
        "short": "DQN (Value DRL)",
        "badge": "🎯 Off-Policy Value Baseline",
        "accent": "#fb923c",
        "paradigm": "Deep Q-Network (100k Replay Buffer + Target Net)",
        "eval_score": "15.80 ± 13.12",
        "max_score": "47 (Eval Max) · 16 (Train)",
        "train_time": "~5.0 min (1.00M steps)",
        "gif": "docs/dqn_trained_demo.gif",
        "desc": "Strong transfer to Easy mode (95.27 avg), but Q-value overestimation limits tight-gap precision.",
    },
    "Random Agent (Untrained Baseline)": {
        "short": "Random Baseline",
        "badge": "🎲 Untrained Control",
        "accent": "#94a3b8",
        "paradigm": "Uniform Random Actions p(flap) = 0.5",
        "eval_score": "0.00 ± 0.00",
        "max_score": "0 pipes (~38 frames)",
        "train_time": "0 sec (Untrained)",
        "gif": "docs/random_agent_demo.gif",
        "desc": "Collides in ~38 frames before reaching the first pipe (~95 frames away).",
    },
}


# =============================================================================
# COHESIVE DESIGN SYSTEM CSS
# =============================================================================
render_html(
    """
    <style>
    /* Page layout & typography */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1360px !important;
    }

    /* Hide default Streamlit footer clutter while keeping Deploy toolbar visible */
    footer {visibility: hidden;}

    /* Unified styling for all st.container(border=True) cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(180deg, rgba(17, 24, 39, 0.85) 0%, rgba(11, 15, 25, 0.95) 100%) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 16px !important;
        padding: 1.15rem 1.25rem !important;
        box-shadow: 0 8px 26px -8px rgba(0, 0, 0, 0.5) !important;
    }

    /* Clean Hero Header */
    .app-header {
        background: radial-gradient(circle at 10% 10%, rgba(56, 189, 248, 0.14), transparent 40%),
                    radial-gradient(circle at 90% 90%, rgba(52, 211, 153, 0.10), transparent 40%),
                    linear-gradient(180deg, rgba(17, 24, 39, 0.95) 0%, rgba(11, 15, 25, 0.98) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 18px;
        padding: 1.5rem 1.85rem;
        margin-bottom: 1rem;
    }
    .header-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 0.55rem;
    }
    .badge-group {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .pill-tag {
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.12);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.28);
    }
    .pill-tag.green {
        background: rgba(52, 211, 153, 0.12);
        color: #6ee7b7;
        border-color: rgba(52, 211, 153, 0.28);
    }
    .pill-tag.amber {
        background: rgba(251, 146, 60, 0.12);
        color: #fdba74;
        border-color: rgba(251, 146, 60, 0.28);
    }
    .app-title {
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #f8fafc;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .app-subtitle {
        font-size: 0.95rem;
        color: #94a3b8;
        margin: 0;
        line-height: 1.5;
    }

    /* Native st.metric refinement */
    [data-testid="stMetric"] {
        padding: 0.1rem 0 !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.76rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
        color: #94a3b8 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
        font-weight: 800 !important;
        color: #f8fafc !important;
        letter-spacing: -0.02em !important;
    }

    /* Modern Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: rgba(15, 23, 42, 0.85);
        padding: 0.4rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        margin-top: 0.35rem;
        margin-bottom: 1.1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.45rem;
        border-radius: 8px;
        padding: 0 1.1rem;
        font-weight: 600;
        font-size: 0.88rem;
        color: #94a3b8;
        border: none !important;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #f8fafc;
        background: rgba(255, 255, 255, 0.04);
    }
    .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.16) !important;
        color: #38bdf8 !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Card Headers */
    .card-title-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.85rem;
        padding-bottom: 0.65rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    }
    .card-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .card-badge {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.12);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.28);
    }

    /* Compact Policy Summary Banner */
    .policy-banner {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin: 0.35rem 0 0.85rem 0;
    }
    .policy-specs-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.5rem;
        margin-top: 0.55rem;
        padding-top: 0.55rem;
        border-top: 1px solid rgba(148, 163, 184, 0.1);
    }
    .spec-lbl {
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        font-weight: 700;
    }
    .spec-val {
        font-size: 0.82rem;
        font-weight: 700;
        color: #f1f5f9;
    }

    /* Telemetry Stack */
    .telem-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.55rem;
        margin-bottom: 0.75rem;
    }
    .telem-box {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 0.6rem 0.75rem;
    }
    .telem-lbl {
        font-size: 0.67rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.15rem;
    }
    .telem-val {
        font-size: 1.2rem;
        font-weight: 800;
        color: #f8fafc;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .act-flap {
        color: #34d399;
        background: rgba(52, 211, 153, 0.14);
        border: 1px solid rgba(52, 211, 153, 0.35);
        padding: 0.12rem 0.5rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 800;
    }
    .act-glide {
        color: #38bdf8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 0.12rem 0.5rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 800;
    }
    .state-list {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
    }
    .state-row {
        margin-bottom: 0.48rem;
    }
    .state-row:last-child {
        margin-bottom: 0;
    }
    .state-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.72rem;
        color: #cbd5e1;
        font-weight: 600;
        margin-bottom: 0.18rem;
    }
    .state-bar-bg {
        width: 100%;
        height: 6px;
        background: rgba(148, 163, 184, 0.16);
        border-radius: 999px;
        overflow: hidden;
    }
    .state-bar-fg {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #38bdf8, #34d399);
    }

    /* Round images inside containers */
    [data-testid="stImage"] img {
        border-radius: 10px !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
    }
    </style>
    """
)


def build_telemetry_panel_html(
    score: int,
    max_pipes: int,
    frames: int,
    cum_reward: float,
    action: int,
    obs: np.ndarray,
    status_text: str,
) -> str:
    """Return clean, indentation-safe HTML for the live telemetry panel."""
    act_badge = (
        '<span class="act-flap">FLAP ⬆️</span>'
        if action == 1
        else '<span class="act-glide">GLIDE ⬇️</span>'
    )
    pct = min(100, int((score / max(1, max_pipes)) * 100))

    features = [
        ("Bird Height (y / H)", float(obs[0]), float(np.clip(obs[0] * 100, 0, 100))),
        ("Vertical Velocity (Vy)", float(obs[1]), float(np.clip((obs[1] + 1.0) * 50, 0, 100))),
        ("Pipe Distance (Δx / W)", float(obs[2]), float(np.clip(obs[2] * 100, 0, 100))),
        ("Upper Gap Lip (y_top)", float(obs[3]), float(np.clip(obs[3] * 100, 0, 100))),
        ("Lower Gap Lip (y_bot)", float(obs[4]), float(np.clip(obs[4] * 100, 0, 100))),
    ]

    rows_html = "".join(
        f'<div class="state-row">'
        f'<div class="state-meta"><span>{label}</span><span style="font-family:monospace;">{val:+.2f}</span></div>'
        f'<div class="state-bar-bg"><div class="state-bar-fg" style="width:{w:.0f}%;"></div></div>'
        f"</div>"
        for label, val, w in features
    )

    html = f"""
    <div>
        <div class="telem-grid">
            <div class="telem-box">
                <div class="telem-lbl">Pipes Cleared</div>
                <div class="telem-val" style="color:#38bdf8;">{score} <span style="font-size:0.75rem; color:#64748b;">/ {max_pipes}</span></div>
            </div>
            <div class="telem-box">
                <div class="telem-lbl">Episode Return</div>
                <div class="telem-val" style="color:#34d399;">{cum_reward:+.1f}</div>
            </div>
            <div class="telem-box">
                <div class="telem-lbl">Frames / Time</div>
                <div class="telem-val">{frames} <span style="font-size:0.75rem; color:#64748b;">({frames / 60.0:.1f}s)</span></div>
            </div>
            <div class="telem-box">
                <div class="telem-lbl">Policy Action</div>
                <div style="margin-top:0.2rem;">{act_badge}</div>
            </div>
        </div>
        <div class="state-list">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
                <span style="font-size:0.68rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#38bdf8;">
                    5D Normalized State Vector
                </span>
                <span style="font-size:0.68rem; color:#94a3b8; font-weight:600;">{status_text} · {pct}%</span>
            </div>
            {rows_html}
        </div>
    </div>
    """
    return "\n".join(line.lstrip() for line in html.splitlines() if line.strip())


# =============================================================================
# HERO HEADER & 4 EQUAL-HEIGHT KPI CARDS
# =============================================================================
render_html(
    """
    <div class="app-header">
        <div class="header-top">
            <div class="badge-group">
                <span class="pill-tag">Gymnasium v1.0</span>
                <span class="pill-tag green">NEAT Neuroevolution</span>
                <span class="pill-tag amber">Deep Q-Network (DQN)</span>
                <span class="pill-tag">Proximal Policy Optimization (PPO)</span>
            </div>
            <span style="font-size:0.76rem; color:#64748b; font-weight:600;">
                3.5M+ Env Steps · 3 Seeds × 30 Eval Episodes
            </span>
        </div>
        <h1 class="app-title">🐦 flappygym — Neuroevolution &amp; Deep RL Benchmark</h1>
        <p class="app-subtitle">
            Empirical comparison of population-based topology evolution (<strong>NEAT</strong>), off-policy value learning (<strong>DQN</strong>),
            and vectorized on-policy policy gradients (<strong>PPO</strong>) across sample-aligned training, multi-seed evaluation, and controlled ablations.
        </p>
    </div>
    """
)

k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    with st.container(border=True):
        st.metric(
            label="🏆 Best Policy (PPO n_envs=8)",
            value="59.57 ± 38.39",
            delta="100 Eval Cap · 184 Train Peak",
        )
with k2:
    with st.container(border=True):
        st.metric(
            label="⚡ Fastest Training (NEAT)",
            value="20.5 sec",
            delta="14.5× Faster than Deep RL",
        )
with k3:
    with st.container(border=True):
        st.metric(
            label="🛡️ Sparse-Reward Survivor",
            value="16.80 pipes",
            delta="NEAT 64 Max (PPO & DQN = 0.0)",
        )
with k4:
    with st.container(border=True):
        st.metric(
            label="🧪 Verification Suite",
            value="90 Episodes",
            delta="Seeds 42, 123, 456 · 33 Tests",
        )


# =============================================================================
# NAVIGATION TABS
# =============================================================================
tab_demo, tab_curves, tab_ablations, tab_findings = st.tabs(
    [
        "🎮 Live Agent Simulator",
        "📈 Learning Curves & Benchmark",
        "🔬 Multi-Seed & Ablation Studies",
        "📝 Research Findings & Analysis",
    ]
)


# =============================================================================
# TAB 1: LIVE AGENT SIMULATOR & PARADIGM SHOWCASE
# =============================================================================
with tab_demo:
    col_left, col_right = st.columns([1.15, 0.85], gap="medium")

    # Configure right control panel first so we know the selected policy & slider values
    with col_right:
        with st.container(border=True):
            render_html(
                """
                <div class="card-title-row">
                    <span class="card-title">🎛️ Simulation &amp; Physics Controls</span>
                    <span class="card-badge">Interactive</span>
                </div>
                """
            )

            # Keep as selectbox[0] for AppTest compatibility
            agent_choice = st.selectbox(
                "Select AI Policy",
                [
                    "PPO (Trained - Best Overall)",
                    "NEAT (Trained - Neuroevolution)",
                    "DQN (Trained - Value Based)",
                    "Random Agent (Untrained Baseline)",
                ],
            )
            prof = POLICY_PROFILES[agent_choice]

            render_html(
                f"""
                <div class="policy-banner" style="border-left-color:{prof['accent']};">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.2rem;">
                        <span style="font-size:0.84rem; font-weight:700; color:#f8fafc;">{prof['paradigm']}</span>
                        <span style="font-size:0.7rem; font-weight:700; color:{prof['accent']};">{prof['badge']}</span>
                    </div>
                    <div style="font-size:0.78rem; color:#94a3b8; line-height:1.4;">{prof['desc']}</div>
                    <div class="policy-specs-row">
                        <div>
                            <div class="spec-lbl">30-Ep Eval Score</div>
                            <div class="spec-val" style="color:{prof['accent']};">{prof['eval_score']}</div>
                        </div>
                        <div>
                            <div class="spec-lbl">Peak / Cap</div>
                            <div class="spec-val">{prof['max_score']}</div>
                        </div>
                        <div>
                            <div class="spec-lbl">Train Time</div>
                            <div class="spec-val">{prof['train_time']}</div>
                        </div>
                    </div>
                </div>
                """
            )

            s_col1, s_col2 = st.columns(2, gap="small")
            with s_col1:
                pipe_gap = st.slider(
                    "Pipe Gap Size (px)",
                    min_value=100,
                    max_value=180,
                    value=140,
                    step=5,
                    help="Vertical opening between top and bottom pipes (Standard = 140px).",
                )
                max_pipes = st.slider(
                    "Target Pipe Cap",
                    min_value=10,
                    max_value=100,
                    value=30,
                    step=10,
                    help="Stop the live rollout automatically once the agent clears this many pipes.",
                )
            with s_col2:
                pipe_speed = st.slider(
                    "Scroll Speed (px/f)",
                    min_value=2.5,
                    max_value=5.5,
                    value=3.5,
                    step=0.5,
                    help="Horizontal scrolling velocity of pipes (Standard = 3.5 px/frame).",
                )
                sim_seed = st.number_input(
                    "Episode Random Seed",
                    min_value=1,
                    max_value=99999,
                    value=1003,
                    step=1,
                )

            t_col1, t_col2 = st.columns(2, gap="small")
            with t_col1:
                show_debug = st.toggle("🎯 Debug Hitboxes", value=False)
            with t_col2:
                fast_forward = st.toggle("⚡ 2× Turbo Speed", value=False)

            # Keep as button[0] for AppTest compatibility
            run_btn = st.button(
                "▶️ Run Live Episode in Browser",
                type="primary",
                width="stretch",
            )

    with col_left:
        with st.container(border=True):
            render_html(
                f"""
                <div class="card-title-row">
                    <span class="card-title">🖥️ Environment Viewport — {prof['short']}</span>
                    <span class="card-badge" style="color:{prof['accent']}; border-color:{prof['accent']}55;">
                        Gap {pipe_gap}px · Speed {pipe_speed:.1f}px/f
                    </span>
                </div>
                """
            )

            vp_col, hud_col = st.columns([0.92, 1.08], gap="medium")
            with vp_col:
                frame_placeholder = st.empty()
            with hud_col:
                metrics_placeholder = st.empty()
                status_placeholder = st.empty()

            if run_btn:
                env = FlappyBirdEnv(
                    render_mode="rgb_array",
                    normalize_obs=True,
                    pipe_gap_size=pipe_gap,
                    pipe_speed=pipe_speed,
                )
                env.game.show_debug = bool(show_debug)
                obs, info = env.reset(seed=int(sim_seed))
                env.game.show_debug = bool(show_debug)

                agent_kind, loaded_model = load_cached_agent(agent_choice)
                net = loaded_model if agent_kind == "neat" else None
                sb3_model = loaded_model if agent_kind == "sb3" else None

                terminated = False
                truncated = False
                step_idx = 0
                cum_reward = 0.0
                flap_count = 0
                frame_stride = 4 if fast_forward else 2
                sleep_dt = 0.01 if fast_forward else 0.02

                try:
                    while not (terminated or truncated):
                        if net is not None:
                            out = net.activate(obs)
                            action = 1 if out[0] > 0.0 else 0
                        elif sb3_model is not None:
                            act, _ = sb3_model.predict(obs, deterministic=True)
                            action = int(act)
                        else:
                            action = int(env.action_space.sample())

                        if action == 1:
                            flap_count += 1

                        obs, reward, terminated, truncated, info = env.step(action)
                        cum_reward += float(reward)
                        step_idx += 1

                        if step_idx == 1 or step_idx % frame_stride == 0 or terminated or info["score"] >= max_pipes:
                            frame = env.render()
                            if frame is not None:
                                frame_placeholder.image(frame, width="stretch")
                            metrics_placeholder.markdown(
                                build_telemetry_panel_html(
                                    score=info["score"],
                                    max_pipes=max_pipes,
                                    frames=info["frames_survived"],
                                    cum_reward=cum_reward,
                                    action=action,
                                    obs=obs,
                                    status_text=f"STEP {step_idx}",
                                ),
                                unsafe_allow_html=True,
                            )
                            time.sleep(sleep_dt)

                        if info["score"] >= max_pipes:
                            flap_rate = (flap_count / max(1, step_idx)) * 100.0
                            status_placeholder.success(
                                f"🎉 **Target Reached!** Cleared **{info['score']} pipes** "
                                f"({info['frames_survived']} frames · Flap rate `{flap_rate:.1f}%`)."
                            )
                            break

                    if terminated:
                        flap_rate = (flap_count / max(1, step_idx)) * 100.0
                        status_placeholder.info(
                            f"🏁 **Episode Complete:** Cleared **{info['score']} pipes** "
                            f"({info['frames_survived']} frames · Flap rate `{flap_rate:.1f}%`)."
                        )
                finally:
                    env.close()
            else:
                preview_gif = prof["gif"]
                if os.path.exists(preview_gif):
                    frame_placeholder.image(preview_gif, width="stretch")
                metrics_placeholder.markdown(
                    build_telemetry_panel_html(
                        score=0,
                        max_pipes=max_pipes,
                        frames=0,
                        cum_reward=0.0,
                        action=0,
                        obs=np.array([0.50, 0.00, 0.72, 0.38, 0.62], dtype=np.float32),
                        status_text="PREVIEW MODE",
                    ),
                    unsafe_allow_html=True,
                )
                status_placeholder.caption(
                    "Showing pre-recorded preview for the selected policy. Click **▶️ Run Live Episode in Browser** to stream live physics."
                )

    # Clean 4-card Paradigm Comparison Grid below
    st.markdown("#### 🎞️ Side-by-Side Paradigm Showcase (Identical Seed Rollouts)")
    g_cols = st.columns(4, gap="medium")
    showcase_items = [
        ("🎲 Random Baseline", "0.00 ± 0.00 pipes", "Max: 0 · ~38 frames", "docs/random_agent_demo.gif", "#94a3b8"),
        ("⚡ NEAT (Neuroevolution)", "31.87 ± 28.93 pipes", "Max: 100 · 20.5s train", "docs/neat_trained_demo.gif", "#34d399"),
        ("🎯 DQN (Value DRL)", "15.80 ± 13.12 pipes", "Max: 47 · 100k Replay", "docs/dqn_trained_demo.gif", "#fb923c"),
        ("🏆 PPO (Actor-Critic)", "59.57 ± 38.39 pipes", "Max: 100 · 184 Train Peak", "docs/ppo_trained_demo.gif", "#38bdf8"),
    ]
    for col, (title, score_txt, sub_txt, gif_path, accent) in zip(g_cols, showcase_items):
        with col:
            with st.container(border=True):
                render_html(
                    f"""
                    <div style="margin-bottom:0.55rem;">
                        <div style="font-size:0.9rem; font-weight:700; color:#f8fafc;">{title}</div>
                        <div style="font-size:0.82rem; font-weight:700; color:{accent};">{score_txt}</div>
                        <div style="font-size:0.74rem; color:#94a3b8;">{sub_txt}</div>
                    </div>
                    """
                )
                if os.path.exists(gif_path):
                    st.image(gif_path, width="stretch")


# =============================================================================
# TAB 2: LEARNING CURVES & BENCHMARK TABLE
# =============================================================================
with tab_curves:
    with st.container(border=True):
        render_html(
            """
            <div class="card-title-row">
                <span class="card-title">📊 Sample-Aligned Learning Curves (Cumulative Environment Steps vs. Score)</span>
                <span class="card-badge">Checkpoints 3–5</span>
            </div>
            """
        )
        if os.path.exists("docs/learning_curve_comparison.png"):
            st.image("docs/learning_curve_comparison.png", width="stretch")

    with st.container(border=True):
        render_html(
            """
            <div class="card-title-row">
                <span class="card-title">🏅 30-Episode Deterministic Evaluation Summary</span>
                <span class="card-badge">Max Cap = 100 Pipes</span>
            </div>
            """
        )
        benchmark_df = pd.DataFrame(
            [
                {
                    "Algorithm": "🏆 PPO (8 Parallel Envs)",
                    "Paradigm": "On-Policy Actor-Critic (Clipped Policy Gradient)",
                    "Total Env Steps": "1,015,808",
                    "Eval Mean ± Std (30 Eps)": "59.57 ± 38.39",
                    "Eval Max Score": "100 (Cap)",
                    "Train Peak Score": 184,
                    "Wall-Clock Time": "~3.8 min (230s)",
                },
                {
                    "Algorithm": "⚡ NEAT (Pop=100, 60 Gens)",
                    "Paradigm": "Neuroevolution of Augmenting Topologies",
                    "Total Env Steps": "1,533,253",
                    "Eval Mean ± Std (30 Eps)": "31.87 ± 28.93",
                    "Eval Max Score": "100 (Cap)",
                    "Train Peak Score": 70,
                    "Wall-Clock Time": "~20.5 sec",
                },
                {
                    "Algorithm": "🎯 DQN (Replay=100k)",
                    "Paradigm": "Off-Policy Value-Based TD Learning",
                    "Total Env Steps": "1,000,000",
                    "Eval Mean ± Std (30 Eps)": "15.80 ± 13.12",
                    "Eval Max Score": "47",
                    "Train Peak Score": 16,
                    "Wall-Clock Time": "~5.0 min (298s)",
                },
                {
                    "Algorithm": "🎲 Random Baseline",
                    "Paradigm": "Uniform Random Actions",
                    "Total Env Steps": "5,000",
                    "Eval Mean ± Std (30 Eps)": "0.00 ± 0.00",
                    "Eval Max Score": "0",
                    "Train Peak Score": 0,
                    "Wall-Clock Time": "<0.1 sec",
                },
            ]
        )
        st.dataframe(benchmark_df, width="stretch", hide_index=True)

    exp_data = load_experiment_logs()
    if exp_data and "multi_seed" in exp_data:
        dist_cols = st.columns(3, gap="medium")
        for idx, (algo, color) in enumerate([("PPO", "#38bdf8"), ("NEAT", "#34d399"), ("DQN", "#fb923c")]):
            scores_list = exp_data["multi_seed"].get(algo, {}).get("42", {}).get("scores", [])
            if scores_list:
                with dist_cols[idx]:
                    with st.container(border=True):
                        arr = np.array(scores_list)
                        pct_100 = int(np.sum(arr >= 100))
                        render_html(
                            f"""
                            <div class="card-title-row">
                                <span class="card-title">{algo} — 30-Ep Scores</span>
                                <span class="card-badge" style="color:{color};">{pct_100}/30 Cap Runs</span>
                            </div>
                            """
                        )
                        chart_df = pd.DataFrame(
                            {"Episode": range(1, len(scores_list) + 1), "Pipes Cleared": scores_list}
                        )
                        st.bar_chart(chart_df, x="Episode", y="Pipes Cleared", color=color, height=180)


# =============================================================================
# TAB 3: CHECKPOINT 6 ABLATIONS & MULTI-SEED STABILITY
# =============================================================================
with tab_ablations:
    with st.container(border=True):
        render_html(
            """
            <div class="card-title-row">
                <span class="card-title">🔬 Controlled Ablations &amp; Multi-Seed Stability</span>
                <span class="card-badge">Checkpoint 6</span>
            </div>
            """
        )
        if os.path.exists("docs/ablation_studies.png"):
            st.image("docs/ablation_studies.png", width="stretch")

    exp_data = load_experiment_logs()
    if exp_data is not None:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            with st.container(border=True):
                render_html(
                    """
                    <div class="card-title-row">
                        <span class="card-title">1. Multi-Seed Stability (Seeds 42, 123, 456)</span>
                        <span class="card-badge">30 Eps / Seed</span>
                    </div>
                    """
                )
                ms_rows = []
                for algo in ["PPO", "NEAT", "DQN"]:
                    s42 = exp_data["multi_seed"][algo]["42"]["eval_avg"]
                    s123 = exp_data["multi_seed"][algo]["123"]["eval_avg"]
                    s456 = exp_data["multi_seed"][algo]["456"]["eval_avg"]
                    summ = exp_data["multi_seed_summary"][algo]
                    ms_rows.append(
                        {
                            "Algorithm": algo,
                            "Seed 42": f"{s42:.2f}",
                            "Seed 123": f"{s123:.2f}",
                            "Seed 456": f"{s456:.2f}",
                            "Across-Seed Mean ± Std": f"{summ['mean_across_seeds']:.2f} ± {summ['std_across_seeds']:.2f}",
                            "Peak Max": summ["max_across_seeds"],
                        }
                    )
                st.dataframe(pd.DataFrame(ms_rows), width="stretch", hide_index=True)

        with col_b:
            with st.container(border=True):
                render_html(
                    """
                    <div class="card-title-row">
                        <span class="card-title">2. Reward &amp; Observation Ablations</span>
                        <span class="card-badge">Sparse &amp; 4D State</span>
                    </div>
                    """
                )
                ab_rows = []
                for algo in ["PPO", "NEAT", "DQN"]:
                    d_val = exp_data["reward_ablation"][f"{algo}_Dense"]
                    s_val = exp_data["reward_ablation"][f"{algo}_Sparse"]
                    r_val = exp_data["observation_ablation"][f"{algo}_Reduced4D"]
                    ab_rows.append(
                        {
                            "Algorithm": algo,
                            "Full 5D + Dense": f"{d_val['eval_avg']:.2f} (max {d_val['eval_max']})",
                            "Sparse Reward Only": f"{s_val['eval_avg']:.2f} (max {s_val['eval_max']})",
                            "Reduced 4D (No Vy)": f"{r_val['eval_avg']:.2f} (max {r_val['eval_max']})",
                        }
                    )
                st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)

        if "difficulty_generalization" in exp_data:
            with st.container(border=True):
                render_html(
                    """
                    <div class="card-title-row">
                        <span class="card-title">3. Zero-Shot Difficulty Generalization (Trained on Standard Gap=140, Speed=3.5)</span>
                        <span class="card-badge">Out-of-Distribution Physics</span>
                    </div>
                    """
                )
                diff_rows = []
                for tier_name, tier_dict in exp_data["difficulty_generalization"].items():
                    row = {"Difficulty Tier": tier_name}
                    for algo in ["NEAT", "DQN", "PPO"]:
                        if algo in tier_dict:
                            m = tier_dict[algo]
                            row[f"{algo} (Mean ± Std / Max)"] = (
                                f"{m['avg_score']:.2f} ± {m['std_score']:.2f} (max {m['max_score']})"
                            )
                    diff_rows.append(row)
                st.dataframe(pd.DataFrame(diff_rows), width="stretch", hide_index=True)


# =============================================================================
# TAB 4: CHECKPOINT 7 RESEARCH WRITE-UP
# =============================================================================
with tab_findings:
    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        with st.container(border=True):
            render_html(
                """
                <div style="font-size:0.73rem; font-weight:800; color:#38bdf8; text-transform:uppercase; margin-bottom:0.25rem;">
                    1. Overall Policy Winner · PPO
                </div>
                <div style="font-size:0.96rem; font-weight:700; color:#f8fafc; margin-bottom:0.35rem;">
                    Vectorized Rollouts Stabilize GAE
                </div>
                <div style="font-size:0.82rem; color:#94a3b8; line-height:1.5;">
                    Parallelizing across <strong>8 environments</strong> decorrelates on-policy trajectories and prevents value collapse, achieving <strong>59.57 ± 38.39 pipes</strong> (184 training peak).
                </div>
                """
            )
    with f2:
        with st.container(border=True):
            render_html(
                """
                <div style="font-size:0.73rem; font-weight:800; color:#34d399; text-transform:uppercase; margin-bottom:0.25rem;">
                    2. Speed &amp; Ablation Winner · NEAT
                </div>
                <div style="font-size:0.96rem; font-weight:700; color:#f8fafc; margin-bottom:0.35rem;">
                    Gradient-Free Episodic Selection
                </div>
                <div style="font-size:0.82rem; color:#94a3b8; line-height:1.5;">
                    Selecting directly on episode fitness trains in <strong>20.5 seconds</strong> and uniquely survives <strong>sparse rewards (16.80 avg / 64 max)</strong> and <strong>4D velocity removal (23.93 avg)</strong>.
                </div>
                """
            )
    with f3:
        with st.container(border=True):
            render_html(
                """
                <div style="font-size:0.73rem; font-weight:800; color:#f87171; text-transform:uppercase; margin-bottom:0.25rem;">
                    3. Deep RL Failure Modes
                </div>
                <div style="font-size:0.96rem; font-weight:700; color:#f8fafc; margin-bottom:0.35rem;">
                    Gradient Starvation &amp; State Aliasing
                </div>
                <div style="font-size:0.82rem; color:#94a3b8; line-height:1.5;">
                    Under sparse rewards, untrained birds crash in ~38 frames (&lt;95 frames to 1st pipe), yielding zero return and zero gradient. Omitting velocity aliases rising vs. falling states.
                </div>
                """
            )

    with st.container(border=True):
        if os.path.exists("docs/findings_report.md"):
            with open("docs/findings_report.md", "r") as f:
                md_lines = [line for line in f.read().splitlines() if not line.strip().startswith("![")]
                st.markdown("\n".join(md_lines))
        else:
            st.info("Findings report (`docs/findings_report.md`) will appear here once generated.")
