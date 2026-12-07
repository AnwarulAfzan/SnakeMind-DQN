"""SnakeMind-DQN analytics dashboard.

    streamlit run dashboard/app.py

Reads ONLY files produced by real runs:
    runs/<run>/metrics.csv, eval.csv, config.yaml, summary.json, checkpoints/
    results/comparison_summary.csv                (python evaluate.py)
    results/experiments/<name>_summary.csv|_runs.csv (python run_experiments.py)
If a file does not exist the dashboard says so; it never invents numbers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent.parent
RUN_ROOTS = [ROOT / "runs", ROOT / "results" / "experiments" / "runs"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

st.set_page_config(page_title="SnakeMind-DQN", page_icon="🐍", layout="wide")


# ----------------------------------------------------------------- helpers
def list_runs() -> list[Path]:
    """Main runs (runs/) first, then experiment runs; most recently updated first in each group."""
    runs: list[Path] = []
    for root in RUN_ROOTS:
        if root.exists():
            found = list(root.rglob("metrics.csv"))
            found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            runs += [p.parent for p in found]
    return runs


def read_csv(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else None
    except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError):
        return None      # file being written right now; try again on next refresh


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def empty(msg: str) -> None:
    st.info(msg)


# ------------------------------------------------------------------- tabs
def tab_overview(run: Path, metrics: pd.DataFrame, window: int) -> None:
    last = metrics.iloc[-1]
    moving = metrics["score"].rolling(window, min_periods=1).mean()
    loss = metrics["loss"].dropna()
    c = st.columns(5)
    c[0].metric("Training episodes", f"{int(last['episode']):,}")
    c[1].metric("Current score", int(last["score"]))
    c[2].metric("Highest score", int(metrics["score"].max()))
    c[3].metric("Average score", f"{metrics['score'].mean():.2f}")
    c[4].metric(f"Moving avg ({window})", f"{moving.iloc[-1]:.2f}")
    c = st.columns(5)
    c[0].metric("Cumulative reward (last ep.)", f"{last['reward']:.1f}")
    c[1].metric("Training loss (last ep.)", f"{loss.iloc[-1]:.4f}" if len(loss) else "n/a (warm-up)")
    c[2].metric("Epsilon", f"{last['epsilon']:.3f}")
    c[3].metric("Training duration", fmt_duration(last["elapsed_sec"]))
    c[4].metric("Environment steps", f"{int(last['env_steps']):,}")

    st.subheader("Model checkpoints")
    ckpts = sorted((run / "checkpoints").glob("*.pt")) if (run / "checkpoints").exists() else []
    if ckpts:
        st.dataframe(pd.DataFrame([{
            "file": p.name, "size (KB)": round(p.stat().st_size / 1024, 1),
            "saved": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))}
            for p in ckpts]), hide_index=True, width="stretch")
    else:
        empty("No checkpoints saved yet.")
    summary = run / "summary.json"
    if summary.exists():
        with st.expander("Run summary (summary.json)"):
            st.json(json.loads(summary.read_text(encoding="utf-8")))


def tab_training(metrics: pd.DataFrame, window: int) -> None:
    df = metrics.set_index("episode")
    plot = pd.DataFrame({"episode score": df["score"],
                         f"moving average ({window})": df["score"].rolling(window, min_periods=1).mean()})
    st.subheader("Score")
    st.line_chart(plot, color=[COLORS[0] + "55", COLORS[0]])
    left, right = st.columns(2)
    with left:
        st.subheader("Cumulative reward per episode")
        st.line_chart(pd.DataFrame({"reward (moving average)": df["reward"].rolling(window, min_periods=1).mean()}),
                      color=[COLORS[1]])
        st.subheader("Epsilon decay")
        st.line_chart(df[["epsilon"]], color=[COLORS[2]])
    with right:
        st.subheader("Training loss")
        loss = df["loss"].dropna()
        if len(loss):
            st.line_chart(pd.DataFrame({"Huber loss (moving average)": loss.rolling(window, min_periods=1).mean()}),
                          color=[COLORS[3]])
        else:
            empty("Loss appears once the replay buffer holds enough data (learning_starts).")
        st.subheader("Episode end causes")
        st.bar_chart(metrics["cause"].value_counts(), color=COLORS[0])


def tab_evaluation(run: Path) -> None:
    ev = read_csv(run / "eval.csv")
    if ev is None or ev.empty:
        empty("No periodic evaluations yet. They are written every `training.eval_interval` episodes "
              "(frozen weights, greedy policy, fixed seeds).")
        return
    st.caption("Periodic evaluation during training: frozen weights, greedy policy, same seeds every time.")
    st.line_chart(ev.set_index("episode")[["mean_score", "max_score"]], color=[COLORS[0], COLORS[1]])
    st.line_chart(ev.set_index("episode")[["collision_rate"]], color=[COLORS[7]])
    st.dataframe(ev.round(3), hide_index=True, width="stretch")


def tab_comparison() -> None:
    path = ROOT / "results" / "comparison_summary.csv"
    df = read_csv(path)
    if df is None:
        empty("No comparison yet. Run:  `python evaluate.py --agents random rule_based pathfinding "
              "dqn:runs/<run>/checkpoints/best.pt`")
        return
    st.caption("All agents played the same seeds. DQN used frozen weights and a greedy policy. "
               "The human row (if present) used different seeds and few games, so treat it as indicative only.")
    chart = df.set_index("agent")[["mean_score"]]
    st.bar_chart(chart, color=COLORS[0])
    cols = [c for c in ["agent", "episodes", "mean_score", "std_score", "median_score", "max_score",
                        "mean_steps", "mean_reward", "collision_rate"] if c in df]
    st.dataframe(df[cols].round(2), hide_index=True, width="stretch")
    st.caption("A high max score alone is not evidence of quality; read mean and std together.")


def tab_experiments() -> None:
    folder = ROOT / "results" / "experiments"
    summaries = sorted(folder.glob("*_summary.csv")) if folder.exists() else []
    if not summaries:
        empty("No experiments yet. Run:  `python run_experiments.py --experiment learning_rate`")
        return
    names = [p.name.replace("_summary.csv", "") for p in summaries]
    choice = st.selectbox("Experiment", names)
    summary = read_csv(folder / f"{choice}_summary.csv")
    runs = read_csv(folder / f"{choice}_runs.csv")
    if summary is None:
        return
    n = int(summary["n_seeds"].max())
    st.caption(f"Each variant: mean ± std over {n} seed(s), final weights, greedy, held-out evaluation seeds. "
               "Small seed counts mean wide uncertainty; do not over-read small differences.")
    chart = summary.set_index("variant")[["eval_mean_score_mean"]]
    st.bar_chart(chart, color=COLORS[0])
    cols = ["variant", "n_seeds", "eval_mean_score_mean", "eval_mean_score_std", "eval_max_score_mean",
            "eval_collision_rate_mean", "final_train_avg_mean", "auc_score_mean",
            "episodes_to_threshold_mean", "reached_threshold", "training_time_sec_mean"]
    st.dataframe(summary[[c for c in cols if c in summary]].round(2), hide_index=True, width="stretch")
    curves = folder / f"{choice}_curves.png"
    if curves.exists():
        st.image(str(curves), caption="Learning curves (mean over seeds, band = min/max)")
    if runs is not None:
        with st.expander("Per-run results"):
            st.dataframe(runs.drop(columns=["run_dir"], errors="ignore").round(3), hide_index=True,
                         width="stretch")


def tab_hyperparameters(run: Path) -> None:
    cfg_path = run / "config.yaml"
    if not cfg_path.exists():
        empty("No config.yaml in this run folder.")
        return
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    left, right = st.columns(2)
    with left:
        st.subheader("Agent")
        st.json(cfg["agent"])
        st.subheader("Training")
        st.json(cfg["training"])
    with right:
        st.subheader("Environment")
        st.json(cfg["env"])
        st.subheader("Reward")
        st.json(cfg["reward"])
        st.subheader("State")
        st.json(cfg["state"])


# -------------------------------------------------------------------- main
def render(run: Path, window_override: int | None) -> None:
    metrics = read_csv(run / "metrics.csv")
    cfg_path = run / "config.yaml"
    window = window_override or 100
    if cfg_path.exists() and not window_override:
        window = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["training"].get("moving_average_window", 100)
    if metrics is None or metrics.empty:
        empty("This run has no completed episodes yet.")
        return
    tabs = st.tabs(["Overview", "Training curves", "Evaluation", "Agent comparison",
                    "Experiments", "Hyperparameters"])
    with tabs[0]:
        tab_overview(run, metrics, window)
    with tabs[1]:
        tab_training(metrics, window)
    with tabs[2]:
        tab_evaluation(run)
    with tabs[3]:
        tab_comparison()
    with tabs[4]:
        tab_experiments()
    with tabs[5]:
        tab_hyperparameters(run)


def main() -> None:
    st.title("🐍 SnakeMind-DQN")
    st.caption("Deep Q-Network Snake agent: live view of real training logs and evaluation results.")
    runs = list_runs()
    with st.sidebar:
        st.header("Run")
        if not runs:
            st.warning("No runs found.")
        labels = {str(p.relative_to(ROOT)): p for p in runs}
        choice = st.selectbox("Training run", list(labels))
        window = st.number_input("Moving-average window (0 = from config)", 0, 1000, 0, step=10)
        live = st.checkbox("Auto-refresh (watch a run in progress)", value=False)
        every = st.slider("Refresh every (s)", 2, 30, 5) if live else None
        if st.button("Reload now"):
            st.rerun()

    if not choice:
        st.info("No training runs yet. Start one:\n\n```\npython train.py --episodes 1000 --run-name base\n```")
        # comparison / experiments tabs are independent of a run
        tab_comparison()
        tab_experiments()
        return

    run = labels[choice]
    fragment = st.fragment(run_every=every)(lambda: render(run, int(window) or None))
    fragment()


main()
