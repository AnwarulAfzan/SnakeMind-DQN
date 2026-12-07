"""Matplotlib plots for training curves and agent comparisons.

Colour rules (from the project's data-viz guidelines): categorical hues are
assigned in a fixed order, never cycled; lines are thin (2px); gridlines and
axes are recessive; every multi-series chart has a legend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")          # file output only; works without a display
import matplotlib.pyplot as plt
import pandas as pd

# Categorical palette, fixed order (light-surface values).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SURFACE, TEXT, TEXT_DIM, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"


def _style(ax: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.set_xlabel(xlabel, color=TEXT_DIM, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_DIM, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=TEXT_DIM, labelsize=8)


def plot_training_curves(run_dir: str | Path, out_path: Optional[str | Path] = None,
                         window: int = 50) -> Path:
    """Score, reward, epsilon and loss for one training run (reads metrics.csv)."""
    run_dir = Path(run_dir)
    metrics = pd.read_csv(run_dir / "metrics.csv")
    if metrics.empty:
        raise ValueError(f"{run_dir / 'metrics.csv'} has no rows yet.")
    out_path = Path(out_path) if out_path else run_dir / "training_curves.png"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), facecolor=SURFACE)
    ep = metrics["episode"]

    ax = axes[0, 0]
    ax.plot(ep, metrics["score"], color=SERIES[0], alpha=0.25, linewidth=1, label="episode score")
    ax.plot(ep, metrics["score"].rolling(window, min_periods=1).mean(), color=SERIES[0],
            linewidth=2, label=f"moving average ({window})")
    _style(ax, "episode", "score (food eaten)", "Score")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    ax.plot(ep, metrics["reward"].rolling(window, min_periods=1).mean(), color=SERIES[1], linewidth=2,
            label="cumulative reward (moving average)")
    _style(ax, "episode", "reward per episode", "Cumulative reward")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    ax.plot(ep, metrics["epsilon"], color=SERIES[2], linewidth=2, label="epsilon")
    _style(ax, "episode", "epsilon", "Exploration rate")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    loss = metrics.dropna(subset=["loss"])
    if not loss.empty:
        ax.plot(loss["episode"], loss["loss"].rolling(window, min_periods=1).mean(),
                color=SERIES[3], linewidth=2, label="Huber loss (moving average)")
        ax.legend(frameon=False, fontsize=8)
    _style(ax, "episode", "loss", "Training loss")

    fig.suptitle(f"Training run: {run_dir.name}", x=0.01, ha="left", color=TEXT, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


AGENT_FAMILIES = ["random", "rule-based", "BFS pathfinding", "DQN (basic state)", "DQN (flood state)", "human"]


def agent_family(agent: str) -> str:
    """Group agents so colour encodes the KIND of agent (stable, never cycled)."""
    name = str(agent).lower()
    if name.startswith("dqn"):
        return "DQN (flood state)" if "flood" in name else "DQN (basic state)"
    if name.startswith("human"):
        return "human"
    return {"random": "random", "rule_based": "rule-based", "pathfinding": "BFS pathfinding"}.get(name, "random")


def plot_agent_comparison(summary_csv: str | Path, out_path: Optional[str | Path] = None) -> Path:
    """Mean score ± std per agent (reads comparison_summary.csv). Colour = agent family."""
    summary = pd.read_csv(summary_csv)
    out_path = Path(out_path) if out_path else Path(summary_csv).with_name("agent_comparison.png")
    fig, ax = plt.subplots(figsize=(max(8, 1.25 * len(summary)), 4.8), facecolor=SURFACE)
    positions = range(len(summary))
    stds = summary["std_score"].fillna(0) if "std_score" in summary else pd.Series(0, index=summary.index)
    pad = 0.03 * float((summary["mean_score"] + stds).max() or 1)
    used: list[str] = []
    for i, row in summary.iterrows():
        family = agent_family(row["agent"])
        label = family if family not in used else None
        used.append(family)
        ax.bar(i, row["mean_score"], width=0.6, color=SERIES[AGENT_FAMILIES.index(family)], label=label,
               yerr=stds[i], capsize=4, error_kw={"ecolor": TEXT_DIM, "linewidth": 1})
        ax.text(i, row["mean_score"] + stds[i] + pad, f"{row['mean_score']:.1f}",
                ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_ylim(0, float((summary["mean_score"] + stds).max()) * 1.15 + 1)
    ax.set_xticks(list(positions))
    ax.set_xticklabels([str(a).replace(" (", "\n(").replace("/", "/\n").replace(", ", ",\n") for a in summary["agent"]], fontsize=7)
    _style(ax, "", "mean score ± std (food eaten)", "Agent comparison")
    ax.grid(False, axis="x")
    if len(set(used)) > 1:
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_run_comparison(runs: dict[str, Sequence[pd.DataFrame]], out_path: str | Path,
                        title: str = "Learning curves", window: int = 50) -> Path:
    """Moving-average score of several named groups of runs (mean over seeds, band = min/max)."""
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=SURFACE)
    for i, (label, frames) in enumerate(runs.items()):
        smoothed = [f.set_index("episode")["score"].rolling(window, min_periods=1).mean() for f in frames]
        joined = pd.concat(smoothed, axis=1).dropna()
        colour = SERIES[i % len(SERIES)]
        ax.plot(joined.index, joined.mean(axis=1), color=colour, linewidth=2, label=label)
        if joined.shape[1] > 1:
            ax.fill_between(joined.index, joined.min(axis=1), joined.max(axis=1),
                            color=colour, alpha=0.12, linewidth=0)
    _style(ax, "episode", f"score (moving average {window})", title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
