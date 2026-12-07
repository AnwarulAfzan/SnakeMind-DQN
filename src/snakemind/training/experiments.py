"""Controlled experiments: vary ONE thing, keep everything else fixed, repeat over seeds.

Each experiment maps variant names to config overrides. Every (variant, seed)
pair is one training run. Afterwards the FINAL weights are evaluated greedily
on held-out seeds (a range that training and periodic evaluation never use),
so reported numbers are not inflated by checkpoint selection.

Reported per run:
    eval_mean_score, eval_std_score, eval_max_score, eval_mean_steps,
    eval_mean_reward, eval_collision_rate, training_time_sec,
    final_train_avg (mean score of the last window of training episodes),
    auc_score (mean moving-average score over training = learning efficiency),
    episodes_to_threshold (first episode whose moving average reaches the
                           threshold; NaN if never reached).
"""

from __future__ import annotations

import copy
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from snakemind.config import Config, apply_overrides, config_from_dict
from snakemind.training.evaluator import evaluate_agent, summarize
from snakemind.training.trainer import Trainer

HELD_OUT_EVAL_SEED = 50_000

# experiment -> variant name -> list of "dotted.key=value" overrides
EXPERIMENTS: dict[str, dict[str, list[str]]] = {
    "learning_rate": {f"lr={v}": [f"agent.lr={v}"] for v in (0.0001, 0.0005, 0.001, 0.005)},
    "discount_factor": {f"gamma={v}": [f"agent.gamma={v}"] for v in (0.5, 0.9, 0.95, 0.99)},
    "network_size": {
        "32": ["agent.network.hidden_sizes=[32]"],
        "64x64": ["agent.network.hidden_sizes=[64, 64]"],
        "128x128": ["agent.network.hidden_sizes=[128, 128]"],
        "256x256": ["agent.network.hidden_sizes=[256, 256]"],
    },
    "replay_capacity": {f"capacity={v}": [f"agent.buffer_capacity={v}"] for v in (1_000, 10_000, 100_000)},
    "exploration": {
        "linear_10k": ["agent.epsilon_decay=linear", "agent.epsilon_decay_steps=10000"],
        "linear_50k": ["agent.epsilon_decay=linear", "agent.epsilon_decay_steps=50000"],
        "exponential_0.9995": ["agent.epsilon_decay=exponential", "agent.epsilon_decay_rate=0.9995"],
        "exponential_0.99995": ["agent.epsilon_decay=exponential", "agent.epsilon_decay_rate=0.99995"],
    },
    "reward_function": {
        "baseline(+10/-10)": [],
        "step_penalty_-0.01": ["reward.step=-0.01"],
        "distance_shaping_0.1": ["reward.distance_shaping=0.1"],
        "starvation_terminate_-10": ["reward.starvation_mode=terminate", "reward.starvation=-10"],
        "big_death_-50": ["reward.death=-50"],
    },
    "state_representation": {"basic_11": ["state.kind=basic"], "flood_14": ["state.kind=flood"]},
    "double_dqn": {"standard_dqn": ["agent.double_dqn=false"], "double_dqn": ["agent.double_dqn=true"]},
}


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in text)


def learning_curve_stats(metrics: pd.DataFrame, window: int, threshold: float) -> dict[str, float]:
    moving = metrics["score"].rolling(window, min_periods=1).mean()
    reached = metrics.loc[moving >= threshold, "episode"]
    return {
        "final_train_avg": float(metrics["score"].tail(window).mean()),
        "auc_score": float(moving.mean()),
        "episodes_to_threshold": float(reached.iloc[0]) if len(reached) else math.nan,
    }


def run_one(task: dict[str, Any]) -> dict[str, Any]:
    """Train + evaluate one (variant, seed). Top-level function so it can be pickled."""
    cfg = config_from_dict(task["config"])
    run_dir = Path(task["run_dir"])
    if run_dir.exists():
        shutil.rmtree(run_dir)
    trainer = Trainer(cfg, run_dir=run_dir)
    summary = trainer.train()

    from snakemind.agents.dqn_agent import DQNAgent

    agent, _ = DQNAgent.from_checkpoint(run_dir / "checkpoints" / "latest.pt")
    results = evaluate_agent(agent, cfg, episodes=task["eval_episodes"], base_seed=HELD_OUT_EVAL_SEED)
    ev = summarize(results)
    metrics = pd.read_csv(run_dir / "metrics.csv")
    stats = learning_curve_stats(metrics, cfg.training.moving_average_window, task["threshold"])
    return {
        "experiment": task["experiment"], "variant": task["variant"], "seed": cfg.training.seed,
        "episodes": summary["episodes_completed"], "training_time_sec": summary["training_time_sec"],
        "env_steps": summary["env_steps"],
        **{f"eval_{k}": v for k, v in ev.items() if k in (
            "mean_score", "std_score", "max_score", "mean_steps", "mean_reward", "collision_rate")},
        **stats, "run_dir": str(run_dir),
    }


def build_tasks(experiment: str, base_cfg: Config, seeds: Iterable[int], episodes: int,
                eval_episodes: int, out_root: Path, threshold: float,
                variants: Optional[list[str]] = None) -> list[dict[str, Any]]:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment!r}; choose from {sorted(EXPERIMENTS)}")
    tasks = []
    for variant, overrides in EXPERIMENTS[experiment].items():
        if variants and variant not in variants:
            continue
        for seed in seeds:
            data = apply_overrides(base_cfg.to_dict(), overrides + [
                f"training.episodes={episodes}", f"training.seed={seed}",
                "training.eval_interval=0", "training.checkpoint_interval=0",
                "training.save_replay_buffer=false", "training.log_interval=0",
                f"training.run_name={_slug(variant)}_seed{seed}", "training.device=cpu"])
            tasks.append({
                "experiment": experiment, "variant": variant, "config": data,
                "run_dir": str(out_root / "runs" / experiment / f"{_slug(variant)}_seed{seed}"),
                "eval_episodes": eval_episodes, "threshold": threshold,
            })
    return tasks


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std across seeds for every variant."""
    metrics = ["eval_mean_score", "eval_std_score", "eval_max_score", "eval_mean_steps",
               "eval_mean_reward", "eval_collision_rate", "final_train_avg", "auc_score",
               "episodes_to_threshold", "training_time_sec"]
    grouped = runs.groupby("variant", sort=False)
    out = grouped.agg(n_seeds=("seed", "nunique"))
    for m in metrics:
        out[f"{m}_mean"] = grouped[m].mean()
        out[f"{m}_std"] = grouped[m].std(ddof=1) if runs["seed"].nunique() > 1 else 0.0
    out["reached_threshold"] = grouped["episodes_to_threshold"].apply(lambda s: int(s.notna().sum()))
    return out.reset_index()


def run_experiment(experiment: str, base_cfg: Config, seeds: list[int], episodes: int,
                   eval_episodes: int, out_root: str | Path = "results/experiments",
                   workers: int = 1, threshold: float = 5.0,
                   variants: Optional[list[str]] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(experiment, base_cfg, seeds, episodes, eval_episodes, out_root, threshold, variants)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(run_one, tasks))
    else:
        rows = [run_one(t) for t in tasks]
    runs = pd.DataFrame(rows)
    summary = aggregate(runs)
    runs.to_csv(out_root / f"{experiment}_runs.csv", index=False)
    summary.to_csv(out_root / f"{experiment}_summary.csv", index=False)
    return runs, summary


def default_base_config() -> Config:
    return copy.deepcopy(Config())
