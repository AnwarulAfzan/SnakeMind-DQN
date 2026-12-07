"""Experiment runner, aggregation, plots and headless rendering."""

import math

import numpy as np
import pandas as pd
import pytest

from snakemind.environment.snake_env import SnakeEnv
from snakemind.training.experiments import (EXPERIMENTS, aggregate, build_tasks,
                                            learning_curve_stats, run_experiment)
from snakemind.training.trainer import Trainer
from snakemind.utils.visualization import (plot_agent_comparison, plot_run_comparison,
                                           plot_training_curves)


def test_every_experiment_has_at_least_two_variants():
    assert len(EXPERIMENTS) == 8
    assert all(len(v) >= 2 for v in EXPERIMENTS.values())


def test_learning_curve_stats():
    metrics = pd.DataFrame({"episode": range(1, 7), "score": [0, 0, 2, 4, 6, 8]})
    stats = learning_curve_stats(metrics, window=2, threshold=5.0)
    assert stats["episodes_to_threshold"] == 5          # moving avg (4+6)/2 = 5 at episode 5
    assert stats["final_train_avg"] == 7.0
    never = learning_curve_stats(metrics, window=2, threshold=100)
    assert math.isnan(never["episodes_to_threshold"])


def test_build_tasks_applies_overrides_and_rejects_unknown(tiny_cfg, tmp_path):
    tasks = build_tasks("double_dqn", tiny_cfg, [0, 1], 5, 3, tmp_path, 5.0)
    assert len(tasks) == 4
    assert {t["config"]["agent"]["double_dqn"] for t in tasks} == {True, False}
    assert all(t["config"]["training"]["episodes"] == 5 for t in tasks)
    with pytest.raises(ValueError):
        build_tasks("nope", tiny_cfg, [0], 5, 3, tmp_path, 5.0)


def test_aggregate_mean_and_std_over_seeds():
    runs = pd.DataFrame({
        "variant": ["a", "a", "b", "b"], "seed": [0, 1, 0, 1],
        **{m: [1.0, 3.0, 5.0, 5.0] for m in (
            "eval_mean_score", "eval_std_score", "eval_max_score", "eval_mean_steps",
            "eval_mean_reward", "eval_collision_rate", "final_train_avg", "auc_score",
            "training_time_sec")},
        "episodes_to_threshold": [10.0, np.nan, 4.0, 6.0],
    })
    out = aggregate(runs).set_index("variant")
    assert out.loc["a", "eval_mean_score_mean"] == 2.0
    assert out.loc["a", "eval_mean_score_std"] == pytest.approx(np.sqrt(2))
    assert out.loc["a", "reached_threshold"] == 1 and out.loc["b", "reached_threshold"] == 2


def test_run_experiment_end_to_end(tiny_cfg, tmp_path):
    runs, summary = run_experiment("double_dqn", tiny_cfg, seeds=[0], episodes=3,
                                   eval_episodes=2, out_root=tmp_path, workers=1)
    assert len(runs) == 2 and set(summary["variant"]) == {"standard_dqn", "double_dqn"}
    assert (tmp_path / "double_dqn_runs.csv").exists()
    assert (tmp_path / "double_dqn_summary.csv").exists()
    assert (runs["episodes"] == 3).all()


def test_plots_are_written(tiny_cfg, tmp_path):
    trainer = Trainer(tiny_cfg)
    trainer.train()
    png = plot_training_curves(trainer.run_dir, window=2)
    assert png.exists() and png.stat().st_size > 0

    summary = pd.DataFrame({"agent": ["random", "rule_based"], "mean_score": [0.2, 10.0],
                            "std_score": [0.4, 3.0]})
    csv = tmp_path / "comparison_summary.csv"
    summary.to_csv(csv, index=False)
    assert plot_agent_comparison(csv).exists()

    frames = [pd.read_csv(trainer.run_dir / "metrics.csv")]
    assert plot_run_comparison({"run": frames}, tmp_path / "curves.png", window=2).exists()


def test_headless_rgb_render():
    env = SnakeEnv(render_mode="rgb_array")
    env.reset(seed=0)
    env.hud = {"Score": 0, "_series": [0, 1, 2], "_help": "line one\nline two"}
    frame = env.render()
    env.close()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.shape[0] > 0
