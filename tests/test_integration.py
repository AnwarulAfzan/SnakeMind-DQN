"""End-to-end: training, checkpoints, resume, evaluation (frozen weights)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from snakemind.agents.dqn_agent import DQNAgent
from snakemind.training.evaluator import evaluate_agent, summarize
from snakemind.training.trainer import METRIC_FIELDS, Trainer, load_run_config


def test_training_writes_metrics_checkpoints_and_summary(tiny_cfg):
    trainer = Trainer(tiny_cfg)
    summary = trainer.train()
    run = trainer.run_dir

    metrics = pd.read_csv(run / "metrics.csv")
    assert list(metrics.columns) == METRIC_FIELDS
    assert len(metrics) == 6 and metrics["episode"].tolist() == [1, 2, 3, 4, 5, 6]
    assert (metrics["score"] >= 0).all()
    assert metrics["epsilon"].is_monotonic_decreasing

    evals = pd.read_csv(run / "eval.csv")
    assert evals["episode"].tolist() == [3, 6]

    for name in ("latest.pt", "best.pt", "ep_3.pt", "ep_6.pt", "replay_buffer.npz"):
        assert (run / "checkpoints" / name).exists(), name
    assert (run / "config.yaml").exists()
    assert json.loads((run / "summary.json").read_text())["episodes_completed"] == 6
    assert summary["env_steps"] == int(metrics["steps"].sum())


def test_loss_is_logged_once_learning_starts(tiny_cfg):
    tiny_cfg.training.episodes = 12
    trainer = Trainer(tiny_cfg)
    trainer.train()
    metrics = pd.read_csv(trainer.run_dir / "metrics.csv")
    assert metrics["loss"].notna().any()
    assert (metrics["loss"].dropna() >= 0).all()


def test_training_is_reproducible_with_same_seed(tiny_cfg, tmp_path):
    tiny_cfg.training.episodes = 5
    runs = []
    for name in ("a", "b"):
        tiny_cfg.training.run_name = name
        trainer = Trainer(tiny_cfg)
        trainer.train()
        runs.append(pd.read_csv(trainer.run_dir / "metrics.csv")[["score", "steps", "reward"]])
    pd.testing.assert_frame_equal(runs[0], runs[1])


def test_resume_continues_episode_numbering(tiny_cfg):
    tiny_cfg.training.episodes = 4
    first = Trainer(tiny_cfg)
    first.train()
    steps_after_first = first.agent.env_steps

    cfg = load_run_config(first.run_dir)
    cfg.training.episodes = 8
    second = Trainer(cfg, run_dir=first.run_dir, resume=True)
    assert second.start_episode == 4
    assert second.agent.env_steps == steps_after_first
    assert len(second.agent.buffer) > 0                    # replay buffer restored
    second.train()

    metrics = pd.read_csv(first.run_dir / "metrics.csv")
    assert metrics["episode"].tolist() == list(range(1, 9))


def test_resume_without_checkpoint_fails(tiny_cfg):
    with pytest.raises(FileNotFoundError):
        Trainer(tiny_cfg, resume=True)


def test_refuses_to_overwrite_existing_run(tiny_cfg):
    Trainer(tiny_cfg).train()
    with pytest.raises(FileExistsError):
        Trainer(tiny_cfg)


def test_stop_hook_aborts_cleanly_and_saves(tiny_cfg):
    tiny_cfg.training.episodes = 50
    trainer = Trainer(tiny_cfg)
    seen = {"n": 0}

    def stop_after_some_steps(env, agent, live):
        seen["n"] += 1
        return seen["n"] < 120

    trainer.train(on_step=stop_after_some_steps)
    assert (trainer.run_dir / "checkpoints" / "latest.pt").exists()
    assert (trainer.run_dir / "summary.json").exists()


def test_evaluation_leaves_weights_frozen_and_is_deterministic(tiny_cfg):
    agent = DQNAgent(11, 3, tiny_cfg.agent, seed=0)
    before = {k: v.clone() for k, v in agent.online.state_dict().items()}
    first = evaluate_agent(agent, tiny_cfg, episodes=4, base_seed=500)
    second = evaluate_agent(agent, tiny_cfg, episodes=4, base_seed=500)
    after = agent.online.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert [r["score"] for r in first] == [r["score"] for r in second]
    assert agent.training                                      # training mode restored afterwards
    assert agent.updates == 0 and agent.env_steps == 0         # evaluation never trains


def test_evaluation_summary_metrics(tiny_cfg):
    agent = DQNAgent(11, 3, tiny_cfg.agent, seed=0)
    results = evaluate_agent(agent, tiny_cfg, episodes=6, base_seed=1)
    s = summarize(results)
    for key in ("mean_score", "std_score", "max_score", "mean_steps", "mean_reward", "collision_rate"):
        assert key in s
    assert s["episodes"] == 6 and 0.0 <= s["collision_rate"] <= 1.0
    assert sum(s[f"rate_{c}"] for c in ("wall", "self", "starvation", "step_limit", "win")) == pytest.approx(1.0)
    assert s["mean_score"] == pytest.approx(np.mean([r["score"] for r in results]))


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([])


def test_best_checkpoint_loads_into_a_playable_agent(tiny_cfg):
    trainer = Trainer(tiny_cfg)
    trainer.train()
    agent, payload = DQNAgent.from_checkpoint(trainer.run_dir / "checkpoints" / "best.pt")
    results = evaluate_agent(agent, tiny_cfg, episodes=2, base_seed=3)
    assert len(results) == 2 and payload["episode"] in (3, 6)


def test_flood_state_training_smoke(tiny_cfg):
    tiny_cfg.state.kind = "flood"
    tiny_cfg.training.episodes = 3
    tiny_cfg.training.run_name = "flood"
    trainer = Trainer(tiny_cfg)
    assert trainer.agent.obs_dim == 14
    trainer.train()
