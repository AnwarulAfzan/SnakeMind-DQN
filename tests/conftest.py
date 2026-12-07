"""Shared fixtures. Tests run headless: no window is ever opened."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pytest

from snakemind.config import Config
from snakemind.environment.game import SnakeGame


@pytest.fixture
def game() -> SnakeGame:
    return SnakeGame(width=20, height=20, initial_length=3, seed=0)


@pytest.fixture
def tiny_cfg(tmp_path) -> Config:
    """A very small, fast config for integration tests."""
    cfg = Config()
    cfg.env.width = cfg.env.height = 10
    cfg.env.starvation_factor = 30
    cfg.agent.buffer_capacity = 2_000
    cfg.agent.learning_starts = 64
    cfg.agent.batch_size = 32
    cfg.agent.target_update_interval = 50
    cfg.agent.epsilon_decay_steps = 500
    cfg.agent.network.hidden_sizes = [16, 16]
    cfg.training.episodes = 6
    cfg.training.runs_dir = str(tmp_path / "runs")
    cfg.training.run_name = "test_run"
    cfg.training.checkpoint_interval = 3
    cfg.training.eval_interval = 3
    cfg.training.eval_episodes = 3
    cfg.training.log_interval = 0
    cfg.training.seed = 7
    cfg.evaluation.episodes = 4
    return cfg
