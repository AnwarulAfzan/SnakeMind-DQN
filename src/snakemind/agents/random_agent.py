"""Uniform random agent: the lower bound every other agent must beat."""

from __future__ import annotations

from typing import Optional

import numpy as np

from snakemind.agents.base import BaseAgent
from snakemind.environment.game import SnakeGame


class RandomAgent(BaseAgent):
    name = "random"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, observation: np.ndarray, game: SnakeGame) -> int:
        return int(self.rng.integers(0, 3))
