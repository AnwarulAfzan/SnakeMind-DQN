"""Common agent interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from snakemind.environment.game import SnakeGame


class BaseAgent(ABC):
    """Every agent maps (observation, game) -> relative action {0, 1, 2}.

    `observation` is what a learning agent sees (the encoded state vector).
    `game` gives full board access; only the hand-written baselines use it.
    That asymmetry matters when comparing results: the pathfinding agent sees
    the whole board, the DQN agent sees only 11 (or 14) features.
    """

    name: str = "agent"

    @abstractmethod
    def act(self, observation: np.ndarray, game: SnakeGame) -> int:
        ...

    def reset(self) -> None:
        """Called at the start of every episode (stateless agents ignore it)."""
