"""Keyboard-controlled agent.

Humans think in absolute directions (arrow keys), the environment expects
relative actions, so this agent converts between them each tick.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from snakemind.agents.base import BaseAgent
from snakemind.environment.game import Direction, SnakeGame


class HumanAgent(BaseAgent):
    name = "human"

    def __init__(self) -> None:
        # A short queue lets fast key presses (e.g. UP then LEFT within one
        # tick) both register instead of the second overwriting the first.
        self._queue: deque[Direction] = deque(maxlen=3)

    def reset(self) -> None:
        self._queue.clear()

    def press(self, direction: Direction) -> None:
        self._queue.append(direction)

    def act(self, observation: np.ndarray, game: SnakeGame) -> int:
        current = game.direction
        while self._queue:
            desired: Optional[Direction] = self._queue.popleft()
            if desired not in (current, current.opposite()):
                return SnakeGame.absolute_to_relative(current, desired)
        return 0
