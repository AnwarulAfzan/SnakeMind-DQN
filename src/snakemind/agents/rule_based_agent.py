"""Greedy rule-based agent (no learning).

Rules, in priority order:
  1. Never take an action that dies on the very next step (if any safe action exists).
  2. Among safe actions, choose the one that brings the head closest to the food
     (Manhattan distance).
  3. Break ties by preferring 'straight', then 'right', then 'left'.

It has no look-ahead, so it walks into dead ends formed by its own body.
That weakness is exactly the one the 11-feature DQN shares, which makes this
a fair "same information, hand-written policy" baseline.
"""

from __future__ import annotations

import numpy as np

from snakemind.agents.base import BaseAgent
from snakemind.environment.game import SnakeGame


class RuleBasedAgent(BaseAgent):
    name = "rule_based"

    def act(self, observation: np.ndarray, game: SnakeGame) -> int:
        best_action, best_key = 0, None
        for action in (0, 1, 2):
            direction = SnakeGame.relative_to_absolute(game.direction, action)
            if game.would_collide(direction):
                continue
            new_head = game.next_head(direction)
            distance = game.manhattan(new_head, game.food) if game.food else 0
            key = (distance, action)
            if best_key is None or key < best_key:
                best_action, best_key = action, key
        return best_action     # all actions unsafe -> go straight (game is lost anyway)
