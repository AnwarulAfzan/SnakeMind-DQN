"""Reward function: turns game events into a single number.

Kept separate from the game rules so reward experiments never touch the rules.
"""

from __future__ import annotations

from snakemind.config import RewardConfig
from snakemind.environment.game import StepResult


class RewardFunction:
    def __init__(self, config: RewardConfig) -> None:
        self.config = config

    def __call__(self, result: StepResult, starved: bool) -> float:
        cfg = self.config
        if result.collision is not None:
            return cfg.death
        reward = cfg.step
        if result.ate_food:
            reward += cfg.food
        elif cfg.distance_shaping:
            # Shaping: small nudge toward the food. Its total over a round
            # trip is zero, so it cannot be "farmed" by moving back and forth.
            if result.distance_after < result.distance_before:
                reward += cfg.distance_shaping
            elif result.distance_after > result.distance_before:
                reward -= cfg.distance_shaping
        if starved and cfg.starvation_mode == "terminate":
            reward += cfg.starvation
        return float(reward)
