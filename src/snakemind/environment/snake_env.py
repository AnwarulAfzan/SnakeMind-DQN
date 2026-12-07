"""Gymnasium wrapper around the pure SnakeGame.

    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)

terminated: the game genuinely ended (collision, board full, or starvation
            when starvation_mode == "terminate"). The future is worth 0.
truncated:  we cut the episode off artificially (starvation limit in
            "truncate" mode, or max_episode_steps). The future is NOT 0.
"""

from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from snakemind.config import EnvConfig, RenderConfig, RewardConfig
from snakemind.environment.game import SnakeGame
from snakemind.environment.rewards import RewardFunction
from snakemind.environment.state import get_state_encoder

ACTION_NAMES = ("straight", "right", "left")


class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(self, env_config: Optional[EnvConfig] = None,
                 reward_config: Optional[RewardConfig] = None,
                 state_kind: str = "basic",
                 render_mode: Optional[str] = None,
                 render_config: Optional[RenderConfig] = None) -> None:
        super().__init__()
        self.env_config = env_config or EnvConfig()
        self.reward_fn = RewardFunction(reward_config or RewardConfig())
        self.encode_state, obs_dim = get_state_encoder(state_kind)
        self.state_kind = state_kind

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.render_config = render_config or RenderConfig()
        self._renderer = None          # created lazily so headless runs never import pygame
        self.hud: dict[str, Any] = {}  # extra lines shown in the side panel
        # True: reset()/step() draw automatically in "human" mode. Set False when
        # a caller (play.py) wants to update the HUD and call render() itself.
        self.auto_render = True

        self.game = SnakeGame(self.env_config.width, self.env_config.height,
                              self.env_config.initial_length)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self.episode_reward = 0.0

    # ------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict[str, Any]] = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            # Seeding only the first reset makes the WHOLE sequence of episodes
            # reproducible: later resets continue the same random stream.
            self.game.seed(seed)
        self.game.reset()
        self.episode_reward = 0.0
        if self.render_mode == "human" and self.auto_render:
            self.render()
        return self.encode_state(self.game), self._info(cause=None)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(int(action)):
            raise ValueError(f"Invalid action {action!r}; expected 0, 1 or 2.")
        direction = SnakeGame.relative_to_absolute(self.game.direction, int(action))
        result = self.game.step(direction)

        starved = (not result.game_over and
                   self.game.steps_since_food >= self.starvation_limit)
        reward = self.reward_fn(result, starved)
        self.episode_reward += reward

        terminated = result.game_over
        truncated = False
        cause = result.collision or ("win" if result.won else None)
        if starved:
            cause = "starvation"
            if self.reward_fn.config.starvation_mode == "terminate":
                terminated = True
            else:
                truncated = True
        cap = self.env_config.max_episode_steps
        if not terminated and not truncated and cap and self.game.steps >= cap:
            truncated, cause = True, "step_limit"
        if terminated or truncated:
            self.game.game_over = True

        if self.render_mode == "human" and self.auto_render:
            self.render()
        obs = self.encode_state(self.game)
        return obs, reward, terminated, truncated, self._info(cause, ate_food=result.ate_food)

    @property
    def starvation_limit(self) -> int:
        return self.env_config.starvation_factor * self.game.length

    def _info(self, cause: Optional[str], ate_food: bool = False) -> dict[str, Any]:
        return {
            "score": self.game.score,
            "length": self.game.length,
            "steps": self.game.steps,
            "ate_food": ate_food,
            "cause": cause,
            "episode_reward": self.episode_reward,
        }

    # ------------------------------------------------------------ rendering
    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from snakemind.environment.renderer import PygameRenderer
            self._renderer = PygameRenderer(self.game.width, self.game.height,
                                            self.render_config,
                                            headless=self.render_mode == "rgb_array")
        return self._renderer.draw(self.game, self.hud,
                                   return_array=self.render_mode == "rgb_array")

    @property
    def renderer(self):
        return self._renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
