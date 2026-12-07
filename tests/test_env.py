"""Gymnasium environment: API contract, rewards, terminated vs truncated."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from snakemind.config import EnvConfig, RewardConfig
from snakemind.environment.game import Direction
from snakemind.environment.rewards import RewardFunction
from snakemind.environment.game import StepResult
from snakemind.environment.snake_env import SnakeEnv


def make(**reward_kwargs) -> SnakeEnv:
    return SnakeEnv(EnvConfig(), RewardConfig(**reward_kwargs))


def test_gymnasium_api_contract():
    check_env(make(), skip_render_check=True)


def test_spaces():
    env = make()
    assert env.observation_space.shape == (11,)
    assert env.action_space.n == 3
    assert SnakeEnv(state_kind="flood").observation_space.shape == (14,)


def test_reset_returns_valid_observation_and_info():
    env = make()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["score"] == 0 and info["length"] == 3


def test_step_returns_five_tuple():
    env = make()
    env.reset(seed=0)
    out = env.step(0)
    assert len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float) and not terminated and not truncated


def test_invalid_action_raises():
    env = make()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(3)


def test_food_reward():
    env = make()
    env.reset(seed=0)
    env.game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(6, 5))
    _, reward, terminated, _, info = env.step(0)
    assert reward == 10.0 and not terminated and info["ate_food"] and info["score"] == 1


def test_death_reward_and_terminated():
    env = make()
    env.reset(seed=0)
    env.game.set_state([(19, 5), (18, 5), (17, 5)], Direction.RIGHT, food=(3, 3))
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == -10.0 and terminated and not truncated and info["cause"] == "wall"


def test_normal_step_reward_is_zero():
    env = make()
    env.reset(seed=0)
    env.game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(15, 15))
    assert env.step(0)[1] == 0.0


def test_custom_reward_values():
    env = make(food=5.0, death=-20.0, step=-0.01)
    env.reset(seed=0)
    env.game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(15, 15))
    assert env.step(0)[1] == pytest.approx(-0.01)
    env.game.set_state([(19, 5), (18, 5), (17, 5)], Direction.RIGHT, food=(3, 3))
    assert env.step(0)[1] == -20.0


def test_starvation_truncates_without_penalty_by_default():
    env = SnakeEnv(EnvConfig(starvation_factor=2), RewardConfig())
    env.reset(seed=0)
    env.game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(0, 0))
    out = None
    for _ in range(6):                       # limit = 2 * length(3) = 6 steps
        out = env.step(0)
        if out[2] or out[3]:
            break
    _, reward, terminated, truncated, info = out
    assert truncated and not terminated and info["cause"] == "starvation"
    assert reward == 0.0


def test_starvation_terminate_mode_applies_penalty():
    env = SnakeEnv(EnvConfig(starvation_factor=2),
                   RewardConfig(starvation_mode="terminate", starvation=-7.0))
    env.reset(seed=0)
    env.game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(0, 0))
    out = None
    for _ in range(6):
        out = env.step(0)
        if out[2] or out[3]:
            break
    assert out[2] and not out[3] and out[1] == -7.0


def test_max_episode_steps_truncates():
    env = SnakeEnv(EnvConfig(max_episode_steps=3, starvation_factor=1000), RewardConfig())
    env.reset(seed=0)
    env.game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(0, 0))
    out = None
    for _ in range(3):
        out = env.step(0)
    assert out[3] and out[4]["cause"] == "step_limit"


def test_seeded_resets_are_reproducible():
    a, b = make(), make()
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    assert np.array_equal(oa, ob) and a.game.food == b.game.food
    for _ in range(5):
        assert np.array_equal(a.step(0)[0], b.step(0)[0])


def test_reset_clears_episode_state():
    env = make()
    env.reset(seed=0)
    env.step(0)
    _, info = env.reset()
    assert info["steps"] == 0 and info["episode_reward"] == 0.0 and info["score"] == 0


def test_reward_function_distance_shaping_is_antisymmetric():
    rf = RewardFunction(RewardConfig(distance_shaping=0.1))
    closer = StepResult(False, None, False, distance_before=5, distance_after=4)
    farther = StepResult(False, None, False, distance_before=4, distance_after=5)
    assert rf(closer, False) == pytest.approx(0.1)
    assert rf(farther, False) == pytest.approx(-0.1)
    assert rf(closer, False) + rf(farther, False) == pytest.approx(0.0)


def test_reward_function_death_ignores_shaping():
    rf = RewardFunction(RewardConfig(distance_shaping=0.5))
    dead = StepResult(False, "wall", False, 5, 5)
    assert rf(dead, False) == -10.0
