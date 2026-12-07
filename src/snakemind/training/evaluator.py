"""Fair, repeatable evaluation of any agent.

Rules that make comparisons fair:
  * every agent plays on the same board size, rewards and starvation limit;
  * episode i always uses seed (base_seed + i), so every agent faces the
    same initial food placement sequence;
  * evaluation seeds (default 10_000+) never overlap the training seed;
  * a DQN agent is switched to eval mode: frozen weights, greedy policy.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from snakemind.agents.base import BaseAgent
from snakemind.config import Config
from snakemind.environment.snake_env import SnakeEnv

DEATH_CAUSES = ("wall", "self", "starvation", "step_limit", "win")


def make_env(cfg: Config, render_mode: Optional[str] = None) -> SnakeEnv:
    return SnakeEnv(cfg.env, cfg.reward, cfg.state.kind, render_mode=render_mode,
                    render_config=cfg.render)


def build_agent(spec: str, cfg: Config, seed: int = 0) -> tuple[BaseAgent, Config]:
    """Create an agent from a short spec.

    spec: "random" | "rule_based" | "pathfinding" | "dqn:<path/to/checkpoint.pt>"

    Returns (agent, config_to_play_with). For DQN the state encoder must match
    what the network was trained on, so state.kind is taken from the checkpoint;
    the board size and everything else stay as in `cfg` so comparisons are fair.
    """
    import copy

    from snakemind.agents.pathfinding_agent import PathfindingAgent
    from snakemind.agents.random_agent import RandomAgent
    from snakemind.agents.rule_based_agent import RuleBasedAgent

    if spec == "random":
        return RandomAgent(seed), cfg
    if spec == "rule_based":
        return RuleBasedAgent(), cfg
    if spec == "pathfinding":
        return PathfindingAgent(), cfg
    if spec.startswith("dqn:"):
        from snakemind.agents.dqn_agent import DQNAgent    # torch is needed only for DQN

        agent, payload = DQNAgent.from_checkpoint(spec[4:], device="cpu")
        from snakemind.config import config_from_dict

        trained_cfg = config_from_dict(payload["config"])
        play_cfg = copy.deepcopy(cfg)
        play_cfg.state.kind = trained_cfg.state.kind
        return agent, play_cfg
    raise ValueError(f"Unknown agent spec {spec!r}. Use random, rule_based, pathfinding or dqn:<checkpoint>.")


def run_episode(env: SnakeEnv, agent: BaseAgent, seed: Optional[int] = None,
                on_step: Optional[Callable[[SnakeEnv], bool]] = None) -> dict[str, Any]:
    """Play one episode. `on_step` may return False to abort (e.g. window closed)."""
    obs, info = env.reset(seed=seed)
    agent.reset()
    total_reward, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        action = agent.act(obs, env.game)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if on_step is not None and on_step(env) is False:
            break
    return {
        "score": info["score"],
        "steps": info["steps"],
        "reward": total_reward,
        "length": info["length"],
        "cause": info["cause"] or "aborted",
    }


def evaluate_agent(agent: BaseAgent, cfg: Config, episodes: Optional[int] = None,
                   base_seed: Optional[int] = None,
                   epsilon: Optional[float] = None) -> list[dict[str, Any]]:
    episodes = episodes if episodes is not None else cfg.evaluation.episodes
    base_seed = base_seed if base_seed is not None else cfg.evaluation.seed
    was_training = getattr(agent, "training", None)
    if hasattr(agent, "eval_mode"):
        agent.eval_mode(cfg.evaluation.epsilon if epsilon is None else epsilon)
    env = make_env(cfg)
    try:
        results = []
        for i in range(episodes):
            row = run_episode(env, agent, seed=base_seed + i)
            row["episode"] = i
            row["seed"] = base_seed + i
            results.append(row)
        return results
    finally:
        env.close()
        if was_training and hasattr(agent, "train_mode"):
            agent.train_mode()


def summarize(results: list[dict[str, Any]]) -> dict[str, float]:
    if not results:
        raise ValueError("No evaluation results to summarize.")
    scores = np.array([r["score"] for r in results], dtype=float)
    steps = np.array([r["steps"] for r in results], dtype=float)
    rewards = np.array([r["reward"] for r in results], dtype=float)
    causes = [r["cause"] for r in results]
    n = len(results)
    summary: dict[str, float] = {
        "episodes": n,
        "mean_score": float(scores.mean()),
        "std_score": float(scores.std(ddof=1)) if n > 1 else 0.0,
        "median_score": float(np.median(scores)),
        "min_score": float(scores.min()),
        "max_score": float(scores.max()),
        "mean_steps": float(steps.mean()),
        "mean_reward": float(rewards.mean()),
        "collision_rate": sum(c in ("wall", "self") for c in causes) / n,
    }
    for cause in DEATH_CAUSES:
        summary[f"rate_{cause}"] = causes.count(cause) / n
    return summary
