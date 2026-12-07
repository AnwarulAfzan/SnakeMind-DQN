"""Training loop: environment <-> DQN agent <-> replay buffer <-> logging.

Run folder layout (everything an experiment needs lives in one place):

    runs/<run_name>/
        config.yaml          exact config used (reproducibility)
        metrics.csv          one row per training episode
        eval.csv             one row per periodic evaluation
        summary.json         written when training finishes
        checkpoints/
            latest.pt        most recent state (used for resume)
            best.pt          best periodic-evaluation mean score so far
            ep_<N>.pt        periodic snapshots
            replay_buffer.npz  (optional) needed for an exact resume
"""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

from snakemind.agents.dqn_agent import DQNAgent
from snakemind.config import Config, config_from_dict, save_config
from snakemind.training.checkpoint import load_checkpoint
from snakemind.training.evaluator import evaluate_agent, make_env, summarize
from snakemind.utils.logger import CSVLogger, TensorBoardLogger, get_console_logger
from snakemind.utils.seeding import resolve_device, set_global_seed

METRIC_FIELDS = ["episode", "env_steps", "score", "reward", "steps", "length", "cause",
                 "loss", "epsilon", "moving_avg_score", "elapsed_sec", "updates"]
EVAL_FIELDS = ["episode", "env_steps", "mean_score", "std_score", "median_score", "max_score",
               "mean_steps", "mean_reward", "collision_rate", "rate_wall", "rate_self",
               "rate_starvation", "elapsed_sec"]

StepHook = Callable[[Any, DQNAgent, dict[str, Any]], bool]     # return False to stop
EpisodeHook = Callable[[dict[str, Any]], None]


def make_run_dir(cfg: Config) -> Path:
    name = cfg.training.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    return Path(cfg.training.runs_dir) / name


class Trainer:
    def __init__(self, cfg: Config, run_dir: Optional[str | Path] = None,
                 resume: bool = False, render: bool = False) -> None:
        cfg.validate()
        self.cfg = cfg
        self.log = get_console_logger()
        self.run_dir = Path(run_dir) if run_dir else make_run_dir(cfg)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.render = render

        torch.set_num_threads(max(1, cfg.training.torch_threads))
        self.device = resolve_device(cfg.training.device)
        set_global_seed(cfg.training.seed)

        self.env = make_env(cfg, render_mode="human" if render else None)
        obs_dim = self.env.observation_space.shape[0]
        n_actions = int(self.env.action_space.n)
        self.agent = DQNAgent(obs_dim, n_actions, cfg.agent, device=self.device,
                              seed=cfg.training.seed)

        self.start_episode = 0
        self.elapsed_before = 0.0          # training seconds from earlier sessions
        self.best_eval_score = -float("inf")
        self.recent_scores: deque[int] = deque(maxlen=cfg.training.moving_average_window)

        if resume:
            self._resume()
        else:
            if (self.run_dir / "metrics.csv").exists():
                raise FileExistsError(
                    f"{self.run_dir} already contains a run. Use resume or choose another run_name.")
            self.run_dir.mkdir(parents=True, exist_ok=True)
            save_config(cfg, self.run_dir / "config.yaml")

        self.metrics = CSVLogger(self.run_dir / "metrics.csv", METRIC_FIELDS)
        self.eval_log = CSVLogger(self.run_dir / "eval.csv", EVAL_FIELDS)
        self.tb = TensorBoardLogger(self.run_dir / "tensorboard", cfg.training.tensorboard)

    # --------------------------------------------------------------- resume
    def _resume(self) -> None:
        latest = self.ckpt_dir / "latest.pt"
        if not latest.exists():
            raise FileNotFoundError(f"Cannot resume: {latest} does not exist.")
        payload = load_checkpoint(latest, map_location=self.device)
        self.agent.load_state_dict(payload["agent"])
        self.start_episode = int(payload["episode"])
        self.elapsed_before = float(payload.get("elapsed_sec", 0.0))
        self.best_eval_score = float(payload.get("best_eval_score", -float("inf")))
        self.recent_scores.extend(payload.get("recent_scores", []))
        buffer_path = self.ckpt_dir / "replay_buffer.npz"
        if buffer_path.exists():
            self.agent.buffer.load(buffer_path)
            self.log.info(f"Resumed at episode {self.start_episode} "
                          f"(buffer: {len(self.agent.buffer)} transitions).")
        else:
            self.log.info(f"Resumed at episode {self.start_episode} with an EMPTY replay buffer "
                          "(no replay_buffer.npz found); the first updates will wait for new data.")
        # Re-seed so the continued run is deterministic given (seed, episode).
        set_global_seed(self.cfg.training.seed + self.start_episode)

    # ------------------------------------------------------------ checkpoints
    def _extra(self, episode: int, elapsed: float) -> dict[str, Any]:
        return {"config": self.cfg.to_dict(), "episode": episode, "elapsed_sec": elapsed,
                "best_eval_score": self.best_eval_score,
                "recent_scores": list(self.recent_scores)}

    def save_checkpoint(self, episode: int, elapsed: float, snapshot: bool = False) -> None:
        extra = self._extra(episode, elapsed)
        self.agent.save(self.ckpt_dir / "latest.pt", extra)
        if snapshot:
            self.agent.save(self.ckpt_dir / f"ep_{episode}.pt", extra)
        if self.cfg.training.save_replay_buffer:
            self.agent.buffer.save(self.ckpt_dir / "replay_buffer.npz")

    # ------------------------------------------------------------- evaluation
    def run_evaluation(self, episode: int, elapsed: float) -> dict[str, float]:
        results = evaluate_agent(self.agent, self.cfg, episodes=self.cfg.training.eval_episodes)
        summary = summarize(results)
        self.eval_log.log({"episode": episode, "env_steps": self.agent.env_steps,
                           "elapsed_sec": round(elapsed, 2), **summary})
        if summary["mean_score"] > self.best_eval_score:
            self.best_eval_score = summary["mean_score"]
            self.agent.save(self.ckpt_dir / "best.pt", self._extra(episode, elapsed))
        self.tb.log_scalars({"eval/mean_score": summary["mean_score"],
                             "eval/collision_rate": summary["collision_rate"]}, episode)
        return summary

    # ------------------------------------------------------------------ train
    def train(self, on_step: Optional[StepHook] = None,
              on_episode: Optional[EpisodeHook] = None) -> dict[str, Any]:
        cfg, agent, env = self.cfg, self.agent, self.env
        t_cfg = cfg.training
        session_start = time.perf_counter()
        elapsed = lambda: self.elapsed_before + (time.perf_counter() - session_start)  # noqa: E731
        episode = self.start_episode
        stopped_early = False
        agent.train_mode()
        self.log.info(f"Training '{self.run_dir.name}' on {self.device} | "
                      f"episodes {episode + 1}..{t_cfg.episodes} | "
                      f"net {agent.online.num_parameters():,} params")
        best_score = 0

        try:
            while episode < t_cfg.episodes and not stopped_early:
                # Seed only the first episode of a session; later resets continue
                # the same random stream (so episodes differ but runs repeat).
                obs, info = env.reset(seed=(t_cfg.seed + episode) if episode == self.start_episode else None)
                done, total_reward, losses = False, 0.0, []
                while not done:
                    action = agent.select_action(obs)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    # Only `terminated` zeroes the future; a truncated episode keeps bootstrapping.
                    agent.remember(obs, action, reward, next_obs, terminated)
                    loss = agent.learn()
                    if loss is not None:
                        losses.append(loss)
                    total_reward += reward
                    obs = next_obs
                    done = terminated or truncated
                    if on_step is not None:
                        live = {"episode": episode + 1, "score": info["score"], "reward": total_reward,
                                "epsilon": agent.epsilon, "best": best_score,
                                "avg": float(np.mean(self.recent_scores)) if self.recent_scores else 0.0,
                                "loss": float(np.mean(losses)) if losses else float("nan")}
                        if on_step(env, agent, live) is False:
                            stopped_early, done = True, True
                if stopped_early and not (terminated or truncated):
                    break      # aborted mid-episode: do not log a partial episode

                episode += 1
                score = info["score"]
                best_score = max(best_score, score)
                self.recent_scores.append(score)
                row = {
                    "episode": episode, "env_steps": agent.env_steps, "score": score,
                    "reward": round(total_reward, 4), "steps": info["steps"], "length": info["length"],
                    "cause": info["cause"], "loss": round(float(np.mean(losses)), 6) if losses else "",
                    "epsilon": round(agent.epsilon, 5),
                    "moving_avg_score": round(float(np.mean(self.recent_scores)), 3),
                    "elapsed_sec": round(elapsed(), 2), "updates": agent.updates,
                }
                self.metrics.log(row)
                self.tb.log_scalars({"train/score": score, "train/reward": total_reward,
                                     "train/epsilon": agent.epsilon,
                                     "train/loss": float(np.mean(losses)) if losses else float("nan"),
                                     "train/moving_avg_score": row["moving_avg_score"]}, episode)
                if on_episode is not None:
                    on_episode(row)
                if t_cfg.log_interval and episode % t_cfg.log_interval == 0:
                    self.log.info(f"ep {episode:>6} | score {score:>3} | avg{t_cfg.moving_average_window} "
                                  f"{row['moving_avg_score']:>6.2f} | best {best_score:>3} | "
                                  f"eps {agent.epsilon:.3f} | loss {row['loss'] or 'n/a'} | "
                                  f"{row['elapsed_sec']:.0f}s")
                if t_cfg.eval_interval and episode % t_cfg.eval_interval == 0:
                    ev = self.run_evaluation(episode, elapsed())
                    self.log.info(f"   eval@{episode}: mean {ev['mean_score']:.2f} +/- {ev['std_score']:.2f} "
                                  f"| max {ev['max_score']:.0f} | collisions {ev['collision_rate']:.0%}")
                if t_cfg.checkpoint_interval and episode % t_cfg.checkpoint_interval == 0:
                    self.save_checkpoint(episode, elapsed(), snapshot=True)
        except KeyboardInterrupt:
            self.log.info("Interrupted by user; saving a checkpoint so you can resume.")
        finally:
            total = elapsed()
            self.save_checkpoint(episode, total)
            summary = {
                "run": self.run_dir.name, "episodes_completed": episode,
                "env_steps": agent.env_steps, "gradient_updates": agent.updates,
                "training_time_sec": round(total, 2), "best_train_score": best_score,
                "final_moving_avg_score": float(np.mean(self.recent_scores)) if self.recent_scores else 0.0,
                "best_eval_mean_score": None if self.best_eval_score == -float("inf") else self.best_eval_score,
                "device": str(self.device), "seed": t_cfg.seed,
            }
            (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            self.close()
        return summary

    def close(self) -> None:
        self.metrics.close()
        self.eval_log.close()
        self.tb.close()
        self.env.close()


def load_run_config(run_dir: str | Path) -> Config:
    """Read the config.yaml saved inside a run folder."""
    import yaml

    path = Path(run_dir) / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No config.yaml in {run_dir}; is it a run folder?")
    return config_from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))
