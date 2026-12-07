"""Deep Q-Network agent, implemented from scratch with PyTorch.

Core ideas (see docs/THEORY.md for the full derivation):

  * Online network  Q(s, a; θ)   — chooses actions and is trained.
  * Target network  Q(s, a; θ⁻)  — a frozen copy used to compute targets;
                                   copied from θ every `target_update_interval` steps.
  * Target (standard DQN):
        y = r + γ · (1 − done) · max_a' Q_target(s', a')
  * Target (Double DQN):
        a* = argmax_a' Q_online(s', a')
        y  = r + γ · (1 − done) · Q_target(s', a*)
  * Loss: Huber(Q_online(s, a), y), minimised with Adam.
  * Exploration: ε-greedy with ε decaying from epsilon_start to epsilon_end.

`done` is the TERMINATED flag: if the episode was only truncated (time limit),
the next state still has a future, so we keep bootstrapping from it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch import nn

from snakemind.agents.base import BaseAgent
from snakemind.config import AgentConfig, Config
from snakemind.environment.game import SnakeGame
from snakemind.models.dqn import QNetwork
from snakemind.training.checkpoint import load_checkpoint, save_checkpoint
from snakemind.training.replay_buffer import ReplayBuffer


def compute_td_targets(rewards: torch.Tensor, next_obs: torch.Tensor, dones: torch.Tensor,
                       gamma: float, target_net: nn.Module,
                       online_net: Optional[nn.Module] = None) -> torch.Tensor:
    """Bellman targets for a batch. Pass `online_net` to get Double-DQN targets."""
    with torch.no_grad():
        next_q_target = target_net(next_obs)
        if online_net is None:
            next_values = next_q_target.max(dim=1).values
        else:
            best_actions = online_net(next_obs).argmax(dim=1, keepdim=True)
            next_values = next_q_target.gather(1, best_actions).squeeze(1)
        return rewards + gamma * (1.0 - dones) * next_values


class EpsilonSchedule:
    def __init__(self, cfg: AgentConfig) -> None:
        self.start, self.end = cfg.epsilon_start, cfg.epsilon_end
        self.kind = cfg.epsilon_decay
        self.decay_steps = max(1, cfg.epsilon_decay_steps)
        self.rate = cfg.epsilon_decay_rate

    def value(self, step: int) -> float:
        if self.kind == "linear":
            fraction = min(1.0, step / self.decay_steps)
            return self.start + fraction * (self.end - self.start)
        return max(self.end, self.start * (self.rate ** step))


class DQNAgent(BaseAgent):
    name = "dqn"

    def __init__(self, obs_dim: int, n_actions: int, cfg: AgentConfig,
                 device: torch.device | str = "cpu", seed: int = 0) -> None:
        self.cfg = cfg
        self.obs_dim, self.n_actions = obs_dim, n_actions
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        net_cfg = cfg.network
        self.online = QNetwork(obs_dim, n_actions, net_cfg.hidden_sizes, net_cfg.activation).to(self.device)
        self.target = QNetwork(obs_dim, n_actions, net_cfg.hidden_sizes, net_cfg.activation).to(self.device)
        self.update_target()
        self.target.eval()   # the target net is never trained directly

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.loss_fn = nn.SmoothL1Loss()     # Huber loss
        self.buffer = ReplayBuffer(cfg.buffer_capacity, obs_dim)
        self.epsilon_schedule = EpsilonSchedule(cfg)

        self.env_steps = 0        # transitions seen (drives ε and target updates)
        self.updates = 0          # gradient steps taken
        self.training = True      # False -> greedy / evaluation policy
        self.eval_epsilon = 0.0

    # ------------------------------------------------------------ acting
    @property
    def epsilon(self) -> float:
        return self.epsilon_schedule.value(self.env_steps) if self.training else self.eval_epsilon

    def train_mode(self) -> None:
        self.training = True
        self.online.train()

    def eval_mode(self, epsilon: float = 0.0) -> None:
        """Freeze behaviour for evaluation: no exploration (unless epsilon>0), no learning."""
        self.training = False
        self.eval_epsilon = epsilon
        self.online.eval()

    def q_values(self, observation: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.online(obs).squeeze(0).cpu().numpy()

    def select_action(self, observation: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))      # explore
        return int(np.argmax(self.q_values(observation)))         # exploit

    def act(self, observation: np.ndarray, game: SnakeGame) -> int:
        return self.select_action(observation)

    # ---------------------------------------------------------- learning
    def remember(self, obs: np.ndarray, action: int, reward: float,
                 next_obs: np.ndarray, terminated: bool) -> None:
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.env_steps += 1
        if self.env_steps % self.cfg.target_update_interval == 0:
            self.update_target()

    def ready_to_learn(self) -> bool:
        return (len(self.buffer) >= max(self.cfg.batch_size, self.cfg.learning_starts)
                and self.env_steps % self.cfg.train_frequency == 0)

    def learn(self) -> Optional[float]:
        """One gradient step on a random mini-batch. Returns the loss (or None)."""
        if not self.training or not self.ready_to_learn():
            return None
        batch = self.buffer.sample(self.cfg.batch_size, self.rng)
        to_t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=self.device)  # noqa: E731
        obs, next_obs = to_t(batch["obs"]), to_t(batch["next_obs"])
        actions = to_t(batch["actions"], torch.int64).unsqueeze(1)
        rewards, dones = to_t(batch["rewards"]), to_t(batch["dones"])

        # Q(s, a) for the actions actually taken
        q_taken = self.online(obs).gather(1, actions).squeeze(1)
        targets = compute_td_targets(rewards, next_obs, dones, self.cfg.gamma, self.target,
                                     self.online if self.cfg.double_dqn else None)
        loss = self.loss_fn(q_taken, targets)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()                       # backpropagation
        if self.cfg.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip_norm)
        self.optimizer.step()                 # gradient descent (Adam)
        self.updates += 1
        return float(loss.item())

    def update_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    # -------------------------------------------------------- persistence
    def state_dict(self) -> dict[str, Any]:
        return {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "env_steps": self.env_steps,
            "updates": self.updates,
            "rng_state": self.rng.bit_generator.state,
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
        }

    def load_state_dict(self, state: dict[str, Any], load_optimizer: bool = True) -> None:
        if state["obs_dim"] != self.obs_dim or state["n_actions"] != self.n_actions:
            raise ValueError(
                f"Checkpoint expects obs_dim={state['obs_dim']}, n_actions={state['n_actions']} "
                f"but agent has obs_dim={self.obs_dim}, n_actions={self.n_actions}. "
                "Did you load a model trained with a different state.kind?")
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state.get("target", state["online"]))
        if load_optimizer and "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        self.env_steps = int(state.get("env_steps", 0))
        self.updates = int(state.get("updates", 0))
        if "rng_state" in state:
            self.rng.bit_generator.state = state["rng_state"]

    def save(self, path: str | Path, extra: Optional[dict[str, Any]] = None) -> Path:
        payload = {"agent": self.state_dict(), **(extra or {})}
        return save_checkpoint(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: torch.device | str = "cpu",
                        config: Optional[Config] = None) -> tuple["DQNAgent", dict[str, Any]]:
        """Rebuild an agent (architecture from the checkpoint's saved config)."""
        from snakemind.config import config_from_dict

        payload = load_checkpoint(path, map_location=device)
        if config is None:
            if "config" not in payload:
                raise ValueError("Checkpoint has no embedded config; pass config explicitly.")
            config = config_from_dict(payload["config"])
        state = payload["agent"]
        agent = cls(state["obs_dim"], state["n_actions"], config.agent, device=device)
        agent.load_state_dict(state)
        return agent, payload
