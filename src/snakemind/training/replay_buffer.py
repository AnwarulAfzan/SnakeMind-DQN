"""Experience replay buffer.

A fixed-size circular buffer of transitions (s, a, r, s', done) stored in
preallocated NumPy arrays. When full, the oldest transition is overwritten.

Why replay? Consecutive game steps are strongly correlated (step t and t+1
look almost the same). Training on random mini-batches drawn from many past
episodes breaks that correlation and lets each experience be reused many
times, which makes learning far more stable and data-efficient.

Memory: capacity * (2*obs_dim*4 + 8 + 4 + 4) bytes
        = 100_000 * (88 + 16) bytes ~ 10 MB for the 11-feature state.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int) -> None:
        if capacity <= 0 or obs_dim <= 0:
            raise ValueError("capacity and obs_dim must be positive.")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.position = 0     # index where the next transition is written
        self.size = 0         # number of valid transitions stored

    def __len__(self) -> int:
        return self.size

    def add(self, obs: np.ndarray, action: int, reward: float,
            next_obs: np.ndarray, done: bool) -> None:
        """Store one transition. `done` must be the TERMINATED flag, not truncated."""
        i = self.position
        self.observations[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_observations[i] = next_obs
        self.dones[i] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        if batch_size > self.size:
            raise ValueError(f"Cannot sample {batch_size} transitions from a buffer of {self.size}.")
        idx = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.observations[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_observations[idx],
            "dones": self.dones[idx],
        }

    # --------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        n = self.size
        np.savez_compressed(
            path, observations=self.observations[:n], next_observations=self.next_observations[:n],
            actions=self.actions[:n], rewards=self.rewards[:n], dones=self.dones[:n],
            position=self.position, capacity=self.capacity)

    def load(self, path: str | Path) -> None:
        data = np.load(path)
        n = int(data["actions"].shape[0])
        if data["observations"].shape[1] != self.obs_dim:
            raise ValueError("Saved buffer has a different observation size.")
        n = min(n, self.capacity)
        self.observations[:n] = data["observations"][:n]
        self.next_observations[:n] = data["next_observations"][:n]
        self.actions[:n] = data["actions"][:n]
        self.rewards[:n] = data["rewards"][:n]
        self.dones[:n] = data["dones"][:n]
        self.size = n
        self.position = int(data["position"]) % self.capacity if n == self.capacity else n
