"""Typed configuration loaded from YAML.

Every tunable number in the project lives here (or in configs/*.yaml), so an
experiment is fully described by one config file plus a seed.

Usage:
    cfg = load_config("configs/default.yaml", overrides=["agent.lr=0.0005"])
"""

from __future__ import annotations

import ast
import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


@dataclass
class EnvConfig:
    width: int = 20                     # grid cells horizontally
    height: int = 20                    # grid cells vertically
    initial_length: int = 3
    # Starvation limit: episode stops after
    #   starvation_factor * len(snake)  steps without eating.
    # Prevents an agent from looping forever.
    starvation_factor: int = 100
    max_episode_steps: int = 0          # 0 = unlimited (starvation limit still applies)


@dataclass
class RewardConfig:
    food: float = 10.0
    death: float = -10.0
    step: float = 0.0
    # What happens when the starvation limit is hit:
    #   "truncate"  -> truncated=True, no penalty (agent was alive, future not zero)
    #   "terminate" -> terminated=True, `starvation` penalty applied
    starvation_mode: str = "truncate"
    starvation: float = -10.0
    # Optional potential-style distance shaping (0 disables it):
    #   +distance_shaping if the head moved closer to food, -distance_shaping if farther.
    distance_shaping: float = 0.0


@dataclass
class StateConfig:
    # "basic"  -> the classic 11 features
    # "flood"  -> 11 features + 3 flood-fill free-space features (14 total)
    kind: str = "basic"


@dataclass
class NetworkConfig:
    hidden_sizes: list[int] = field(default_factory=lambda: [128, 128])
    activation: str = "relu"


@dataclass
class AgentConfig:
    lr: float = 0.001
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 100_000
    learning_starts: int = 1_000        # env steps collected before the first update
    train_frequency: int = 1            # gradient update every N env steps
    target_update_interval: int = 1_000 # hard copy online -> target every N env steps
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: str = "linear"       # "linear" or "exponential"
    epsilon_decay_steps: int = 50_000   # linear: steps from start to end
    epsilon_decay_rate: float = 0.9999  # exponential: eps *= rate each step
    double_dqn: bool = False
    grad_clip_norm: float = 10.0        # 0 disables clipping
    network: NetworkConfig = field(default_factory=NetworkConfig)


@dataclass
class TrainingConfig:
    episodes: int = 1_000
    seed: int = 42
    device: str = "cpu"                 # "cpu", "cuda" or "auto"
    torch_threads: int = 1              # small MLPs are fastest single-threaded
    runs_dir: str = "runs"
    run_name: str = ""                  # empty -> timestamped name
    checkpoint_interval: int = 100      # episodes
    eval_interval: int = 100            # episodes (0 disables periodic eval)
    eval_episodes: int = 20
    log_interval: int = 10              # console print every N episodes
    moving_average_window: int = 100
    save_replay_buffer: bool = True     # needed for an exact resume
    tensorboard: bool = False


@dataclass
class EvaluationConfig:
    episodes: int = 100
    seed: int = 10_000                  # disjoint from training seeds
    epsilon: float = 0.0                # 0 = purely greedy evaluation policy


@dataclass
class RenderConfig:
    cell_size: int = 24
    fps: int = 15
    panel_width: int = 260


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    state: StateConfig = field(default_factory=StateConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        """Raise ValueError on settings that would silently break training."""
        if self.env.width < 5 or self.env.height < 5:
            raise ValueError("Grid must be at least 5x5.")
        if self.env.initial_length < 1 or self.env.initial_length > self.env.width // 2:
            raise ValueError("initial_length must be >= 1 and fit in half the grid width.")
        if not 0.0 <= self.agent.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        if self.agent.batch_size > self.agent.buffer_capacity:
            raise ValueError("batch_size cannot exceed buffer_capacity.")
        if self.agent.epsilon_decay not in {"linear", "exponential"}:
            raise ValueError("epsilon_decay must be 'linear' or 'exponential'.")
        if self.reward.starvation_mode not in {"truncate", "terminate"}:
            raise ValueError("starvation_mode must be 'truncate' or 'terminate'.")
        if self.state.kind not in {"basic", "flood"}:
            raise ValueError("state.kind must be 'basic' or 'flood'.")
        if self.training.device not in {"cpu", "cuda", "auto"}:
            raise ValueError("device must be 'cpu', 'cuda' or 'auto'.")
        if not self.agent.network.hidden_sizes:
            raise ValueError("network.hidden_sizes must contain at least one layer.")


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Recursively build a dataclass from a dict, rejecting unknown keys."""
    if data is None:
        return cls()
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    defaults = cls()
    for name, value in data.items():
        default_value = getattr(defaults, name)
        if is_dataclass(default_value):
            kwargs[name] = _from_dict(type(default_value), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _parse_value(raw: str) -> Any:
    """Turn a CLI string into int/float/bool/list where possible."""
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def apply_overrides(data: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply dotted overrides such as 'agent.lr=0.0005' to a nested dict."""
    result = copy.deepcopy(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw_value = item.split("=", 1)
        parts = key.strip().split(".")
        node = result
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot override inside non-section key: {key}")
        node[parts[-1]] = _parse_value(raw_value.strip())
    return result


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def config_from_dict(data: dict[str, Any]) -> Config:
    cfg = _from_dict(Config, data or {})
    cfg.validate()
    return cfg


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Config:
    """Load a YAML config (or defaults when path is None) and apply overrides."""
    data: dict[str, Any] = {}
    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    data = apply_overrides(data, overrides)
    return config_from_dict(data)


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg.to_dict(), handle, sort_keys=False)
