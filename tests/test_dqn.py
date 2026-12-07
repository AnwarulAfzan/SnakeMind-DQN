"""DQN maths: targets, epsilon schedule, learning step, target sync, persistence."""

import copy

import numpy as np
import pytest
import torch
from torch import nn

from snakemind.agents.dqn_agent import DQNAgent, EpsilonSchedule, compute_td_targets
from snakemind.config import AgentConfig


class FixedQ(nn.Module):
    """A 'network' that ignores its input and returns fixed Q-values."""

    def __init__(self, q: list[list[float]]) -> None:
        super().__init__()
        self.q = torch.tensor(q, dtype=torch.float32)

    def forward(self, x):
        return self.q.expand(x.shape[0], -1)


def small_cfg(**kw) -> AgentConfig:
    cfg = AgentConfig(learning_starts=8, batch_size=8, buffer_capacity=200,
                      target_update_interval=20, epsilon_decay_steps=100)
    cfg.network.hidden_sizes = [16, 16]
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


# ------------------------------------------------------------ target maths
def test_td_target_bootstraps_from_max_of_target_net():
    target = FixedQ([[1.0, 5.0, 3.0]])
    y = compute_td_targets(torch.tensor([2.0]), torch.zeros(1, 4), torch.tensor([0.0]), 0.9, target)
    assert y.item() == pytest.approx(2.0 + 0.9 * 5.0)


def test_td_target_for_terminal_state_is_only_the_reward():
    target = FixedQ([[100.0, 100.0, 100.0]])
    y = compute_td_targets(torch.tensor([-10.0]), torch.zeros(1, 4), torch.tensor([1.0]), 0.99, target)
    assert y.item() == pytest.approx(-10.0)


def test_td_target_batch_mixes_terminal_and_non_terminal():
    target = FixedQ([[0.0, 4.0, 0.0]])
    y = compute_td_targets(torch.tensor([1.0, 1.0]), torch.zeros(2, 4),
                           torch.tensor([0.0, 1.0]), 0.5, target)
    assert y.tolist() == pytest.approx([1.0 + 0.5 * 4.0, 1.0])


def test_double_dqn_uses_online_net_to_choose_action():
    online = FixedQ([[0.0, 0.0, 9.0]])      # online prefers action 2
    target = FixedQ([[1.0, 8.0, 2.0]])      # target's own max would be action 1 (8.0)
    args = (torch.tensor([0.0]), torch.zeros(1, 4), torch.tensor([0.0]), 1.0, target)
    assert compute_td_targets(*args).item() == pytest.approx(8.0)                 # standard
    assert compute_td_targets(*args, online_net=online).item() == pytest.approx(2.0)   # double


def test_targets_carry_no_gradient():
    net = nn.Linear(4, 3)
    y = compute_td_targets(torch.zeros(2), torch.randn(2, 4), torch.zeros(2), 0.9, net)
    assert not y.requires_grad


# ------------------------------------------------------- epsilon schedule
def test_linear_epsilon_schedule():
    sched = EpsilonSchedule(AgentConfig(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=100))
    assert sched.value(0) == pytest.approx(1.0)
    assert sched.value(50) == pytest.approx(0.55)
    assert sched.value(100) == pytest.approx(0.1)
    assert sched.value(10_000) == pytest.approx(0.1)


def test_exponential_epsilon_schedule_has_floor():
    sched = EpsilonSchedule(AgentConfig(epsilon_decay="exponential", epsilon_decay_rate=0.9,
                                        epsilon_start=1.0, epsilon_end=0.05))
    assert sched.value(0) == 1.0
    assert sched.value(1) == pytest.approx(0.9)
    assert sched.value(1000) == pytest.approx(0.05)


# ------------------------------------------------------------------ agent
def test_greedy_action_is_argmax_of_q():
    agent = DQNAgent(4, 3, small_cfg(), seed=0)
    agent.eval_mode(0.0)
    obs = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    assert agent.select_action(obs) == int(np.argmax(agent.q_values(obs)))


def test_epsilon_one_explores_all_actions():
    agent = DQNAgent(4, 3, small_cfg(), seed=0)
    agent.eval_mode(1.0)
    obs = np.zeros(4, dtype=np.float32)
    assert {agent.select_action(obs) for _ in range(100)} == {0, 1, 2}


def test_eval_mode_epsilon_is_fixed_not_scheduled():
    agent = DQNAgent(4, 3, small_cfg(), seed=0)
    agent.env_steps = 0
    assert agent.epsilon == pytest.approx(1.0)
    agent.eval_mode(0.0)
    assert agent.epsilon == 0.0


def fill_agent(agent: DQNAgent, n: int, reward: float = 1.0, done: bool = True) -> None:
    rng = np.random.default_rng(0)
    for _ in range(n):
        s = rng.random(agent.obs_dim).astype(np.float32)
        agent.remember(s, int(rng.integers(0, 3)), reward, s, done)


def test_no_learning_before_enough_data():
    agent = DQNAgent(4, 3, small_cfg(), seed=0)
    fill_agent(agent, 3)
    assert agent.learn() is None


def test_learning_step_returns_loss_and_updates_weights():
    agent = DQNAgent(4, 3, small_cfg(), seed=0)
    fill_agent(agent, 30)
    before = copy.deepcopy(agent.online.state_dict())
    loss = agent.learn()
    assert isinstance(loss, float) and loss >= 0
    assert agent.updates == 1
    assert any(not torch.equal(before[k], v) for k, v in agent.online.state_dict().items())


def test_frozen_agent_does_not_learn():
    agent = DQNAgent(4, 3, small_cfg(), seed=0)
    fill_agent(agent, 30)
    agent.eval_mode()
    before = copy.deepcopy(agent.online.state_dict())
    assert agent.learn() is None
    assert all(torch.equal(before[k], v) for k, v in agent.online.state_dict().items())


def test_agent_can_fit_a_constant_target():
    """Sanity check of the whole learning pipeline: terminal reward +1 -> Q should approach +1."""
    torch.manual_seed(0)
    agent = DQNAgent(4, 3, small_cfg(lr=0.01), seed=0)
    fill_agent(agent, 100, reward=1.0, done=True)
    for _ in range(300):
        agent.learn()
    q = agent.q_values(np.full(4, 0.5, dtype=np.float32))
    assert np.all(np.abs(q - 1.0) < 0.3)


def test_target_network_syncs_on_schedule():
    agent = DQNAgent(4, 3, small_cfg(target_update_interval=10, learning_starts=1000), seed=0)
    with torch.no_grad():
        for p in agent.online.parameters():
            p.add_(1.0)                                  # make online differ from target
    s = np.zeros(4, dtype=np.float32)
    for _ in range(9):
        agent.remember(s, 0, 0.0, s, False)
    assert not torch.equal(agent.online.net[0].weight, agent.target.net[0].weight)
    agent.remember(s, 0, 0.0, s, False)                  # 10th step triggers the sync
    assert torch.equal(agent.online.net[0].weight, agent.target.net[0].weight)


def test_double_dqn_agent_learns_without_error():
    agent = DQNAgent(4, 3, small_cfg(double_dqn=True), seed=0)
    fill_agent(agent, 30, done=False)
    assert agent.learn() is not None


# ------------------------------------------------------------ persistence
def test_save_and_load_preserves_behaviour(tmp_path):
    cfg_all = __import__("snakemind.config", fromlist=["Config"]).Config()
    cfg_all.agent = small_cfg()
    agent = DQNAgent(11, 3, cfg_all.agent, seed=0)
    fill_agent_dim = np.random.default_rng(1).random(11).astype(np.float32)
    path = agent.save(tmp_path / "m.pt", {"config": cfg_all.to_dict()})
    loaded, payload = DQNAgent.from_checkpoint(path)
    assert np.allclose(agent.q_values(fill_agent_dim), loaded.q_values(fill_agent_dim))
    assert "config" in payload


def test_load_rejects_mismatched_dimensions(tmp_path):
    a = DQNAgent(11, 3, small_cfg(), seed=0)
    state = a.state_dict()
    b = DQNAgent(14, 3, small_cfg(), seed=0)
    with pytest.raises(ValueError, match="state.kind"):
        b.load_state_dict(state)


def test_loading_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DQNAgent.from_checkpoint(tmp_path / "nope.pt")


def test_loading_corrupt_checkpoint_raises(tmp_path):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(RuntimeError):
        DQNAgent.from_checkpoint(bad)


def test_resume_restores_counters_and_optimizer(tmp_path):
    agent = DQNAgent(4, 3, small_cfg(), seed=0)
    fill_agent(agent, 40)
    for _ in range(5):
        agent.learn()
    agent.save(tmp_path / "m.pt")
    fresh = DQNAgent(4, 3, small_cfg(), seed=99)
    from snakemind.training.checkpoint import load_checkpoint
    fresh.load_state_dict(load_checkpoint(tmp_path / "m.pt")["agent"])
    assert fresh.env_steps == agent.env_steps and fresh.updates == agent.updates
    assert len(fresh.optimizer.state_dict()["state"]) > 0
