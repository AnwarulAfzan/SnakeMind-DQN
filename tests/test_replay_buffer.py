"""Experience replay buffer."""

import numpy as np
import pytest

from snakemind.training.replay_buffer import ReplayBuffer


def fill(buf: ReplayBuffer, n: int, start: int = 0) -> None:
    for i in range(start, start + n):
        buf.add(np.full(buf.obs_dim, i, dtype=np.float32), i % 3, float(i),
                np.full(buf.obs_dim, i + 1, dtype=np.float32), i % 2 == 0)


def test_add_and_len():
    buf = ReplayBuffer(10, 4)
    assert len(buf) == 0
    fill(buf, 3)
    assert len(buf) == 3


def test_circular_overwrite_keeps_newest():
    buf = ReplayBuffer(5, 2)
    fill(buf, 8)                       # transitions 0..7, capacity 5 -> 3..7 remain
    assert len(buf) == 5
    assert sorted(buf.rewards.tolist()) == [3.0, 4.0, 5.0, 6.0, 7.0]


def test_sample_shapes_and_dtypes():
    buf = ReplayBuffer(100, 11)
    fill(buf, 50)
    batch = buf.sample(16, np.random.default_rng(0))
    assert batch["obs"].shape == (16, 11) and batch["next_obs"].shape == (16, 11)
    assert batch["actions"].shape == (16,) and batch["actions"].dtype == np.int64
    assert batch["rewards"].shape == (16,) and batch["dones"].shape == (16,)


def test_sample_is_consistent_across_fields():
    buf = ReplayBuffer(100, 2)
    fill(buf, 50)
    batch = buf.sample(32, np.random.default_rng(1))
    # reward i was stored with obs == i and next_obs == i + 1
    assert np.allclose(batch["obs"][:, 0], batch["rewards"])
    assert np.allclose(batch["next_obs"][:, 0], batch["rewards"] + 1)


def test_sample_more_than_stored_raises():
    buf = ReplayBuffer(10, 2)
    fill(buf, 3)
    with pytest.raises(ValueError):
        buf.sample(4, np.random.default_rng(0))


def test_sampling_is_seeded():
    buf = ReplayBuffer(100, 2)
    fill(buf, 60)
    a = buf.sample(8, np.random.default_rng(3))["rewards"]
    b = buf.sample(8, np.random.default_rng(3))["rewards"]
    assert np.array_equal(a, b)


def test_invalid_construction():
    with pytest.raises(ValueError):
        ReplayBuffer(0, 4)


def test_save_and_load_round_trip(tmp_path):
    buf = ReplayBuffer(20, 3)
    fill(buf, 12)
    buf.save(tmp_path / "buf.npz")
    other = ReplayBuffer(20, 3)
    other.load(tmp_path / "buf.npz")
    assert len(other) == 12
    assert np.array_equal(other.observations[:12], buf.observations[:12])
    assert np.array_equal(other.dones[:12], buf.dones[:12])
    fill(other, 1, start=100)               # writes continue after the loaded data
    assert len(other) == 13


def test_load_rejects_wrong_observation_size(tmp_path):
    buf = ReplayBuffer(20, 3)
    fill(buf, 5)
    buf.save(tmp_path / "buf.npz")
    with pytest.raises(ValueError):
        ReplayBuffer(20, 4).load(tmp_path / "buf.npz")
