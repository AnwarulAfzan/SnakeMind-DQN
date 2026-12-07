"""Configuration loading, overrides and validation."""

import pytest

from snakemind.config import Config, apply_overrides, config_from_dict, load_config, save_config


def test_default_yaml_loads_and_matches_dataclass_defaults():
    assert load_config("configs/default.yaml").to_dict() == Config().to_dict()


def test_spec_hyperparameters():
    cfg = Config()
    assert cfg.agent.lr == 0.001 and cfg.agent.gamma == 0.99 and cfg.agent.batch_size == 64
    assert cfg.agent.buffer_capacity == 100_000 and cfg.agent.target_update_interval == 1000
    assert cfg.agent.network.hidden_sizes == [128, 128]
    assert (cfg.reward.food, cfg.reward.death, cfg.reward.step) == (10.0, -10.0, 0.0)


def test_overrides():
    cfg = load_config(None, ["agent.lr=0.0005", "agent.double_dqn=true",
                             "agent.network.hidden_sizes=[64, 64]", "training.run_name=abc"])
    assert cfg.agent.lr == 0.0005 and cfg.agent.double_dqn is True
    assert cfg.agent.network.hidden_sizes == [64, 64] and cfg.training.run_name == "abc"


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="Unknown config keys"):
        config_from_dict({"agent": {"learning_rate": 0.1}})


def test_malformed_override_is_rejected():
    with pytest.raises(ValueError):
        apply_overrides({}, ["no_equals_sign"])


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")


@pytest.mark.parametrize("override", [
    "env.width=3", "agent.gamma=1.5", "agent.epsilon_decay=cubic", "reward.starvation_mode=explode",
    "state.kind=pixels", "training.device=tpu", "agent.batch_size=999999",
])
def test_invalid_values_are_rejected(override):
    with pytest.raises(ValueError):
        load_config(None, [override])


def test_save_and_reload_round_trip(tmp_path):
    cfg = load_config(None, ["agent.lr=0.02"])
    save_config(cfg, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").to_dict() == cfg.to_dict()
