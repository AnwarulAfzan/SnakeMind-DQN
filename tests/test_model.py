"""Neural network input/output dimensions and configurability."""

import pytest
import torch

from snakemind.models.dqn import QNetwork


def test_default_architecture_shapes():
    net = QNetwork(11, 3, (128, 128))
    out = net(torch.zeros(5, 11))
    assert out.shape == (5, 3)


def test_single_state_batch_of_one():
    assert QNetwork(11, 3)(torch.zeros(1, 11)).shape == (1, 3)


def test_parameter_count_matches_hand_calculation():
    # (11*128+128) + (128*128+128) + (128*3+3) = 18,435
    assert QNetwork(11, 3, (128, 128)).num_parameters() == 18_435


@pytest.mark.parametrize("hidden", [(32,), (64, 64), (256, 128, 64)])
def test_configurable_hidden_sizes(hidden):
    net = QNetwork(14, 3, hidden)
    assert net(torch.zeros(2, 14)).shape == (2, 3)


def test_output_layer_has_no_activation():
    net = QNetwork(4, 3, (8,))
    assert isinstance(net.net[-1], torch.nn.Linear)


def test_outputs_can_be_negative():
    torch.manual_seed(0)
    net = QNetwork(4, 3, (8,))
    with torch.no_grad():
        net.net[-1].bias.fill_(-5.0)
    assert (net(torch.zeros(1, 4)) < 0).all()


def test_gradients_flow_to_every_parameter():
    net = QNetwork(11, 3, (16, 16))
    net(torch.randn(4, 11)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_invalid_arguments():
    with pytest.raises(ValueError):
        QNetwork(0, 3)
    with pytest.raises(ValueError):
        QNetwork(11, 3, activation="swishy")
    with pytest.raises(ValueError):
        QNetwork(11, 3, (0,))
