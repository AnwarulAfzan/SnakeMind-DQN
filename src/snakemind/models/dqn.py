"""Q-network: a multilayer perceptron mapping a state to one Q-value per action.

    state (11) -> Linear -> ReLU -> Linear -> ReLU -> Linear -> Q-values (3)

The output layer has NO activation: Q-values are unbounded real numbers
(they can be negative, e.g. close to -10 right before a crash).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
}


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int,
                 hidden_sizes: Sequence[int] = (128, 128),
                 activation: str = "relu") -> None:
        super().__init__()
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive.")
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation {activation!r}; choose from {sorted(ACTIVATIONS)}")
        layers: list[nn.Module] = []
        previous = input_dim
        for size in hidden_sizes:
            if size <= 0:
                raise ValueError("Hidden layer sizes must be positive.")
            layers += [nn.Linear(previous, size), ACTIVATIONS[activation]()]
            previous = size
        layers.append(nn.Linear(previous, output_dim))
        self.net = nn.Sequential(*layers)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
