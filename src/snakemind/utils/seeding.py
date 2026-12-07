"""One place to control randomness, so a run can be repeated exactly."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> np.random.Generator:
    """Seed Python, NumPy and PyTorch; return a NumPy Generator for local use.

    Note: bit-exact reproducibility is guaranteed only on the same machine,
    library versions and device (CPU vs GPU kernels can differ slightly).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available. "
                           "Install a CUDA build of PyTorch or use device=cpu.")
    return torch.device(requested)
