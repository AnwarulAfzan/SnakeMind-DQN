"""Atomic checkpoint save/load.

Writing to a temporary file and then renaming means a crash mid-save never
leaves a half-written (corrupt) checkpoint behind.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        # weights_only=False: our checkpoints contain plain dicts/lists (config,
        # counters). Only load checkpoints you created or trust.
        return torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:  # corrupted file, wrong format, ...
        raise RuntimeError(f"Could not load checkpoint {path}: {exc}") from exc
