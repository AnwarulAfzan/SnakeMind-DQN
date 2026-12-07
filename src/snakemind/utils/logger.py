"""CSV metrics logging (+ optional TensorBoard) and console logging."""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Sequence


def get_console_logger(name: str = "snakemind", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


class CSVLogger:
    """Append rows to a CSV file, flushing after every row.

    Flushing means the dashboard can read a live training run, and a crash
    never loses more than the current episode.
    """

    def __init__(self, path: str | Path, fieldnames: Sequence[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        self._handle = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.fieldnames,
                                      extrasaction="ignore")
        if new_file:
            self._writer.writeheader()
            self._handle.flush()

    def log(self, row: dict[str, Any]) -> None:
        self._writer.writerow(row)
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class TensorBoardLogger:
    """Thin optional wrapper; does nothing if tensorboard is not installed."""

    def __init__(self, log_dir: str | Path, enabled: bool) -> None:
        self.writer: Optional[Any] = None
        if not enabled:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            get_console_logger().warning("TensorBoard requested but not installed; "
                                         "pip install tensorboard. Continuing without it.")
            return
        self.writer = SummaryWriter(log_dir=str(log_dir))

    def log_scalars(self, values: dict[str, float], step: int) -> None:
        if self.writer is None:
            return
        for key, value in values.items():
            if value is not None and value == value:   # skip None and NaN
                self.writer.add_scalar(key, value, step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
