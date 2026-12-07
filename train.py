"""Train a DQN agent.  Run from the project root, e.g.

    python train.py                                   # headless, default config
    python train.py --episodes 2000 --run-name base   # named run
    python train.py --set agent.lr=0.0005 --set agent.double_dqn=true
    python train.py --render --fps 30                 # watch it learn (slower)
    python train.py --resume runs/base --episodes 3000

Live-window keys (with --render):  UP/DOWN = speed,  F = full speed,  ESC = stop.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run without installing

import argparse

from snakemind.config import apply_overrides, config_from_dict, load_config
from snakemind.training.trainer import Trainer, load_run_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a Deep Q-Network Snake agent.")
    p.add_argument("--config", default="configs/default.yaml", help="YAML config file")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set agent.lr=0.0005 (repeatable)")
    p.add_argument("--episodes", type=int, help="shortcut for --set training.episodes=N")
    p.add_argument("--seed", type=int, help="shortcut for --set training.seed=N")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], help="compute device")
    p.add_argument("--run-name", help="folder name inside runs/")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue a previous run from its latest checkpoint")
    p.add_argument("--render", action="store_true", help="show the game window while training")
    p.add_argument("--fps", type=int, default=30, help="window speed when --render (0 = unlimited)")
    return p


def make_render_hook(fps: int):
    """Live-window hook: updates the side panel, handles keys, returns False to stop."""
    import pygame

    state = {"fps": fps}

    def hook(env, agent, live) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_UP:
                    state["fps"] = min(240, max(5, state["fps"]) * 2) if state["fps"] else 0
                if event.key == pygame.K_DOWN:
                    state["fps"] = max(5, (state["fps"] or 240) // 2)
                if event.key == pygame.K_f:
                    state["fps"] = 0
        if env.renderer is not None:
            env.renderer.fps = state["fps"]
        env.hud = {
            "_title": "DQN TRAINING",
            "Episode": live["episode"],
            "Score": live["score"],
            "Best score": live["best"],
            "Avg score": round(live["avg"], 2),
            "Epsilon": live["epsilon"],
            "Loss": live["loss"] if live["loss"] == live["loss"] else "n/a",
            "Episode reward": live["reward"],
            "Speed (fps)": state["fps"] or "max",
            "_help": "UP/DOWN speed\nF full speed\nESC stop & save",
        }
        return True

    return hook


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = list(args.overrides)
    if args.episodes is not None:
        overrides.append(f"training.episodes={args.episodes}")
    if args.seed is not None:
        overrides.append(f"training.seed={args.seed}")
    if args.device:
        overrides.append(f"training.device={args.device}")
    if args.run_name:
        overrides.append(f"training.run_name={args.run_name}")

    try:
        if args.resume:
            base = load_run_config(args.resume).to_dict()
            cfg = config_from_dict(apply_overrides(base, overrides))
            trainer = Trainer(cfg, run_dir=args.resume, resume=True, render=args.render)
        else:
            cfg = load_config(args.config, overrides)
            trainer = Trainer(cfg, resume=False, render=args.render)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    hook = make_render_hook(args.fps) if args.render else None
    summary = trainer.train(on_step=hook)
    print("\nTraining finished:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nRun folder: {Path(trainer.run_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
