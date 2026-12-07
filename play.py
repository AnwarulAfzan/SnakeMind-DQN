"""Watch or play Snake in a window.  Run from the project root:

    python play.py --mode human                        # you play (arrows / WASD)
    python play.py --mode rule_based                   # greedy rule-based AI
    python play.py --mode pathfinding                  # BFS AI
    python play.py --mode random
    python play.py --mode dqn                          # trained DQN (auto-finds runs/*/checkpoints)
    python play.py --mode dqn --model runs/base/checkpoints/best.pt

Keys:  P/SPACE pause   R restart   +/- speed   M next model (dqn)   ESC/Q quit
       Human: arrow keys or WASD to steer.  AI modes: UP/DOWN also change speed.

In DQN mode the network is frozen (no learning, no exploration).
Human scores are appended to results/human_scores.csv for the comparison.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run without installing

import argparse
import csv
import time
from typing import Optional

import pygame

from snakemind.agents.human_agent import HumanAgent
from snakemind.config import load_config
from snakemind.environment.game import Direction
from snakemind.training.evaluator import build_agent, make_env

KEY_TO_DIRECTION = {
    pygame.K_UP: Direction.UP, pygame.K_w: Direction.UP,
    pygame.K_RIGHT: Direction.RIGHT, pygame.K_d: Direction.RIGHT,
    pygame.K_DOWN: Direction.DOWN, pygame.K_s: Direction.DOWN,
    pygame.K_LEFT: Direction.LEFT, pygame.K_a: Direction.LEFT,
}
MODES = ["human", "random", "rule_based", "pathfinding", "dqn"]


def find_models(explicit: Optional[str]) -> list[Path]:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")
        return [path]
    found = sorted(Path("runs").glob("*/checkpoints/best.pt")) + \
        sorted(Path("runs").glob("*/checkpoints/latest.pt"))
    if not found:
        raise FileNotFoundError("No trained models found under runs/*/checkpoints/. "
                                "Train one first:  python train.py --episodes 1000")
    return found


def record_human_score(score: int, steps: int, width: int, height: int) -> None:
    path = Path("results") / "human_scores.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["timestamp", "score", "steps", "width", "height"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), score, steps, width, height])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Play or watch Snake.")
    p.add_argument("--mode", choices=MODES, default="human")
    p.add_argument("--model", help="checkpoint for --mode dqn")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--fps", type=int, help="game speed in steps per second")
    p.add_argument("--seed", type=int, help="seed for reproducible food placement")
    args = p.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    if args.fps:
        cfg.render.fps = args.fps
    elif args.mode == "human":
        cfg.render.fps = 10
    if args.mode == "human":
        cfg.env.starvation_factor = 10**6      # humans are not starved out

    models: list[Path] = []
    model_idx = 0
    try:
        if args.mode == "dqn":
            models = find_models(args.model)
            agent, cfg = build_agent(f"dqn:{models[0]}", cfg)
            agent.eval_mode(0.0)
        else:
            agent, cfg = build_agent(args.mode, cfg) if args.mode != "human" else (HumanAgent(), cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    env = make_env(cfg, render_mode="human")
    env.auto_render = False
    seed = args.seed
    obs, _ = env.reset(seed=seed)
    agent.reset()
    scores: list[int] = []
    high_score, paused, game_over, over_since = 0, False, False, 0.0
    fps = cfg.render.fps

    def hud() -> dict:
        data = {"_title": f"MODE: {args.mode.upper()}", "Score": env.game.score,
                "High score": high_score, "Games": len(scores),
                "Speed (fps)": fps}
        if scores:
            data["Avg score"] = round(sum(scores) / len(scores), 2)
        if args.mode == "dqn" and not game_over:
            q = agent.q_values(obs)
            data["Q S/R/L"] = " ".join(f"{v:.1f}" for v in q)
        if args.mode == "dqn":
            data["Model"] = models[model_idx].parent.parent.name
        data["_series"] = scores
        data["_help"] = "P pause  R restart\n+/- speed  ESC quit" + ("\nM next model" if args.mode == "dqn" else "")
        return data

    # Draw once before the loop: this creates the window (and initialises
    # pygame's video system) so the first pygame.event.get() is valid.
    env.hud = hud()
    env.render()

    running = True
    while running:
        restart = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif k in (pygame.K_p, pygame.K_SPACE) and not game_over:
                    paused = not paused
                elif k == pygame.K_r:
                    restart = True
                elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    fps = min(240, fps + 5)
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    fps = max(2, fps - 5)
                elif k == pygame.K_m and args.mode == "dqn" and len(models) > 1:
                    model_idx = (model_idx + 1) % len(models)
                    env.close()
                    agent, cfg = build_agent(f"dqn:{models[model_idx]}", cfg)
                    agent.eval_mode(0.0)
                    env = make_env(cfg, render_mode="human")
                    env.auto_render = False
                    restart = True
                elif args.mode != "human" and k == pygame.K_UP:
                    fps = min(240, fps + 5)
                elif args.mode != "human" and k == pygame.K_DOWN:
                    fps = max(2, fps - 5)
                elif args.mode == "human" and k in KEY_TO_DIRECTION and isinstance(agent, HumanAgent):
                    agent.press(KEY_TO_DIRECTION[k])
        if not running:
            break

        if restart:
            obs, _ = env.reset(seed=seed)
            agent.reset()
            paused, game_over = False, False
            if env.renderer:
                env.renderer.overlay = None

        env.hud = hud()
        if env.renderer is not None:
            env.renderer.fps = fps

        if paused or game_over:
            if env.renderer is None:
                env.render()
            env.renderer.overlay = ("PAUSED", "press P to resume") if paused else \
                ("GAME OVER", f"score {env.game.score}  -  press R to restart")
            env.renderer.fps = 30
            env.render()
            # AI modes restart by themselves after a short pause.
            if game_over and args.mode != "human" and time.time() - over_since > 1.0:
                obs, _ = env.reset(seed=None if seed is None else seed + len(scores))
                agent.reset()
                game_over = False
                env.renderer.overlay = None
            continue

        action = agent.act(obs, env.game)
        obs, _reward, terminated, truncated, info = env.step(action)
        env.hud = hud()
        env.render()
        if terminated or truncated:
            game_over, over_since = True, time.time()
            scores.append(info["score"])
            high_score = max(high_score, info["score"])
            if args.mode == "human":
                record_human_score(info["score"], info["steps"], cfg.env.width, cfg.env.height)

    env.close()
    if scores:
        print(f"Games: {len(scores)} | mean score {sum(scores) / len(scores):.2f} | best {max(scores)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
