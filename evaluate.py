"""Compare agents under identical conditions (Mode 5).  Run from the project root:

    python evaluate.py --agents random rule_based pathfinding dqn:runs/base/checkpoints/best.pt
    python evaluate.py --agents rule_based dqn:runs/base/checkpoints/best.pt --episodes 200

All agents play the same seeds (episode i uses seed base+i), so each faces the
same food sequence. DQN runs with frozen weights and a greedy policy.

Outputs (in --out, default results/):
    comparison_episodes.csv   one row per (agent, episode)
    comparison_summary.csv    one row per agent
Human results (recorded by `python play.py --mode human`) are added to the
summary if results/human_scores.csv exists; see the caveat printed with them.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run without installing

import argparse

import pandas as pd

from snakemind.config import load_config
from snakemind.training.evaluator import build_agent, evaluate_agent, summarize


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate and compare agents.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--agents", nargs="+", default=["random", "rule_based", "pathfinding"],
                   help="random | rule_based | pathfinding | dqn:<checkpoint.pt>")
    p.add_argument("--episodes", type=int, help="evaluation episodes per agent")
    p.add_argument("--seed", type=int, help="base evaluation seed")
    p.add_argument("--out", default="results", help="output folder")
    args = p.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    episodes = args.episodes or cfg.evaluation.episodes
    base_seed = args.seed if args.seed is not None else cfg.evaluation.seed
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    episode_rows, summary_rows = [], []
    for spec in args.agents:
        try:
            agent, agent_cfg = build_agent(spec, cfg, seed=base_seed)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        label = spec if not spec.startswith("dqn:") else f"dqn ({Path(spec[4:]).parent.parent.name}/{Path(spec[4:]).stem})"
        print(f"Evaluating {label} for {episodes} episodes ...", flush=True)
        results = evaluate_agent(agent, agent_cfg, episodes=episodes, base_seed=base_seed)
        for r in results:
            episode_rows.append({"agent": label, **r})
        summary_rows.append({"agent": label, **summarize(results)})

    human_path = out / "human_scores.csv"
    if human_path.exists():
        human = pd.read_csv(human_path)
        if len(human):
            scores = human["score"]
            summary_rows.append({
                "agent": f"human (n={len(human)}, different seeds)", "episodes": len(human),
                "mean_score": scores.mean(), "std_score": scores.std(ddof=1) if len(human) > 1 else 0.0,
                "median_score": scores.median(), "min_score": scores.min(), "max_score": scores.max(),
                "mean_steps": human["steps"].mean(),
            })

    episodes_df = pd.DataFrame(episode_rows)
    summary_df = pd.DataFrame(summary_rows)
    episodes_df.to_csv(out / "comparison_episodes.csv", index=False)
    summary_df.to_csv(out / "comparison_summary.csv", index=False)

    show = ["agent", "episodes", "mean_score", "std_score", "median_score", "max_score",
            "mean_steps", "collision_rate"]
    print("\n" + summary_df[[c for c in show if c in summary_df]].round(2).to_string(index=False))
    print(f"\nSaved to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
