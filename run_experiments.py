"""Run controlled experiments.  Run from the project root:

    python run_experiments.py --list
    python run_experiments.py --experiment learning_rate --episodes 500 --seeds 3 --workers 4
    python run_experiments.py --experiment all --episodes 500 --seeds 3 --workers 6

Each (variant, seed) is a full training run; results go to results/experiments/:
    <experiment>_runs.csv       one row per run
    <experiment>_summary.csv    mean ± std over seeds, per variant
    <experiment>_curves.png     learning curves per variant
Raw run folders (metrics.csv, checkpoints) are kept under results/experiments/runs/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run without installing

import argparse

import pandas as pd

from snakemind.config import load_config
from snakemind.training.experiments import EXPERIMENTS, run_experiment
from snakemind.utils.visualization import plot_run_comparison


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run controlled DQN experiments.")
    p.add_argument("--list", action="store_true", help="list experiments and exit")
    p.add_argument("--experiment", default="learning_rate", help="name, or 'all'")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override applied to EVERY variant (e.g. env.width=10)")
    p.add_argument("--episodes", type=int, default=500, help="training episodes per run")
    p.add_argument("--seeds", type=int, default=3, help="number of seeds (0..N-1)")
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=1, help="parallel training processes")
    p.add_argument("--threshold", type=float, default=5.0,
                   help="moving-average score used for 'episodes to threshold'")
    p.add_argument("--variants", nargs="+", help="only run these variants")
    p.add_argument("--out", default="results/experiments")
    args = p.parse_args(argv)

    if args.list:
        for name, variants in EXPERIMENTS.items():
            print(f"{name}: {', '.join(variants)}")
        return 0

    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    cfg = load_config(args.config, args.overrides)
    seeds = [args.seed_offset + i for i in range(args.seeds)]
    for name in names:
        print(f"\n=== {name}: {len(EXPERIMENTS[name])} variants x {len(seeds)} seeds, "
              f"{args.episodes} episodes each ===", flush=True)
        runs, summary = run_experiment(name, cfg, seeds, args.episodes, args.eval_episodes,
                                       args.out, args.workers, args.threshold, args.variants)
        show = ["variant", "n_seeds", "eval_mean_score_mean", "eval_mean_score_std",
                "final_train_avg_mean", "episodes_to_threshold_mean", "training_time_sec_mean"]
        print(summary[show].round(2).to_string(index=False))
        curves = {}
        for variant, group in runs.groupby("variant", sort=False):
            curves[variant] = [pd.read_csv(Path(d) / "metrics.csv") for d in group["run_dir"]]
        plot_run_comparison(curves, Path(args.out) / f"{name}_curves.png", title=f"{name}: learning curves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
