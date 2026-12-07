"""Generate docs/RESULTS.md from the CSV files written by real runs.  Run from the project root:

    python make_report.py

Every number in the generated report is read from results/ and runs/; nothing is typed by hand.
Re-run it after new experiments to refresh the report.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run without installing

import json

import pandas as pd

from snakemind.training.experiments import EXPERIMENTS, HELD_OUT_EVAL_SEED

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "RESULTS.md"


def pm(mean: float, std: float, digits: int = 1) -> str:
    if pd.isna(mean):
        return "n/a"
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if not pd.isna(std) else f"{mean:.{digits}f}"


def comparison_section() -> list[str]:
    path = RESULTS / "comparison_summary.csv"
    if not path.exists():
        return ["## Agent comparison", "", "_Not run yet: `python evaluate.py ...`_", ""]
    df = pd.read_csv(path)
    n = int(df["episodes"].max())
    lines = ["## Agent comparison", "",
             f"Each agent played the same {n} episodes (identical seeds), 20×20 board. "
             "DQN used frozen weights and a greedy policy. Scores are food eaten per game.", "",
             "| Agent | Mean ± std | Median | Min | Max | Mean steps | Collision rate |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        coll = f"{r['collision_rate']:.0%}" if "collision_rate" in r and not pd.isna(r.get("collision_rate")) else "n/a"
        lines.append(f"| {r['agent']} | {pm(r['mean_score'], r['std_score'], 2)} | {r['median_score']:.0f} | "
                     f"{r['min_score']:.0f} | {r['max_score']:.0f} | {r['mean_steps']:.0f} | {coll} |")
    lines += ["", "Death causes (share of episodes):", "",
              "| Agent | wall | self | starvation |", "|---|---:|---:|---:|"]
    for _, r in df.iterrows():
        if "rate_wall" in r and not pd.isna(r.get("rate_wall")):
            lines.append(f"| {r['agent']} | {r['rate_wall']:.0%} | {r['rate_self']:.0%} | {r['rate_starvation']:.0%} |")
    if (RESULTS / "agent_comparison.png").exists():
        lines += ["", "![Agent comparison](../results/agent_comparison.png)"]
    return lines + [""]


def main_run_section() -> list[str]:
    run = ROOT / "runs" / "base"
    if not (run / "summary.json").exists():
        return []
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    lines = ["## Main training run (`runs/base`, default config)", "",
             "| Item | Value |", "|---|---|",
             f"| Episodes | {s['episodes_completed']:,} |",
             f"| Environment steps | {s['env_steps']:,} |",
             f"| Gradient updates | {s['gradient_updates']:,} |",
             f"| Training time (CPU, 1 thread) | {s['training_time_sec'] / 60:.1f} min |",
             f"| Final moving average (last 100 training episodes) | {s['final_moving_avg_score']:.2f} |",
             f"| Best periodic-evaluation mean (20 episodes) | {s['best_eval_mean_score']:.2f} |",
             f"| Seed | {s['seed']} |", ""]
    ev = run / "eval.csv"
    if ev.exists():
        e = pd.read_csv(ev)
        lines += ["Periodic greedy evaluation during training (20 episodes each, same seeds every time):", "",
                  "| Episode | " + " | ".join(str(int(x)) for x in e["episode"]) + " |",
                  "|---|" + "---:|" * len(e),
                  "| Mean score | " + " | ".join(f"{x:.1f}" for x in e["mean_score"]) + " |", ""]
    if (RESULTS / "base_training_curves.png").exists():
        lines += ["![Training curves](../results/base_training_curves.png)", ""]
    return lines


def experiments_section() -> list[str]:
    folder = RESULTS / "experiments"
    lines = ["## Controlled experiments", "",
             "One factor changed at a time; everything else is the default config. Each variant was trained "
             "with several seeds; the **final** weights were evaluated greedily on held-out seeds "
             f"({HELD_OUT_EVAL_SEED}+), so checkpoint selection cannot inflate the numbers. "
             "Values are mean ± std **across training seeds** of each seed's mean evaluation score.", ""]
    found = False
    for name in EXPERIMENTS:
        path = folder / f"{name}_summary.csv"
        if not path.exists():
            continue
        found = True
        df = pd.read_csv(path)
        runs = pd.read_csv(folder / f"{name}_runs.csv")
        seeds = int(df["n_seeds"].max())
        episodes = int(runs["episodes"].max())
        eval_cols = [c for c in runs.columns if c.startswith("eval_")]
        lines += [f"### {name.replace('_', ' ').title()}", "",
                  f"{seeds} seeds × {episodes} training episodes per variant.", "",
                  "| Variant | Eval mean score | Per-seed means | Eval max (avg) | Collision rate | "
                  "Train-time avg (last 100) | Training time (s) |",
                  "|---|---:|---|---:|---:|---:|---:|"]
        for _, r in df.iterrows():
            per_seed = runs.loc[runs["variant"] == r["variant"], "eval_mean_score"]
            lines.append(
                f"| {r['variant']} | {pm(r['eval_mean_score_mean'], r['eval_mean_score_std'])} | "
                f"{', '.join(f'{x:.1f}' for x in per_seed)} | {r['eval_max_score_mean']:.1f} | "
                f"{r['eval_collision_rate_mean']:.0%} | {pm(r['final_train_avg_mean'], r['final_train_avg_std'])} | "
                f"{r['training_time_sec_mean']:.0f} |")
        if (folder / f"{name}_curves.png").exists():
            lines += ["", f"![{name} curves](../results/experiments/{name}_curves.png)"]
        lines.append("")
    if not found:
        lines.append("_No experiments run yet: `python run_experiments.py --experiment all`_")
    return lines + [""]


def main() -> int:
    parts = ["# Results", "",
             "_Generated by `python make_report.py` from files in `results/` and `runs/`. "
             "Do not edit by hand; re-run the script instead._", ""]
    parts += main_run_section() + comparison_section() + experiments_section()
    analysis = ROOT / "docs" / "ANALYSIS.md"
    if analysis.exists():
        parts += ["See [ANALYSIS.md](ANALYSIS.md) for interpretation and limitations.", ""]
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
