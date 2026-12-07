# 🐍 SnakeMind-DQN

An AI that **learns to play Snake by trial and error**, using a Deep Q-Network (DQN) implemented
from scratch in PyTorch. No movement rules are hand-coded for the learning agent: it receives +10 for
food, −10 for dying, and works out the rest.

The project is built as a small research codebase: a Gymnasium environment, a from-scratch DQN,
hand-written baselines (random, rule-based, BFS pathfinding), a fair evaluation framework, a multi-seed
experiment runner, an interactive Streamlit dashboard, and an automated test suite.

```
Snake game ─► state features ─► DQN agent ─► action ─► game ─► reward
                                   ▲                              │
                                   └── replay buffer ◄────────────┘
                                         │
                       metrics.csv ─► Streamlit dashboard
```

## Features

| Mode | Command |
|---|---|
| 1. Human player (score, high score, pause, restart, speed, game over) | `python play.py --mode human` |
| 2. Rule-based AI / BFS pathfinding AI / random | `python play.py --mode rule_based` · `pathfinding` · `random` |
| 3. DQN training (headless or live window, checkpoints, resume) | `python train.py` |
| 4. Trained AI (frozen weights, model switching, Q-value + score panel) | `python play.py --mode dqn` |
| 5. Performance comparison (same seeds for every agent) | `python evaluate.py` |
| Controlled experiments (multi-seed) | `python run_experiments.py` |
| Dashboard | `streamlit run dashboard/app.py` |

## Quick start (Windows / PowerShell; use `source .venv/bin/activate` on Linux/macOS)

```powershell
# from the project root
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; GPU is optional
pip install -r requirements.txt
pip install -e .            # optional: makes `import snakemind` work anywhere

pytest                      # run the test suite
python train.py --episodes 1000 --run-name base
python evaluate.py --agents random rule_based pathfinding dqn:runs/base/checkpoints/best.pt
streamlit run dashboard/app.py
python play.py --mode dqn --model runs/base/checkpoints/best.pt
```

The scripts in the project root also work without `pip install -e .`.

**Verified environment** (the versions the test suite and all reported runs used): Windows 11, Python 3.12.10,
torch 2.15.0+cpu, numpy 2.5.5, gymnasium 1.4.0, pygame 2.6.1, pandas 3.1.2, matplotlib 3.11.2,
streamlit 1.68.0, pytest 9.2.0. The Dockerfile has not been built or tested.

### Training options

```powershell
python train.py --episodes 2000 --run-name base                 # headless (fast)
python train.py --render --fps 30                                # watch it learn
python train.py --set agent.lr=0.0005 --set agent.double_dqn=true --run-name ddqn
python train.py --resume runs/base --episodes 3000               # continue a run
python train.py --device auto                                    # use CUDA if available
```

Every setting lives in [configs/default.yaml](configs/default.yaml) and can be overridden with
`--set section.key=value`. Each run writes a self-contained folder:

```
runs/<run>/  config.yaml  metrics.csv  eval.csv  summary.json  checkpoints/{latest,best,ep_N}.pt
```

### Tests and coverage

```powershell
pytest                                            # all tests (headless; no window opens)
pytest --cov=snakemind --cov-report=term-missing  # with coverage
```

### Experiments

```powershell
python run_experiments.py --list
python run_experiments.py --experiment learning_rate --episodes 500 --seeds 3 --workers 4
python make_report.py        # regenerate docs/RESULTS.md from the CSV files
```

Experiments: `learning_rate`, `discount_factor`, `network_size`, `replay_capacity`, `exploration`,
`reward_function`, `state_representation`, `double_dqn`. Each variant is trained for several seeds, the
*final* weights are evaluated greedily on held-out seeds, and results are saved as CSV + learning-curve
plots in `results/experiments/`. DQN-vs-rule-based and DQN-vs-pathfinding comparisons come from `evaluate.py`.

## How it works (short version)

* **State (11 features):** danger straight/right/left · heading L/R/U/D · food left/right/up/down.
  Optional `state.kind=flood` adds 3 free-space features (14 total).
* **Actions (3, relative):** straight, turn right, turn left.
* **Reward:** +10 food, −10 death, 0 otherwise (configurable; optional step penalty, distance shaping, starvation penalty).
* **Network:** 11 → 128 → 128 → 3, ReLU, Adam (lr 1e-3), Huber loss.
* **DQN:** experience replay (100k), target network (sync every 1,000 steps), ε-greedy (1.0 → 0.01), γ = 0.99.
  Target: `y = r + γ·(1−done)·max Q_target(s′,a′)`; terminal ⇒ `y = r`. Optional Double DQN.

Full explanations with worked examples: [docs/THEORY.md](docs/THEORY.md).
Architecture and design decisions: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository layout

```
src/snakemind/   environment/ agents/ models/ training/ utils/ config.py
dashboard/app.py   configs/default.yaml   tests/   docs/
train.py  play.py  evaluate.py  run_experiments.py
```

## Results (measured on this machine: Ryzen 7 7435HS, CPU only)

Main run: default config, 1,500 episodes, **about 18 minutes on one CPU core**. Then 100 evaluation games
per agent on the **same held-out seeds**, with DQN frozen and greedy (`results/comparison_summary.csv`):

| Agent | Mean food per game ± std | Median | Max |
|---|---:|---:|---:|
| Random | 0.1 ± 0.4 | 0 | 2 |
| Rule-based (1-step safety + greedy) | 29.1 ± 11.2 | 27.5 | 66 |
| DQN (11-feature state), best checkpoint | 38.5 ± 11.9 | 39 | 70 |
| DQN (11-feature state), final weights | 29.3 ± 10.5 | 29 | 51 |
| **DQN (14-feature flood state)**, 3 seeds, final weights | **43.9 / 70.1 / 70.0** | 48 / 70 / 72 | 85 / 107 / 115 |
| BFS pathfinding (sees the whole board) | 74.8 ± 18.5 | 75 | 124 |

![Agent comparison](results/agent_comparison.png)

![Training curves](results/base_training_curves.png)

Key takeaways (details and caveats in [docs/ANALYSIS.md](docs/ANALYSIS.md)):
* Learning becomes visible only once ε reaches its floor, but the **greedy** policy was already strong
  hundreds of episodes earlier.
* About **95% of deaths are self-collisions**: the 11-feature state cannot see the body, which caps performance.
* **Adding 3 flood-fill features (reachable free space per move) roughly tripled the score** in the
  controlled experiment (62.5 ± 14.4 vs 21.6 ± 14.6 over 3 seeds). Two of three seeds came within about
  5 food of the BFS planner. This is the one finding large enough to be conclusive with 3 seeds.
* One default-config seed learned to **loop forever without dying** (starvation is unpunished by
  default). Penalising starvation prevented this in all seeds.
* DQN is **unstable across seeds and checkpoints**. With the default config, one of three seeds
  collapsed to ~5 while the others reached ~30, so every experiment uses several seeds.
* In the controlled experiments (3 seeds × 600 episodes), distance shaping, γ = 0.9 and lr = 1e-4 gave
  the most consistent agents. These rankings are **tentative**; see the limitations.

Full tables: [docs/RESULTS.md](docs/RESULTS.md) (generated by `python make_report.py`).

## Limitations (read before quoting any number)

* The 11-feature state cannot see the snake's body beyond one cell ahead, so even a well-trained agent can trap itself.
* DQN training is high-variance. Conclusions need several seeds; with few seeds, small differences are noise.
* Experiments use a limited episode budget (hardware/time) and one board size (20×20).
* The BFS agent sees the **whole board**; the DQN sees only its features, so they are not on equal information.
* Human results come from few games with different seeds and are only indicative.
* Bit-exact reproducibility holds only on the same machine and library versions.

## Documentation

* [docs/THEORY.md](docs/THEORY.md): RL, Bellman, DQN, terminal-state targets, reward design, transfer to server scheduling
* [docs/RESULTS.md](docs/RESULTS.md) / [docs/ANALYSIS.md](docs/ANALYSIS.md): measured results and their interpretation
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): data flow, module guide, design decisions
* [docs/INTERVIEW_QA.md](docs/INTERVIEW_QA.md): technical interview questions and answers
* [docs/DEMO_AND_CV.md](docs/DEMO_AND_CV.md): demo script and CV text
* [docs/PROGRESS.md](docs/PROGRESS.md): development log

## License

MIT, see [LICENSE](LICENSE).
