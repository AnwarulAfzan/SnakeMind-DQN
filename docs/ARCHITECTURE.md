# Architecture

## Data flow

```
 configs/*.yaml ──► Config (typed dataclasses, validated; src/snakemind/config.py)
                        │
 ┌──────────────────────▼──────────────── ENVIRONMENT ────────────────────────────┐
 │  game.py      pure rules (move, grow, collide, spawn)   ← no pygame/torch/gym  │
 │  state.py     game → feature vector (basic 11 / flood 14)                      │
 │  rewards.py   StepResult → float (configurable)                                │
 │  snake_env.py Gymnasium wrapper: reset / step / spaces / terminated / truncated│
 │  renderer.py  Pygame drawing only (imported lazily → headless runs skip it)    │
 └──────────────┬────────────────────────────────────▲────────────────────────────┘
        obs, reward, terminated, truncated           │ action ∈ {0,1,2}
                ▼                                    │
 ┌─────────────────────────────── AGENTS ────────────────────────────────────────┐
 │ BaseAgent.act(obs, game)                                                      │
 │   RandomAgent · RuleBasedAgent · PathfindingAgent (BFS) · HumanAgent · DQNAgent│
 │ DQNAgent: ε-greedy → online QNetwork ; target QNetwork (periodic copy)        │
 └──────────────┬────────────────────────────────────────────────────────────────┘
                │ (s, a, r, s', terminated)
                ▼
        ReplayBuffer ──random batch──► DQNAgent.learn(): Huber loss, Adam step
                │
 ┌──────────────▼──────────────── TRAINING / EVALUATION ─────────────────────────┐
 │ trainer.py     episode loop, checkpoints, resume, periodic evaluation          │
 │ evaluator.py   frozen weights, greedy policy, fixed seeds, summary statistics  │
 │ experiments.py one-factor-at-a-time experiments × seeds, held-out evaluation   │
 └──────────────┬────────────────────────────────────────────────────────────────┘
                ▼
 runs/<run>/{config.yaml, metrics.csv, eval.csv, summary.json, checkpoints/}
 results/{comparison_*.csv, experiments/*.csv|png}
                ▼
        dashboard/app.py  (Streamlit; reads these files only)
```

## Design principles

| Principle | How it shows up |
|---|---|
| Separation of concerns | `game.py` has zero dependencies on rendering, gym or torch; tests run in milliseconds |
| Composition over inheritance | `SnakeEnv` *has a* `SnakeGame`, a `RewardFunction` and a state encoder; `DQNAgent` *has* networks and a buffer |
| One interface for all agents | `BaseAgent.act()` makes comparisons fair and code reusable |
| Configuration, not constants | every tunable lives in `Config`; unknown YAML keys are rejected |
| Reproducibility | `set_global_seed`, seeded env resets, config saved with each run, seeded evaluation |
| Never fabricate | dashboard/README numbers come from files written by real runs |

## Module guide

| File | Purpose |
|---|---|
| `src/snakemind/config.py` | Dataclass config, YAML load/save, `--set a.b=c` overrides, validation |
| `environment/game.py` | `SnakeGame`: rules; `Direction`, `Point`, `StepResult` |
| `environment/state.py` | `basic_state`, `flood_state`, `reachable_area` (BFS) |
| `environment/rewards.py` | `RewardFunction` (food/death/step/starvation/shaping) |
| `environment/snake_env.py` | Gymnasium `SnakeEnv` |
| `environment/renderer.py` | Pygame window + side panel + score sparkline |
| `agents/*.py` | baselines, human controller, `DQNAgent` (+ `compute_td_targets`, `EpsilonSchedule`) |
| `models/dqn.py` | `QNetwork` MLP |
| `training/replay_buffer.py` | circular NumPy buffer, save/load |
| `training/trainer.py` | training loop, logging, resume |
| `training/evaluator.py` | `evaluate_agent`, `summarize`, `build_agent` |
| `training/experiments.py` | experiment registry + runner + aggregation |
| `training/checkpoint.py` | atomic save, safe load with clear errors |
| `utils/*.py` | seeding/device, CSV + TensorBoard logging, matplotlib plots |
| `train.py` `play.py` `evaluate.py` `run_experiments.py` | command-line entry points |

## Key decisions (ADR summary)

1. **`src/snakemind/` package layout**: importable as `snakemind`, installable with `pip install -e .`.
2. **Relative actions + relative danger features**: all actions legal; knowledge transfers across headings.
3. **Tail cell is free**: when the snake does not eat, its tail leaves, so moving into the tail cell is legal. All components (collision, state, BFS, flood-fill) share `SnakeGame.is_blocked` so they agree.
4. **Replay stores `terminated`, not `truncated`** (see THEORY §7).
5. **Evaluation seeds are disjoint from training seeds**; experiments additionally use a held-out range (50,000+) and evaluate *final* weights to avoid checkpoint-selection bias.
6. **Run folder per experiment** with a copy of its config.
7. **CPU by default**, one torch thread per process; parallelism comes from running several runs at once.
8. **Baseline information asymmetry is explicit**: the pathfinding agent sees the whole board, the DQN only 11/14 features.
