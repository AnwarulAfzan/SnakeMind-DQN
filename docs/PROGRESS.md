# SnakeMind-DQN: Progress Log and Decision Record

Running record of progress and architectural decisions.

## Development environment (observed 2026-12-07)

| Item | Value |
|---|---|
| OS | Windows 11 Pro |
| CPU | AMD Ryzen 7 7435HS (8 cores) |
| RAM | 15.8 GB |
| GPU | NVIDIA GeForce RTX 4050 Laptop (6 GB); **not used**, CPU-only PyTorch build installed |
| Python | 3.12.10 (venv in `.venv/`) |
| Key packages | torch 2.15.0+cpu, numpy 2.5.5, gymnasium 1.4.0, pygame 2.6.1, pandas 3.1.2, matplotlib 3.11.2, streamlit 1.68.0, pytest 9.2.0 |

## Phase status

| Phase | Task | Weight | Status | Verification |
|---|---|---:|---|---|
| 01 | RL fundamentals | 5% | ✅ Delivered | Concepts taught in chat + `docs/THEORY.md` §1–2. The learner's self-check answers were skipped when the learner chose to build the whole project at once |
| 02 | Maths & DQN fundamentals | 10% | ✅ Delivered | `docs/THEORY.md` §3–9 (Bellman, Q-learning, NN, Huber, replay, target net, terminal targets) |
| 03 | Environment setup | 5% | ✅ Complete | venv + all packages import; `pyproject.toml`, `requirements.txt` |
| 04 | Snake game | 10% | ✅ Complete | `test_game.py` (23 tests); human mode smoke-tested headlessly |
| 05 | State / action / reward | 10% | ✅ Complete | `test_state.py`, `test_env.py` (32 tests, incl. Gymnasium `check_env`) |
| 06 | Neural network | 10% | ✅ Complete | `test_model.py` (10 tests) |
| 07 | DQN agent | 15% | ✅ Complete | `test_dqn.py`, `test_replay_buffer.py` (30 tests) |
| 08 | Training & optimisation | 10% | ✅ Complete | `runs/base` (1,500 episodes) + 8 experiments × variants × 3 seeds |
| 09 | Baseline agents | 5% | ✅ Complete | `test_agents.py` (13 tests); comparison run |
| 10 | Testing & comparison | 10% | ✅ Complete | full suite passing (see below); `results/comparison_summary.csv` |
| 11 | Dashboard | 5% | ✅ Complete | Streamlit `AppTest` run against live data: no exceptions, no warnings |
| 12 | Documentation & GitHub | 5% | 🟡 Docs complete; **GitHub publication not done** | Needs the learner's GitHub account and approval to push |

**Overall completion: 97.5%.** Everything is implemented and verified except publishing to GitHub
(half of Phase 12).

## Verified results (all from real runs; see `docs/RESULTS.md` and `docs/ANALYSIS.md`)

* Main run `runs/base`: 1,500 episodes, 344,402 steps, 17.9 min on CPU; training moving average 23.05.
* Held-out comparison (100 games each, same seeds): see `results/comparison_summary.csv`.
  Random 0.1 · rule-based 29.1 · DQN basic best/final 38.5 / 29.3 · DQN flood seeds 43.9 / 70.1 / 70.0 ·
  BFS 74.8 · human 3.5 (only 4 games).
* Experiments (3 seeds × 600 episodes): the flood-fill state gave the largest effect (62.5 ± 14.4 vs 21.6 ± 14.6).
  Other differences are tentative with 3 seeds.

## Bugs found and fixed during verification

| Bug | How it was found | Fix |
|---|---|---|
| `build_agent` imported torch even for baseline agents | Test failed before torch was installed | Lazy import inside the DQN branch |
| `play.py` called `pygame.event.get()` before the window existed (crash on start) | Headless smoke test with scripted keys | Draw once before the event loop |
| Dashboard opened an experiment run instead of the main run by default | Streamlit `AppTest` output | Main runs first, newest first |
| Deprecated Streamlit `use_container_width` | Warning in `AppTest` | `width="stretch"` |
| `evaluate.py` gave best/latest checkpoints the same label | Reviewing comparison set-up | Label includes the checkpoint name |
| Comparison-chart labels overlapped the error bars | Visual check of the PNG | Proportional padding and y-limit |
| `±` printed as garbled text in Windows log files | Reading the training log | ASCII `+/-` in console logs |
| 3 test-geometry mistakes (the vacating-tail rule; a tuple used where a `Point` was expected) | Test failures; the code was correct | Fixed the tests |

## Architectural decisions

### ADR-001: `src/snakemind/` package layout
Importable as `snakemind`, installable with `pip install -e .`. Root scripts add `src/` to `sys.path`, so they also work without installing.

### ADR-002: Game logic separate from rendering and the Gymnasium wrapper
`game.py` imports no pygame, torch or gymnasium. Its tests run in milliseconds, and headless training never loads pygame.

### ADR-003: One folder per run
`runs/<run>/` holds `config.yaml`, `metrics.csv`, `eval.csv`, `summary.json` and `checkpoints/`. The dashboard and report read only these files.

### ADR-004: CPU by default
Measured: about 630 environment steps/s with one learning step per environment step, on one CPU thread. Parallelism comes from running several runs at once (7 workers). GPU benchmarking was not done (CPU-only build installed).

### ADR-005: 11-feature state + 3 relative actions as the baseline; flood state as an extension
Confirmed by experiment: the flood state roughly tripled the score. The basic state's limitation (self-collisions ≈ 95% of deaths) is documented.

### ADR-006: Replay stores `terminated`, not `truncated`
Starvation is truncation by default, so the network keeps bootstrapping from it. *Finding:* without a starvation penalty, one seed learned a safe infinite loop. `starvation_mode: terminate` is the recommended setting for future runs.

### ADR-007: Fair evaluation protocol
Training seed 42; periodic evaluation seeds 10000+; comparison seeds 20000+; experiment seeds 50000+. `best.pt` is never evaluated on the seeds used to select it. Experiments evaluate the final weights.

### ADR-008: Reports are generated, not typed
`make_report.py` builds `docs/RESULTS.md` from the CSV files. `docs/ANALYSIS.md` interprets them, and its numbers were checked against the CSVs.

## Known issues / limitations
* DQN instability: checkpoint-to-checkpoint and seed-to-seed variance is large.
* Experiments use an episode budget (not a step budget) and 3 seeds; most rankings are tentative.
* The Dockerfile has not been built or tested.
* No human baseline was recorded yet (`python play.py --mode human` records one).
* GPU path (`--device cuda`) is untested on this machine (CPU-only torch installed).

## Next steps
1. (Learner) Play some games in human mode to add a human baseline, then re-run `python evaluate.py ...`.
2. Publish to GitHub (`git init`, first commit, create the repo, push), once the learner approves.
3. Optional follow-up experiment: flood state + starvation penalty + longer step budget, 5 seeds.
