# Demonstration script & CV text

## 5-minute demo script

Prepare first: `python train.py --episodes 1000 --run-name demo` (let it finish), and
`python evaluate.py --agents random rule_based pathfinding dqn:runs/demo/checkpoints/best.pt`.

| Time | Do | Say |
|---|---|---|
| 0:00 | Show `README.md` architecture diagram | "A Snake agent that learns by trial and error with a DQN I implemented from scratch in PyTorch." |
| 0:30 | `python play.py --mode human` for ~20 s | "This is the game environment I wrote: pure rules, separate from rendering, wrapped in Gymnasium." |
| 1:00 | `python play.py --mode rule_based` | "A hand-written baseline: avoid danger, move toward food. It never learns." |
| 1:30 | `python train.py --render --fps 30 --episodes 50 --run-name live` | "Early on it explores randomly (epsilon near 1). Watch epsilon fall and the average score rise." Press `F` for full speed. |
| 2:30 | `python play.py --mode dqn` | "Now the trained network, frozen, no exploration. The side panel shows its three Q-values each step." |
| 3:15 | `streamlit run dashboard/app.py` | "Everything here is read from real logs: curves, evaluation, hyperparameters. No hand-typed numbers." |
| 4:00 | Open the *Agent comparison* tab | "Same seeds for every agent. I report mean ± std and death causes, not just the best score." |
| 4:30 | Mention limitations | "11 features can't see the body, so it can trap itself; I tested a flood-fill state and Double DQN as extensions." |

Likely questions: see `docs/INTERVIEW_QA.md`.

## CV bullet points (edit to match your measured results)

**SnakeMind-DQN: Deep Reinforcement Learning Snake agent** · Python, PyTorch, Gymnasium, Pygame, Streamlit, Pytest

* Implemented a Deep Q-Network **from scratch in PyTorch** (experience replay, target network,
  ε-greedy, Huber loss, optional Double DQN) and trained an agent to play Snake without hand-coded strategy.
* Built a modular, Gymnasium-compliant environment with game rules decoupled from rendering; added
  headless training, checkpointing with exact resume, and YAML-driven reproducible experiments.
* Designed controlled experiments (learning rate, discount, network size, replay capacity, exploration,
  reward shaping, state representation, DQN vs Double DQN) across multiple seeds with held-out evaluation;
  compared against random, rule-based and BFS pathfinding baselines. **[add your key finding + measured numbers]**
* Developed a Streamlit analytics dashboard over logged metrics and a Pytest suite covering rules, state
  encoding, TD-target maths, replay buffer, checkpointing and train→evaluate integration.

## One-paragraph project description (for LinkedIn / README header)

SnakeMind-DQN is a research-style reinforcement-learning project in which a neural network learns to
play Snake purely from reward feedback. It contains a from-scratch DQN, a Gymnasium environment,
rule-based and pathfinding baselines, a fair evaluation framework, a multi-seed experiment runner and an
interactive dashboard, all covered by automated tests.
