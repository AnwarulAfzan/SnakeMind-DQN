# Theory: from Reinforcement Learning to DQN (with Snake)

This document teaches the ideas behind the code. Each concept ends with a
**Where in the code** pointer so you can read the theory and the implementation side by side.

Contents: 1 RL basics · 2 MDP · 3 Q-values and Bellman · 4 Q-learning · 5 Neural networks ·
6 DQN's three tricks · 7 The DQN target (and the terminal case) · 8 Design choices in this project ·
9 Reward design · 10 Transfer to server resource allocation

---

## 1. Reinforcement Learning in one page

An **agent** interacts with an **environment** in a loop:

```
   action a_t
 ┌─────────────►  ENVIRONMENT (board, food, rules)
 │                       │
AGENT ◄──────────────────┘
 (state s_{t+1}, reward r_{t+1}, done?)
```

| Term | Snake meaning |
|---|---|
| State `s` | what the agent observes (our 11 features) |
| Action `a` | straight / turn right / turn left |
| Reward `r` | +10 food, −10 death, 0 otherwise |
| Episode | one game |
| Policy `π(s)` | the rule "in state s, do a" |

No one tells the agent the right move. It only receives rewards. The difficulty is **delayed
consequences** (the move that causes a crash may be ten steps earlier): the *credit assignment problem*.

### Return and the discount factor γ

The agent maximises the **return**, the discounted sum of future rewards:

```
G_t = r_{t+1} + γ·r_{t+2} + γ²·r_{t+3} + …
```

Worked example, γ = 0.9, rewards `[0, 0, +10, 0, −10]`:
`0 + 0 + 0.81·10 + 0 + 0.6561·(−10) = 8.10 − 6.56 = +1.54`.

γ ≈ "how far ahead the agent looks": roughly `1/(1−γ)` steps (0.9 → 10, 0.99 → 100).
Small γ = short-sighted (grabs nearby food, walks into slow traps). Large γ = far-sighted but
slower and less stable to learn. (*Experiment:* `python run_experiments.py --experiment discount_factor`.)

### Exploration vs exploitation, ε-greedy

Restaurant analogy: keep going to your favourite place (exploit) or try a new one (explore)?
**ε-greedy:** with probability ε take a random action, otherwise the best-known one.
ε starts at 1.0 (pure curiosity) and decays to 0.01.

**Where in the code:** `EpsilonSchedule` and `DQNAgent.select_action` in
`src/snakemind/agents/dqn_agent.py`.

### Terminated vs truncated

* `terminated` — the game really ended (crash). Future = 0.
* `truncated` — **we** stopped it (starvation limit / step cap). The snake was alive; the future is *not* 0.

This distinction changes the learning target (section 7).
**Where:** `SnakeEnv.step` in `src/snakemind/environment/snake_env.py`.

---

## 2. Markov Decision Process (MDP)

An MDP is `(S, A, P, R, γ)`: states, actions, transition probabilities, rewards, discount.
The **Markov property** says the future depends only on the current state, not on history.

**Important limitation for this project.** Our 11-feature state only reports danger *one cell*
away. Two different boards can yield the *identical* vector although one leads into a dead end:
the agent cannot tell them apart. Formally this is a **POMDP** (partially observable). In practice
it is why a snake trained on 11 features eventually coils itself into a trap. The `flood` state
(3 extra features: reachable free area in each direction) is our experiment to reduce this.
**Where:** `src/snakemind/environment/state.py`.

---

## 3. Q-values and the Bellman equation

`Q(s, a)` = the expected return if you take action `a` in state `s` and then act well. If we knew
Q exactly, the best policy is trivial: `π*(s) = argmax_a Q(s, a)`.

Illustration (made-up numbers): wall straight ahead, food to the right:

| action | Q |
|---|---:|
| straight | −10 (dies) |
| right | +7 |
| left | +2 |

**Bellman equation** (the key identity): the value of a step = the immediate reward + the
discounted value of the best next step:

```
Q*(s, a) = r + γ · max_{a'} Q*(s', a')
```

Intuition: "how good is this move?" = "what I get right now" + "how good my situation is afterwards".
This turns an infinitely long sum into a **one-step relationship**, which we can learn from single transitions.

---

## 4. Q-learning (the table version)

Keep a table `Q[s][a]`. After each transition `(s, a, r, s')` nudge the entry towards the Bellman target:

```
target = r + γ · max_{a'} Q[s'][a']
Q[s][a] ← Q[s][a] + α · (target − Q[s][a])        # α = learning rate
```

`target − Q[s][a]` is the **TD error** ("temporal-difference": how wrong was my estimate?).

Tiny hand example (α = 0.5, γ = 0.9): `Q[s][right] = 0`, we eat food (`r = 10`), next state's best Q is 4:
`target = 10 + 0.9·4 = 13.6`; `Q ← 0 + 0.5·(13.6 − 0) = 6.8`.

A table works for tiny worlds. Snake with a 20×20 board has astronomically many states, so we
**approximate Q with a neural network**: that is Deep Q-Learning.

---

## 5. Neural networks in 5 minutes

Our network (`src/snakemind/models/dqn.py`):

```
 11 inputs ──► Linear(11→128) ─ReLU─► Linear(128→128) ─ReLU─► Linear(128→3) ──► 3 Q-values
```

* **Linear layer:** `y = W·x + b` (weighted sums). **Why two hidden layers:** one linear layer can only draw straight decision boundaries.
* **ReLU:** `max(0, x)`. Without a non-linearity, stacked linear layers collapse into one linear layer. ReLU lets the network represent "if danger-left AND food-left then…".
* **No activation on the output:** Q-values are unbounded and can be negative (≈ −10 before a crash).
* **Parameters:** `(11·128+128) + (128·128+128) + (128·3+3) = 18,435` (verified by a unit test).

**Forward propagation:** push a state through the layers to get 3 Q-values.
**Loss:** a number measuring how wrong the prediction is. We use the **Huber loss** (`SmoothL1`):

```
L(δ) = ½ δ²          if |δ| ≤ 1        (smooth near zero like MSE)
     = |δ| − ½       otherwise         (linear for big errors like MAE)
```

where `δ = Q_predicted − target`. Why not plain MSE? Early targets can be wildly wrong (±10); MSE
squares those errors and produces huge gradients that destabilise training. Huber caps the gradient.

**Backpropagation:** applies the chain rule to compute `∂L/∂w` for every weight.
**Gradient descent / Adam:** `w ← w − lr · gradient` (Adam adapts the step per weight using running
averages of gradient and squared gradient). We also clip the gradient norm (default 10) as a safety net.

---

## 6. DQN's three tricks

Naively training a network with Q-learning is unstable. DQN (Mnih et al., 2015) fixes this with:

### 6.1 Experience replay
Store transitions `(s, a, r, s', done)` in a buffer; train on **random mini-batches**.
* Consecutive frames are almost identical (strong correlation) which makes gradient descent unstable; random sampling breaks the correlation.
* Each experience is reused many times (data efficiency).
Capacity 100,000 ≈ 10 MB for us. **Where:** `src/snakemind/training/replay_buffer.py`.

### 6.2 Target network
In `target = r + γ·max Q(s', a')` the network appears on **both sides**: we chase a target that moves
every time we update. Like a dog chasing its own tail. Fix: keep a **frozen copy** (`θ⁻`) used only for
targets, and refresh it every 1,000 steps. Targets then stay still for a while, so learning is steadier.
**Where:** `DQNAgent.update_target`, called from `DQNAgent.remember`.

### 6.3 ε-greedy exploration
Section 1. Without it the agent would only repeat whatever its (initially random) Q-values say.

### Optional: Double DQN
Taking `max` over noisy estimates is biased upwards (we pick whichever action is *over*-estimated).
Double DQN **selects** the action with the online net and **evaluates** it with the target net:

```
a* = argmax_a' Q_online(s', a')           y = r + γ · Q_target(s', a*)
```
Enable with `agent.double_dqn=true`. **Where:** `compute_td_targets`.

---

## 7. The DQN target and why terminal states are special

```
y = r + γ · (1 − done) · max_{a'} Q_target(s', a')
```

* Non-terminal step: bootstrap from the target network's estimate of the next state.
* **Terminal step (`done = 1`):** `y = r`. After a crash there is no next state and no future reward;
  the only thing that happened is the final reward (−10). Adding `γ·max Q(s')` would pretend the dead snake
  could still collect reward and would teach it that crashing is not so bad.
* **Truncated step:** `done = 0`. The snake was alive when we cut the episode; its future is real, so we still bootstrap. This is why the replay buffer stores `terminated`, never `truncated`.

The loss is `Huber( Q_online(s, a), y )` and **only the Q-value of the action actually taken** gets a gradient.
**Where:** `compute_td_targets` and `DQNAgent.learn` (the `gather(1, actions)` line).
Unit tests: `tests/test_dqn.py::test_td_target_*`.

---

## 8. Design choices in this project

### State: 11 features (and what it cannot see)
`[danger straight/right/left | heading L/R/U/D | food left/right/up/down]`.
* **Pros:** tiny and fast to learn; relative danger features generalise across headings.
* **Cons:** sees one cell ahead, not the body shape, length, or free space → traps itself. This is the biggest cap on the score.
* **Extension (`state.kind=flood`):** adds the share of the free board reachable via each of the three moves (flood fill).

### Actions: 3 relative actions
With 4 absolute directions, one of them (reverse) is always suicide, and the net must learn that
separately for every heading. With relative actions (straight/right/left) all 3 are always legal, and
what the network learns about "danger on my right" applies no matter which way the snake faces.

### Starvation limit
Without a limit an agent can circle forever. After `100 × length` steps without food the episode ends
(`truncated` by default, or `terminated` with a penalty; compare them in the reward experiment).

---

## 9. Reward design

The reward is the *only* way to say what you want, and the agent optimises it literally.

| Reward scheme | Risk |
|---|---|
| +10 food / −10 death (baseline) | Sparse: 0 almost everywhere, so early learning is slow |
| +1 per step survived | **Reward hacking:** circling forever beats eating |
| Distance shaping (± small for closer/farther) | Faster start, but can bias towards greedy paths that ignore body traps |
| Step penalty (−0.01) | Encourages speed, can push risky shortcuts |
| Heavier death penalty | More cautious play; may slow food-seeking |

Our shaping term is **antisymmetric** (+ε closer, −ε farther), so moving back and forth earns 0 in
total and cannot be farmed. Every variant is evaluated experimentally (`reward_function` experiment).

---

## 10. Transfer to the next project: server resource allocation

| Snake | Server scheduler |
|---|---|
| agent | allocation / scheduling policy |
| state: danger + food direction | CPU, GPU, memory per server; queue length; job sizes |
| action: straight/right/left | place job on server k / scale up / wait |
| reward: +10 / −10 | −latency, −SLA violations, −energy cost |
| terminated: crash | out-of-memory / server failure |
| truncated: starvation limit | end of a simulated workload window |
| partial observability: can't see body | can't see future arrivals |
| replay buffer, target net, ε-greedy | **unchanged** |

The hard part there will again be **reward design** (reward throughput alone and the agent overloads
servers; reward low latency alone and it wastes energy), and the **POMDP issue** (incomplete state).
You will have practised both here.

---

## References
* Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015 (DQN).
* van Hasselt et al., *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016.
* Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (free online).
