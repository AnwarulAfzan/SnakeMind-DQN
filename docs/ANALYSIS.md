# Analysis of results

All numbers come from [RESULTS.md](RESULTS.md), which is generated from the CSV logs by
`python make_report.py`. This page interprets them and states what they do **not** show.

Setup common to everything below: 20×20 board, starting length 3, starvation limit 100 × length steps,
CPU training, one PyTorch thread per run.

---

## 1. Does the DQN learn? Yes, and quickly once exploration stops

Main run (`runs/base`, default config, seed 42, 1,500 episodes, about 18 minutes on CPU):

* **Learning appears suddenly when ε reaches its floor.** Training-time scores stay near 0–4 while ε
  falls from 1.0 (episodes 0–650), then jump to a moving average of about 22–23 food per game. The
  training curve hides the learning, because most training actions were random.
* **The greedy policy learned much earlier than the training curve suggests.** Periodic greedy
  evaluation (ε = 0) already averaged about 35 food per game at episode 500, while training-time scores
  were around 2. *Lesson: during training, judge the agent with a separate greedy evaluation, never
  with the exploratory training scores.*
* **Rising loss is not a bug.** The Huber loss grows from about 0.02 to 0.6 during learning. In RL the
  targets themselves grow: Q-values move from about 0 to about 10–20 as the agent earns more reward, so
  errors are larger in absolute terms. Unlike in supervised learning, loss is not a measure of
  progress here.
* **Performance is unstable between checkpoints.** Greedy evaluation swings between about 20 and 36
  from one checkpoint to the next (every 100 episodes), even after ε reached its floor. This is the
  well-known instability of DQN, and it is why we keep a `best.pt` alongside `latest.pt`.

## 2. DQN vs baselines

Same 100 held-out seeds (20000–20099) for every agent; DQN frozen and greedy.

| Agent | Mean ± std | Reading |
|---|---:|---|
| Random | 0.1 ± 0.4 | Lower bound. Almost always hits a wall within about 80 steps |
| Rule-based (greedy, 1-step safety) | 29.1 ± 11.2 | Strong for a 15-line policy |
| DQN, best checkpoint (episode 800) | **38.5 ± 11.9** | Beats the rule-based agent by about 9 food per game |
| DQN, final weights (episode 1500) | 29.3 ± 10.5 | About equal to the rule-based agent |
| DQN, **flood state**, final weights, seeds 0 / 1 / 2 | 43.9 ± 22.1 / **70.1 ± 16.5** / **70.0 ± 22.6** | Experiment models (600 episodes); all three seeds shown, none cherry-picked |
| BFS pathfinding + flood-fill safety | **74.8 ± 18.5** | Best overall. It sees the whole board |
| Human (n = 4 games, other seeds) | 3.5 ± 5.7 | Far too few games to mean anything yet |

What we can claim:
* The DQN **learned a policy far better than random and comparable to or better than a hand-written
  greedy policy that uses the same information** (danger one step ahead, food direction). With
  n = 100 games each and std ≈ 11, the 9.4-point gap between best-DQN and rule-based is about 5.8
  standard errors, so it is very unlikely to be noise **for this trained model**.
* **We cannot claim DQN reliably beats the rule-based agent in general.** This is one training run
  (one seed), and the final weights of that same run are no better than the rule-based agent. The
  `best.pt` checkpoint was chosen using different seeds (10000–10019) from the comparison seeds, so its
  score is not inflated by selection on the test set. Its advantage is still a property of one lucky
  checkpoint in an unstable run.
* **The BFS agent is not a fair rival for the basic DQN.** It plans over the full board; the basic DQN
  sees 11 numbers. The gap (~75 vs ~38) measures what more information is worth.
* **With 3 extra features (flood state), 2 of 3 DQN seeds come within about 5 food of BFS** (70.1 and
  70.0 vs 74.8), after only 600 training episodes. The best-seed gap to BFS (4.6) is about 1.9 standard
  errors, so on these 100 games the two are **not clearly different**. Still, that is one selected seed out
  of three, and seed 0 reached only 43.9. Fair summary: *the flood-state DQN averaged about 61 across
  seeds, against 75 for BFS.*

**Why every agent eventually dies the same way.** About 95% of deaths for the rule-based, BFS and
basic-state DQN agents are **self-collisions**; wall deaths are rare once any learning has happened. The 11-feature
state reports danger only one cell away, so the agent cannot see that a turn leads into a pocket
enclosed by its own body. This is exactly the partial-observability (POMDP) limitation predicted in
[THEORY.md](THEORY.md) §2.

## 3. Controlled experiments: what changed what

Design: one factor changed at a time, **3 training seeds × 600 episodes** per variant, final weights,
greedy evaluation on 50 held-out episodes per seed. The default config appears as a variant in several
experiments and gives **exactly the same numbers each time** (21.6 ± 14.6), which confirms the runs
are reproducible given the seed.

### Seed variance (read this before any table below)

The default config's three seeds scored **29.5, 30.4 and 4.7**. One seed's final weights collapsed into
a looping policy (explained under *State representation* below). With
one seed you could have reported "≈ 30" or "≈ 5" for the *same* configuration. So:
* any difference smaller than roughly ±10 between variants is **not conclusive** with 3 seeds;
* a variant whose three seeds are tightly clustered (std ≈ 1) is genuinely more **reliable**, which is
  often more valuable than a higher but erratic mean.

### Learning rate (0.0001 / 0.0005 / 0.001 / 0.005)
0.0001 scored highest and most consistently (34.7 ± 2.7). The default 0.001 suffered the collapsed seed.
*Tentative:* a smaller step size gives steadier final weights, at the cost of slower early progress.

### Discount factor (0.5 / 0.9 / 0.95 / 0.99)
γ = 0.9 scored best (35.0 ± 3.0); γ = 0.99 was worst and most erratic (21.6 ± 14.6). Even γ = 0.5 reached 28.5.
*Interpretation:* with an 11-feature state the agent cannot plan far ahead anyway (it cannot see its
body), so a long horizon mostly adds variance to the targets. A ~10-step horizon (γ = 0.9) fits the
information available. With a richer state, the answer could change.

### Network size ([32] / [64,64] / [128,128] / [256,256])
A single 32-unit layer was clearly worse (18.0 ± 15.6, slow to learn). 64×64 (32.1 ± 4.0) and 256×256
(27.9 ± 3.5) were comparable. The default 128×128 was hurt by the same collapsed seed. The problem is
small, so capacity beyond about 64×64 buys little and costs training time (256×256 ran about 33%
slower than 128×128: 142 s vs 107 s).

### Replay capacity (1k / 10k / 100k)
1k was worst (20.4 ± 17.7). A tiny buffer holds only recent, highly correlated experience, which is
the problem replay exists to solve. 10k (30.8 ± 1.9) was as good as or better than 100k. With only
~40k transitions per run, a 100k buffer is never full, so the two differ only slightly.

### Exploration schedule
| Schedule | Eval (greedy) | Training-time average | Wall time |
|---|---:|---:|---:|
| linear over 10k steps | 27.7 ± 4.0 | 23.3 | ~620 s |
| linear over 50k steps (default) | 21.6 ± 14.6 | 3.6 | ~110 s |
| exponential 0.9995/step | 27.2 ± 0.8 | 22.9 | ~690 s |
| exponential 0.99995/step | 31.3 ± 1.3 | 7.1 | ~160 s |

Fast decay makes the agent **play well during training** (training average ≈ 23 vs ≈ 4), but the
**greedy** quality of the final network is similar across schedules. **Confound:** the budget was a
fixed number of *episodes*. Agents that exploit early survive longer, so they receive ~6× more
environment steps (and gradient updates) in the same 600 episodes. A fixed *step* budget would be the
fairer comparison next time.

### Reward function
| Reward | Eval | Per-seed | Steps per food (approx.) |
|---|---:|---|---:|
| baseline +10 / −10 | 21.6 ± 14.6 | 29.5, 30.4, 4.7 | ~27 |
| + step penalty −0.01 | 28.1 ± 6.8 | 28.3, 21.3, 34.8 | ~16 |
| + distance shaping ±0.1 | **32.5 ± 0.6** | 32.7, 31.8, 33.0 | **~15** |
| starvation → terminate, −10 | 30.6 ± 1.2 | 29.5, 30.4, 31.9 | ~16 |
| death −50 | 28.5 ± 4.0 | 31.5, 30.0, 24.0 | ~28 |

* **Distance shaping** gave the most reliable agents and the most direct paths. Because the term is
  antisymmetric (+0.1 closer, −0.1 farther), it cannot be farmed by moving back and forth.
* A **large death penalty** produced more cautious, longer games (≈ 790 steps per episode vs ≈ 490 for
  shaping) without a higher score, as predicted in THEORY §9.
* All shaped variants avoided the collapse that the plain baseline showed on one seed. *Tentative:*
  denser reward signals make learning more robust within a short budget.

### State representation: the biggest effect we measured
| State | Eval | Per-seed | Mean steps per game | Training wall time |
|---|---:|---|---:|---:|
| basic (11 features) | 21.6 ± 14.6 | 29.5, 30.4, 4.7 | ~590 | ~150 s |
| flood (14 = 11 + reachable free area per move) | **62.5 ± 14.4** | 45.9, 70.2, 71.4 | ~1,420 | ~2,780 s |

Both variants saw about the same experience (~41k environment steps). **Even the worst flood seed
(45.9) beat the best basic seed (30.4).** This is the only difference in the experiments large enough
to be conclusive with 3 seeds. It confirms the diagnosis from §2: the basic agent's ceiling comes from
**what it can observe**, not from how well it learns. Telling the network how much space each move leaves
reachable lets it avoid sealing itself into pockets.

Cost: each step runs three BFS flood fills over the board, and games last much longer. Training was about
19× slower in wall time (measured while 7 runs shared the CPU, so the absolute times are inflated, but the
ratio holds).

### Double DQN
| Variant | Eval | Per-seed |
|---|---:|---|
| standard DQN (default) | 21.6 ± 14.6 | 29.5, 30.4, 4.7 |
| Double DQN | 26.8 ± 3.9 | 27.5, 30.2, 22.6 |

No collapsed seed with Double DQN, so it was more consistent, but the means overlap. With 3 seeds we
**cannot** claim Double DQN scores higher. That it reduces Q-value over-estimation is established in
the literature (van Hasselt et al., 2016); we did not measure Q-value bias directly.

### Why the default config's seed 2 collapsed: it learned to loop
That run's final weights had a **0% collision rate**: every evaluation game ended by *starvation*, with
the snake circling safely and never reaching food (4.7 food per game, ~850 steps). This is a classic RL
failure mode. Starvation is a **truncation with no penalty** by default (`starvation_mode: truncate`),
so a loop that never dies is not punished, and the agent can settle into it. The reward experiment
contains the matching fix: with `starvation → terminate, −10`, all three seeds learned properly
(30.6 ± 1.2). *Tentative but well-motivated recommendation:* penalise starvation.

## 4. Limitations

1. **Small budgets.** Experiments used 600 episodes (≈ 40k steps for slow-exploring variants, fewer
   than the 50k-step ε schedule), so most default-schedule runs ended with ε ≈ 0.2. Rankings could change with longer training.
2. **3 seeds per variant.** Enough to expose instability, not enough for confident rankings. Treat
   differences under about ±10 as unresolved.
3. **Episode budget, not step budget.** This favours variants that survive longer (see Exploration).
4. **One board size (20×20).** We did not test generalisation to other sizes.
5. **Final-weights evaluation** shows the run's end state, which for DQN can be an unlucky dip. A
   best-checkpoint protocol would give higher but less conservative numbers.
6. **The main comparison is one training seed.**
7. **The human baseline has only 4 games**, played on different seeds; it is not comparable yet.
   Play 20+ games with `python play.py --mode human`, then re-run `evaluate.py`.
8. **The flood models in the comparison come from the experiment runs** (600 episodes, final weights),
   not from a dedicated long training run.

## 5. Recommended next experiments
* **Flood state + starvation penalty + longer training** is the most promising combination, because
  it addresses both observed failure modes (self-trapping and looping).
* A fixed **step** budget (e.g. 300k steps) with 5+ seeds for the top variants (γ = 0.9, lr = 1e-4,
  distance shaping, 64×64), then combine the winners and test the combination.
* A grid / CNN state, to compare a *learned* body representation against the hand-made flood-fill features.
* Report a bootstrap confidence interval for each mean instead of only ± std.
