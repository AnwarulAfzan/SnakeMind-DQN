# Technical interview questions & answers

Answers are written so you can say them aloud. Where a number matters, quote **your own measured
results** from `results/` (don't memorise numbers from anyone else's project).

### Fundamentals

**1. What is reinforcement learning, and how does it differ from supervised learning?**
An agent learns by interacting with an environment and receiving rewards, not by being shown correct
answers. There are no labels, feedback is delayed (credit assignment), and the agent's own actions
change the data it sees.

**2. Explain the Bellman equation.**
`Q*(s,a) = r + γ·max_a' Q*(s',a')`. The value of an action is the immediate reward plus the discounted
value of the best action in the next state. It converts an infinite-horizon sum into a one-step
consistency condition that we can learn from single transitions.

**3. What does γ do? What happens at 0 and at 1?**
It discounts future rewards (effective horizon ≈ 1/(1−γ)). γ = 0 → only immediate reward (myopic).
γ → 1 → far-sighted, but returns have higher variance, learning is slower, and for infinite episodes the
sum may not converge.

**4. Why can't we use a Q-table for Snake?**
The state space is huge (positions of head, food and body); the table would never be visited densely.
A neural network generalises between similar states.

**5. Why is the Snake problem not exactly an MDP with the 11-feature state?**
The state hides information (body shape, free space beyond one cell), so it is a POMDP. Two different
boards can give the same observation but need different actions, which is why the snake can trap itself.
I tested a 14-feature flood-fill state to address it.

### DQN specifics

**6. Why experience replay?**
Consecutive samples are correlated, which breaks the i.i.d. assumption of SGD and makes training
unstable; random mini-batches decorrelate them and let each transition be reused.

**7. Why a target network?**
Without it the target `r + γ·max Q(s')` depends on the weights we are updating, so the target moves
with every step (a moving-target problem that can diverge). A periodically-copied frozen network keeps
targets stable between syncs.

**8. What is the target for a terminal state, and why?**
Just `r`. There is no next state, so there is no future return to bootstrap from. Bootstrapping would
wrongly credit a dead snake with future reward.

**9. How did you handle `terminated` vs `truncated`?**
The buffer stores only `terminated` as the `done` flag. A starvation cut-off is `truncated` (the snake
was alive), so we keep bootstrapping. Treating truncation as terminal would teach the agent that
"almost starving" states are worth zero.

**10. Why Huber loss instead of MSE?**
Targets can be noisy/large early on; MSE squares the error and produces large gradients. Huber is
quadratic near zero and linear for large errors, bounding the gradient. I also clip gradient norm.

**11. What is Double DQN and what problem does it fix?**
Max over noisy estimates is biased upward (overestimation). Double DQN picks the action with the online
network and evaluates it with the target network, decoupling selection from evaluation.

**12. Why relative actions (straight/left/right)?**
All three are always legal (reversing is impossible), and the relative danger features line up with
them, so what is learned facing north transfers to facing east. Four absolute actions waste capacity
learning that "reverse" is always bad per heading.

**13. How does ε-greedy trade off exploration and exploitation? What are its weaknesses?**
Random action with probability ε, decayed over time. It is undirected, so it explores inefficiently in
large spaces. Alternatives: noisy nets, count-based bonuses, Boltzmann exploration.

### Engineering & experiments

**14. How did you make experiments reproducible?**
Seeded Python/NumPy/PyTorch, seeded environment resets, saved the full config with each run, evaluated
on fixed seeds, and recorded library versions. Exact bit-reproducibility holds on the same machine and versions.

**15. How did you evaluate fairly?**
Separate evaluation from training: frozen weights, greedy policy, fixed seeds that every agent shares,
seeds disjoint from training. For experiments I evaluated the *final* weights on held-out seeds
(avoiding checkpoint-selection bias) and repeated over several training seeds.

**16. Why not just report the max score?**
The max is a single lucky game. I report mean, std, median, survival time, death causes, and
across-seed variability. Single runs of DQN are high-variance.

**17. What would you do about the self-trapping failure?**
Richer state (flood-fill reachable area, or a grid/CNN input), longer training, Double DQN, or
reward changes; I'd compare with a seed-replicated experiment rather than trusting one run.

**18. How do you test a learning system?**
Deterministic unit tests for rules, state, rewards and the exact TD-target maths on fixed tensors;
a "can fit a constant target" test that checks the whole learning pipeline; integration tests for
train → checkpoint → resume → evaluate; and checks that evaluation never changes weights.

**19. How would you scale this up?**
Vectorised environments, prioritised replay, n-step returns, dueling networks (Rainbow components),
and GPU only when the network/input becomes large enough (for this tiny MLP the CPU is as fast or faster).

**20. How does this transfer to server resource allocation?**
Same loop: state = utilisation/queue, action = placement/scaling, reward = −latency − SLA violations
− energy. Same DQN machinery, but reward design and partial observability are the hard parts.
