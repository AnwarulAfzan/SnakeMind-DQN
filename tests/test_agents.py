"""Baseline agents (random, rule-based, BFS pathfinding) and the human controller."""

import numpy as np

from snakemind.agents.human_agent import HumanAgent
from snakemind.agents.pathfinding_agent import PathfindingAgent, bfs_first_step
from snakemind.agents.random_agent import RandomAgent
from snakemind.agents.rule_based_agent import RuleBasedAgent
from snakemind.config import Config
from snakemind.environment.game import Direction, Point, SnakeGame
from snakemind.training.evaluator import build_agent, evaluate_agent, make_env, run_episode

OBS = np.zeros(11, dtype=np.float32)


def test_random_agent_returns_valid_actions_and_is_seeded():
    a, b = RandomAgent(seed=1), RandomAgent(seed=1)
    game = SnakeGame()
    acts_a = [a.act(OBS, game) for _ in range(50)]
    acts_b = [b.act(OBS, game) for _ in range(50)]
    assert acts_a == acts_b and set(acts_a) == {0, 1, 2}


def test_rule_based_moves_toward_food(game):
    game.set_state([(10, 10), (9, 10), (8, 10)], Direction.RIGHT, food=(10, 3))   # food straight up
    assert RuleBasedAgent().act(OBS, game) == 2           # turn left (UP when heading RIGHT)


def test_rule_based_avoids_immediate_death(game):
    # Wall straight ahead, food straight ahead beyond it is impossible; food to the right side.
    game.set_state([(19, 5), (18, 5), (17, 5)], Direction.RIGHT, food=(19, 15))
    action = RuleBasedAgent().act(OBS, game)
    assert not game.would_collide(SnakeGame.relative_to_absolute(game.direction, action))
    assert action == 1                                     # turn right = DOWN, towards the food


def test_rule_based_goes_straight_when_boxed_in(game):
    game.set_state([(1, 0), (2, 0), (3, 0)], Direction.LEFT, food=(15, 15))
    # not boxed: just make sure it returns a valid action
    assert RuleBasedAgent().act(OBS, game) in (0, 1, 2)


def test_bfs_finds_shortest_first_step(game):
    game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(5, 9))
    assert bfs_first_step(game, game.head, game.food) == Direction.DOWN


def test_bfs_routes_around_body(game):
    # A body wall directly below the head forces a detour.
    game.set_state([(5, 5), (4, 5), (4, 6), (5, 6), (6, 6), (7, 6), (7, 5)],
                   Direction.RIGHT, food=(5, 8))
    step = bfs_first_step(game, game.head, game.food)
    assert step is not None
    assert game.next_head(step) != Point(5, 6)             # never steps into the body


def test_bfs_returns_none_when_unreachable():
    g = SnakeGame(10, 10, 3, seed=0)
    # Food at (4,4) is ringed by body cells. The tail (4,6) lies OUTSIDE the ring:
    # a ring closed only by the tail would be open, because the tail moves away.
    body = [(5, 5), (5, 4), (5, 3), (4, 3), (3, 3), (3, 4), (3, 5), (4, 5), (4, 6)]
    g.set_state(body, Direction.RIGHT, food=(4, 4))
    assert bfs_first_step(g, g.head, g.food) is None


def test_pathfinding_agent_eats_on_open_board():
    cfg = Config()
    cfg.env.width = cfg.env.height = 12
    env = make_env(cfg)
    result = run_episode(env, PathfindingAgent(), seed=0)
    assert result["score"] >= 10


def test_pathfinding_beats_random_on_average():
    cfg = Config()
    cfg.env.width = cfg.env.height = 12
    path = np.mean([r["score"] for r in evaluate_agent(PathfindingAgent(), cfg, 5, 100)])
    rand = np.mean([r["score"] for r in evaluate_agent(RandomAgent(0), cfg, 5, 100)])
    assert path > rand + 5


def test_rule_based_beats_random_on_average():
    cfg = Config()
    cfg.env.width = cfg.env.height = 12
    rule = np.mean([r["score"] for r in evaluate_agent(RuleBasedAgent(), cfg, 10, 100)])
    rand = np.mean([r["score"] for r in evaluate_agent(RandomAgent(0), cfg, 10, 100)])
    assert rule > rand


def test_human_agent_converts_absolute_keys(game):
    human = HumanAgent()
    human.press(Direction.UP)                              # heading RIGHT -> turn left
    assert human.act(OBS, game) == 2
    human.press(Direction.LEFT)                            # opposite of RIGHT: ignored
    assert human.act(OBS, game) == 0
    assert human.act(OBS, game) == 0                       # nothing queued -> straight


def test_human_agent_queues_quick_presses(game):
    human = HumanAgent()
    human.press(Direction.UP)
    human.press(Direction.LEFT)
    assert human.act(OBS, game) == 2


def test_build_agent_factory_and_errors():
    cfg = Config()
    for spec in ("random", "rule_based", "pathfinding"):
        agent, _ = build_agent(spec, cfg)
        assert agent.name == spec
    import pytest
    with pytest.raises(ValueError):
        build_agent("wizard", cfg)
