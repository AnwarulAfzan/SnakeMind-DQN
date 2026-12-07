"""Game rules: movement, food, score, collisions, reset."""

import pytest

from snakemind.environment.game import Direction, Point, SnakeGame


def test_initial_layout(game):
    assert game.length == 3
    assert game.head == Point(10, 10)
    assert game.direction == Direction.RIGHT
    assert game.score == 0 and not game.game_over
    assert game.food is not None and not game.is_body(game.food)


def test_moves_forward_without_growing(game):
    game.step(Direction.RIGHT)
    assert game.head == Point(11, 10)
    assert game.length == 3
    assert Point(8, 10) not in game.body         # tail moved away


@pytest.mark.parametrize("direction,expected", [
    (Direction.UP, Point(10, 9)), (Direction.DOWN, Point(10, 11)),
])
def test_turning_moves_head(game, direction, expected):
    game.step(direction)
    assert game.head == expected


def test_reverse_is_ignored(game):
    game.step(Direction.LEFT)                    # opposite of RIGHT
    assert game.direction == Direction.RIGHT
    assert game.head == Point(11, 10) and not game.game_over


def test_relative_actions_are_clockwise():
    assert SnakeGame.relative_to_absolute(Direction.UP, 0) == Direction.UP
    assert SnakeGame.relative_to_absolute(Direction.UP, 1) == Direction.RIGHT
    assert SnakeGame.relative_to_absolute(Direction.UP, 2) == Direction.LEFT
    assert SnakeGame.relative_to_absolute(Direction.LEFT, 1) == Direction.UP
    with pytest.raises(ValueError):
        SnakeGame.relative_to_absolute(Direction.UP, 3)


def test_absolute_to_relative_round_trip():
    for current in Direction:
        for action in (0, 1, 2):
            desired = SnakeGame.relative_to_absolute(current, action)
            assert SnakeGame.absolute_to_relative(current, desired) == action


@pytest.mark.parametrize("body,direction", [
    ([(19, 5), (18, 5), (17, 5)], Direction.RIGHT),    # right wall
    ([(0, 5), (1, 5), (2, 5)], Direction.LEFT),        # left wall
    ([(5, 0), (5, 1), (5, 2)], Direction.UP),          # top wall
    ([(5, 19), (5, 18), (5, 17)], Direction.DOWN),     # bottom wall
])
def test_wall_collision(game, body, direction):
    game.set_state(body, direction, food=(10, 10))
    result = game.step(direction)
    assert result.collision == "wall" and result.game_over and game.game_over


def test_self_collision(game):
    # Head at (5,5) heading LEFT runs into body cell (4,5).
    game.set_state([(5, 5), (5, 6), (4, 6), (4, 5), (4, 4)], Direction.LEFT, food=(15, 15))
    result = game.step(Direction.LEFT)
    assert result.collision == "self"


def test_entering_the_vacating_tail_cell_is_safe(game):
    # 2x2 loop: the tail leaves (4,5) as the head arrives, so no collision.
    game.set_state([(5, 5), (5, 6), (4, 6), (4, 5)], Direction.LEFT, food=(15, 15))
    result = game.step(Direction.LEFT)
    assert result.collision is None
    assert game.head == Point(4, 5)


def test_eating_food_grows_and_scores(game):
    game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(6, 5))
    result = game.step(Direction.RIGHT)
    assert result.ate_food
    assert game.score == 1 and game.length == 4
    assert game.steps_since_food == 0
    assert game.food is not None and not game.is_body(game.food)


def test_score_accumulates(game):
    game.set_state([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(6, 5))
    game.step(Direction.RIGHT)
    game.food = Point(7, 5)
    game.step(Direction.RIGHT)
    assert game.score == 2 and game.length == 5


def test_steps_since_food_counts_up(game):
    game.step(Direction.RIGHT)
    game.step(Direction.RIGHT)
    assert game.steps_since_food == 2 and game.steps == 2


def test_food_never_spawns_on_snake():
    for seed in range(40):
        g = SnakeGame(10, 10, 3, seed=seed)
        for _ in range(5):
            g.food = g._spawn_food()
            assert g.food is not None and not g.is_body(g.food)


def test_same_seed_same_food_sequence():
    a, b = SnakeGame(seed=123), SnakeGame(seed=123)
    assert a.food == b.food
    a.reset(), b.reset()
    assert a.food == b.food


def test_win_when_board_is_full():
    g = SnakeGame(5, 5, 2, seed=0)
    path = []
    for y in range(5):
        xs = range(5) if y % 2 == 0 else range(4, -1, -1)
        path += [(x, y) for x in xs]
    # snake occupies the first 24 cells of the path, food on the last one
    g.set_state(list(reversed(path[:24])), Direction.RIGHT, food=path[24])
    result = g.step(Direction.RIGHT)
    assert result.ate_food and result.won and g.game_over
    assert g.score == 1 and g.food is None


def test_step_after_game_over_raises(game):
    game.set_state([(19, 5), (18, 5), (17, 5)], Direction.RIGHT, food=(1, 1))
    game.step(Direction.RIGHT)
    with pytest.raises(RuntimeError):
        game.step(Direction.RIGHT)


def test_reset_restores_initial_state(game):
    game.step(Direction.UP)
    game.score = 5
    game.reset()
    assert game.head == Point(10, 10) and game.score == 0 and game.steps == 0
    assert not game.game_over and game.length == 3


def test_invalid_construction():
    with pytest.raises(ValueError):
        SnakeGame(3, 3)
    with pytest.raises(ValueError):
        SnakeGame(10, 10, initial_length=9)


def test_set_state_validation(game):
    with pytest.raises(ValueError):
        game.set_state([(1, 1), (1, 1)], Direction.RIGHT, None)      # overlap
    with pytest.raises(ValueError):
        game.set_state([(50, 1)], Direction.RIGHT, None)             # out of bounds
    with pytest.raises(ValueError):
        game.set_state([(1, 1), (0, 1)], Direction.RIGHT, (1, 1))    # food on snake
