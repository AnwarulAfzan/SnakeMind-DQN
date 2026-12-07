"""State encoders."""

import numpy as np
import pytest

from snakemind.environment.game import Direction, Point, SnakeGame
from snakemind.environment.state import (STATE_ENCODERS, basic_state, flood_state,
                                         get_state_encoder, reachable_area)

DANGER_S, DANGER_R, DANGER_L = 0, 1, 2
MOVE_L, MOVE_R, MOVE_U, MOVE_D = 3, 4, 5, 6
FOOD_L, FOOD_R, FOOD_U, FOOD_D = 7, 8, 9, 10


def test_basic_state_shape_and_dtype(game):
    s = basic_state(game)
    assert s.shape == (11,) and s.dtype == np.float32
    assert set(np.unique(s)).issubset({0.0, 1.0})


def test_open_field_has_no_danger(game):
    s = basic_state(game)
    assert s[DANGER_S] == s[DANGER_R] == s[DANGER_L] == 0


def test_danger_straight_at_wall(game):
    game.set_state([(19, 5), (18, 5), (17, 5)], Direction.RIGHT, food=(3, 3))
    s = basic_state(game)
    assert s[DANGER_S] == 1 and s[DANGER_R] == 0 and s[DANGER_L] == 0


def test_danger_right_and_left_are_relative(game):
    # Heading UP along the right wall: turning right (-> RIGHT) hits the wall.
    game.set_state([(19, 10), (19, 11), (19, 12)], Direction.UP, food=(3, 3))
    s = basic_state(game)
    assert s[DANGER_R] == 1 and s[DANGER_S] == 0 and s[DANGER_L] == 0
    # Heading DOWN along the right wall: turning left (-> RIGHT) hits the wall.
    game.set_state([(19, 12), (19, 11), (19, 10)], Direction.DOWN, food=(3, 3))
    s = basic_state(game)
    assert s[DANGER_L] == 1 and s[DANGER_R] == 0


def test_danger_from_own_body(game):
    game.set_state([(5, 5), (5, 6), (4, 6), (4, 5), (4, 4)], Direction.LEFT, food=(15, 15))
    assert basic_state(game)[DANGER_S] == 1


@pytest.mark.parametrize("direction,index", [
    (Direction.LEFT, MOVE_L), (Direction.RIGHT, MOVE_R),
    (Direction.UP, MOVE_U), (Direction.DOWN, MOVE_D)])
def test_direction_is_one_hot(game, direction, index):
    game.set_state([(10, 10)], direction, food=(1, 1))
    s = basic_state(game)
    assert s[MOVE_L:MOVE_D + 1].sum() == 1 and s[index] == 1


def test_food_direction_flags(game):
    game.set_state([(10, 10), (9, 10), (8, 10)], Direction.RIGHT, food=(5, 2))
    s = basic_state(game)
    assert (s[FOOD_L], s[FOOD_R], s[FOOD_U], s[FOOD_D]) == (1, 0, 1, 0)
    game.food = Point(15, 18)
    s = basic_state(game)
    assert (s[FOOD_L], s[FOOD_R], s[FOOD_U], s[FOOD_D]) == (0, 1, 0, 1)


def test_food_in_same_row_sets_only_horizontal_flag(game):
    game.set_state([(10, 10), (9, 10), (8, 10)], Direction.RIGHT, food=(15, 10))
    s = basic_state(game)
    assert s[FOOD_R] == 1 and s[FOOD_U] == 0 and s[FOOD_D] == 0


def test_flood_state_shape_and_range(game):
    s = flood_state(game)
    assert s.shape == (14,)
    assert np.all(s[11:] >= 0) and np.all(s[11:] <= 1)
    assert np.allclose(s[:11], basic_state(game))


def test_reachable_area_zero_for_blocked_cell(game):
    game.set_state([(19, 5), (18, 5), (17, 5)], Direction.RIGHT, food=(3, 3))
    assert reachable_area(game, game.next_head(Direction.RIGHT)) == 0     # wall


def test_reachable_area_open_board(game):
    area = reachable_area(game, game.next_head(game.direction))
    assert area == game.num_cells - game.length + 1      # everything but body (tail is free)


def test_flood_detects_enclosed_pocket():
    g = SnakeGame(10, 10, 3, seed=0)
    # The body walls off the 2x2 corner pocket {(0,0),(1,0),(0,1),(1,1)}.
    # The tail (3,0) is outside the pocket, so the wall really is closed.
    g.set_state([(0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (3, 0)], Direction.UP, food=(8, 8))
    assert reachable_area(g, g.next_head(Direction.UP)) == 4          # straight: into the pocket
    assert reachable_area(g, g.next_head(Direction.RIGHT)) == 0       # body
    free_total = g.num_cells - g.length + 1
    assert flood_state(g)[11] == 4 / free_total


def test_encoder_registry():
    for kind, (fn, dim) in STATE_ENCODERS.items():
        g = SnakeGame(seed=1)
        assert fn(g).shape == (dim,)
    with pytest.raises(ValueError):
        get_state_encoder("nope")
