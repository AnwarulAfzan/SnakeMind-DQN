"""State encoders: turn the full game into the vector the agent observes.

basic (11 features, all 0/1):
    [danger_straight, danger_right, danger_left,
     moving_left, moving_right, moving_up, moving_down,
     food_left, food_right, food_up, food_down]

flood (14 features) = basic + 3 floats in [0, 1]:
    fraction of the free board reachable from the cell straight / right / left
    of the head. This gives the agent a summary of "how much room is there if I
    go this way", which the basic state cannot see (it only sees 1 cell ahead).
"""

from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from snakemind.environment.game import Direction, Point, SnakeGame


def _relative_directions(game: SnakeGame) -> tuple[Direction, Direction, Direction]:
    d = game.direction
    return d, d.turn_right(), d.turn_left()


def basic_state(game: SnakeGame) -> np.ndarray:
    straight, right, left = _relative_directions(game)
    head, food = game.head, game.food
    d = game.direction
    features = [
        game.would_collide(straight),
        game.would_collide(right),
        game.would_collide(left),
        d == Direction.LEFT,
        d == Direction.RIGHT,
        d == Direction.UP,
        d == Direction.DOWN,
        food is not None and food.x < head.x,
        food is not None and food.x > head.x,
        food is not None and food.y < head.y,   # y grows downward: smaller y = above
        food is not None and food.y > head.y,
    ]
    return np.asarray(features, dtype=np.float32)


def reachable_area(game: SnakeGame, start: Point) -> int:
    """Count free cells reachable from `start` (BFS flood fill).

    The snake's tail is treated as free because it moves away as the snake
    advances. Returns 0 if `start` itself is blocked.
    """
    if game.is_blocked(start, tail_moves=True):
        return 0
    seen = {start}
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for direction in Direction:
            delta = direction.delta
            q = Point(p.x + delta.x, p.y + delta.y)
            if q in seen or game.is_blocked(q, tail_moves=True):
                continue
            seen.add(q)
            queue.append(q)
    return len(seen)


def flood_state(game: SnakeGame) -> np.ndarray:
    base = basic_state(game)
    free_total = max(1, game.num_cells - game.length + 1)
    extra = [reachable_area(game, game.next_head(d)) / free_total
             for d in _relative_directions(game)]
    return np.concatenate([base, np.asarray(extra, dtype=np.float32)])


STATE_ENCODERS: dict[str, tuple[Callable[[SnakeGame], np.ndarray], int]] = {
    "basic": (basic_state, 11),
    "flood": (flood_state, 14),
}


def get_state_encoder(kind: str) -> tuple[Callable[[SnakeGame], np.ndarray], int]:
    try:
        return STATE_ENCODERS[kind]
    except KeyError as exc:
        raise ValueError(f"Unknown state kind {kind!r}; choose from {sorted(STATE_ENCODERS)}") from exc
