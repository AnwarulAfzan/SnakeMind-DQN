"""Pure Snake game rules.

This module knows nothing about Pygame, neural networks or Gymnasium. That
separation is deliberate: the same rules are used by headless training, the
human game, the baseline agents and the unit tests.

Coordinate system: (x, y) with x growing to the right and y growing DOWN,
which matches screen coordinates. The top-left cell is (0, 0).
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, NamedTuple, Optional


class Point(NamedTuple):
    x: int
    y: int


class Direction(IntEnum):
    """Absolute directions listed CLOCKWISE, so +1 is a right turn and -1 a left turn."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @property
    def delta(self) -> Point:
        return _DELTAS[self]

    def turn_right(self) -> "Direction":
        return Direction((self + 1) % 4)

    def turn_left(self) -> "Direction":
        return Direction((self - 1) % 4)

    def opposite(self) -> "Direction":
        return Direction((self + 2) % 4)


_DELTAS = {
    Direction.UP: Point(0, -1),
    Direction.RIGHT: Point(1, 0),
    Direction.DOWN: Point(0, 1),
    Direction.LEFT: Point(-1, 0),
}


@dataclass(frozen=True)
class StepResult:
    """What happened during one game tick."""

    ate_food: bool
    collision: Optional[str]   # None, "wall" or "self"
    won: bool                  # board completely filled
    distance_before: int       # Manhattan distance head->food before moving
    distance_after: int        # ... and after moving (before new food spawns)

    @property
    def game_over(self) -> bool:
        return self.collision is not None or self.won


class SnakeGame:
    """Grid-based Snake game logic.

    The snake body is stored head-first in a deque, plus a set for O(1)
    occupancy checks (important: collision checks run every step).
    """

    def __init__(self, width: int = 20, height: int = 20, initial_length: int = 3,
                 seed: Optional[int] = None) -> None:
        if width < 5 or height < 5:
            raise ValueError("Grid must be at least 5x5.")
        if initial_length < 1 or initial_length > width // 2:
            raise ValueError("initial_length must fit inside half the grid width.")
        self.width = width
        self.height = height
        self.initial_length = initial_length
        self.rng = random.Random(seed)

        self.body: deque[Point] = deque()
        self._occupied: set[Point] = set()
        self.direction = Direction.RIGHT
        self.food: Optional[Point] = None
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.game_over = False
        self.reset()

    # ------------------------------------------------------------------ setup
    def seed(self, seed: Optional[int]) -> None:
        self.rng = random.Random(seed)

    def reset(self) -> None:
        """Place a horizontal snake in the centre, heading right, and spawn food."""
        cx, cy = self.width // 2, self.height // 2
        self.body = deque(Point(cx - i, cy) for i in range(self.initial_length))
        self._occupied = set(self.body)
        self.direction = Direction.RIGHT
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.game_over = False
        self.food = self._spawn_food()

    def set_state(self, body: Iterable[tuple[int, int]], direction: Direction,
                  food: Optional[tuple[int, int]]) -> None:
        """Place the game in an exact configuration (used by tests and demos)."""
        body_points = [Point(*p) for p in body]
        if not body_points:
            raise ValueError("Snake body cannot be empty.")
        if len(set(body_points)) != len(body_points):
            raise ValueError("Snake body overlaps itself.")
        for p in body_points:
            if not self.in_bounds(p):
                raise ValueError(f"Body point {p} is outside the grid.")
        self.body = deque(body_points)
        self._occupied = set(body_points)
        self.direction = Direction(direction)
        self.food = Point(*food) if food is not None else None
        if self.food is not None and self.food in self._occupied:
            raise ValueError("Food cannot be placed on the snake.")
        self.game_over = False

    # --------------------------------------------------------------- queries
    @property
    def head(self) -> Point:
        return self.body[0]

    @property
    def tail(self) -> Point:
        return self.body[-1]

    @property
    def length(self) -> int:
        return len(self.body)

    @property
    def num_cells(self) -> int:
        return self.width * self.height

    def in_bounds(self, p: Point) -> bool:
        return 0 <= p.x < self.width and 0 <= p.y < self.height

    def is_body(self, p: Point) -> bool:
        return p in self._occupied

    def next_head(self, direction: Direction) -> Point:
        d = direction.delta
        return Point(self.head.x + d.x, self.head.y + d.y)

    def is_blocked(self, p: Point, tail_moves: bool = True) -> bool:
        """True if the head entering cell p would die.

        tail_moves=True models the real rule: if the snake does not eat this
        step, its tail leaves the tail cell, so entering it is safe.
        """
        if not self.in_bounds(p):
            return True
        if p not in self._occupied:
            return False
        if tail_moves and p == self.tail and p != self.food and self.length > 1:
            return False
        return True

    def would_collide(self, direction: Direction) -> bool:
        """Would moving one step in `direction` end the game?"""
        target = self.next_head(direction)
        eats = target == self.food
        return self.is_blocked(target, tail_moves=not eats)

    def free_cells(self) -> list[Point]:
        return [Point(x, y) for y in range(self.height) for x in range(self.width)
                if Point(x, y) not in self._occupied]

    @staticmethod
    def manhattan(a: Point, b: Point) -> int:
        return abs(a.x - b.x) + abs(a.y - b.y)

    # ----------------------------------------------------------------- logic
    def _spawn_food(self) -> Optional[Point]:
        """Pick a uniformly random free cell. Returns None if the board is full."""
        free = self.free_cells()
        if not free:
            return None
        return self.rng.choice(free)

    def step(self, direction: Optional[Direction] = None) -> StepResult:
        """Advance the game one tick in an ABSOLUTE direction.

        A request to reverse straight into the neck is ignored (the snake keeps
        its current direction), as in the classic game.
        """
        if self.game_over:
            raise RuntimeError("step() called on a finished game; call reset() first.")
        if direction is not None:
            direction = Direction(direction)
            if not (self.length > 1 and direction == self.direction.opposite()):
                self.direction = direction

        food_before = self.food
        dist_before = self.manhattan(self.head, food_before) if food_before else 0
        new_head = self.next_head(self.direction)
        self.steps += 1
        self.steps_since_food += 1

        # --- wall collision
        if not self.in_bounds(new_head):
            self.game_over = True
            return StepResult(False, "wall", False, dist_before, dist_before)

        eats = new_head == self.food
        # --- self collision (the tail cell is free unless we grow this step)
        if self.is_blocked(new_head, tail_moves=not eats):
            self.game_over = True
            return StepResult(False, "self", False, dist_before, dist_before)

        # --- move: add new head, drop tail unless we ate
        if not eats:
            old_tail = self.body.pop()
            self._occupied.discard(old_tail)
        self.body.appendleft(new_head)
        self._occupied.add(new_head)
        dist_after = self.manhattan(new_head, food_before) if food_before else 0

        won = False
        if eats:
            self.score += 1
            self.steps_since_food = 0
            self.food = self._spawn_food()
            if self.food is None:      # snake fills the whole board
                won = True
                self.game_over = True
        return StepResult(eats, None, won, dist_before, dist_after)

    # ------------------------------------------------------ relative actions
    @staticmethod
    def relative_to_absolute(current: Direction, action: int) -> Direction:
        """Map a relative action (0=straight, 1=right, 2=left) to a direction."""
        if action == 0:
            return current
        if action == 1:
            return current.turn_right()
        if action == 2:
            return current.turn_left()
        raise ValueError(f"Invalid relative action {action}; expected 0, 1 or 2.")

    @staticmethod
    def absolute_to_relative(current: Direction, desired: Direction) -> int:
        """Map a desired absolute direction to a relative action.

        Reversing is impossible, so it maps to 'straight' (0).
        """
        if desired == current.turn_right():
            return 1
        if desired == current.turn_left():
            return 2
        return 0
