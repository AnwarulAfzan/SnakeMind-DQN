"""BFS pathfinding agent: the strong, non-learning baseline.

Each step:
  1. Breadth-first search from the head to the food, treating the body as
     walls (the tail cell counts as free because it moves away).
     BFS finds a SHORTEST path on an unweighted grid, so A* would return the
     same path length; A* is only faster on very large grids.
  2. If a path exists AND the first step does not shrink the free space we
     can still reach below the snake's length, take it.
  3. Otherwise enter "survival mode": pick the safe move with the largest
     reachable area (flood fill), which buys time until a path reopens.

This agent sees the WHOLE board, so it is a much better-informed player than
the 11-feature DQN. It is not optimal (perfect play needs Hamiltonian cycles).
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from snakemind.agents.base import BaseAgent
from snakemind.environment.game import Direction, Point, SnakeGame
from snakemind.environment.state import reachable_area


def bfs_first_step(game: SnakeGame, start: Point, goal: Point) -> Optional[Direction]:
    """Return the absolute direction of the first step on a shortest path, or None."""
    if start == goal:
        return None
    parents: dict[Point, tuple[Point, Direction]] = {}
    seen = {start}
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for direction in Direction:
            d = direction.delta
            q = Point(p.x + d.x, p.y + d.y)
            if q in seen:
                continue
            if q != goal and game.is_blocked(q, tail_moves=True):
                continue
            if q == goal and not game.in_bounds(q):
                continue
            seen.add(q)
            parents[q] = (p, direction)
            if q == goal:
                # walk back to the first step
                node = q
                while parents[node][0] != start:
                    node = parents[node][0]
                return parents[node][1]
            queue.append(q)
    return None


class PathfindingAgent(BaseAgent):
    name = "pathfinding"

    def act(self, observation: np.ndarray, game: SnakeGame) -> int:
        current = game.direction
        safe = [d for d in (current, current.turn_right(), current.turn_left())
                if not game.would_collide(d)]
        if not safe:
            return 0

        if game.food is not None:
            step = bfs_first_step(game, game.head, game.food)
            if step is not None and step in safe:
                area = reachable_area(game, game.next_head(step))
                if game.next_head(step) == game.food or area >= game.length:
                    return SnakeGame.absolute_to_relative(current, step)

        # survival mode: maximise reachable space
        best = max(safe, key=lambda d: reachable_area(game, game.next_head(d)))
        return SnakeGame.absolute_to_relative(current, best)
