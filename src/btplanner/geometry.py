"""Grid path planning (A*) shared by the verifier and the simulator's navigation stack."""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from functools import lru_cache

from btplanner.world import Cell, World

NEAR_OBSTACLE_COST = 2.0


def _near_obstacle(world: World, cell: Cell) -> bool:
    x, y = cell
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            n = (x + dx, y + dy)
            if (dx or dy) and (world.is_obstacle(n) or not world.in_bounds(n)):
                return True
    return False


def astar(world: World, start: Cell, goal: Cell, blocked: Iterable[Cell] = ()) -> list[Cell] | None:
    """4-connected A* over free cells. ``blocked`` cells (e.g. avoid zones) are impassable,
    except the start cell. Cells next to obstacles cost more, so paths keep to corridor centres
    when that is cheap. Returns the cell path including start and goal, or None."""
    return _astar_cached(world_key(world), start, goal, frozenset(blocked))


_WORLDS: dict[int, World] = {}


def world_key(world: World) -> int:
    _WORLDS[id(world)] = world
    return id(world)


@lru_cache(maxsize=4096)
def _astar_cached(wid: int, start: Cell, goal: Cell, blocked: frozenset[Cell]) -> list[Cell] | None:
    world = _WORLDS[wid]

    def passable(c: Cell) -> bool:
        return world.in_bounds(c) and not world.is_obstacle(c) and (c not in blocked or c == start)

    if not passable(goal) or not world.in_bounds(start):
        return None
    if start == goal:
        return [start]
    open_heap: list[tuple[float, int, Cell]] = [(0.0, 0, start)]
    g: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell] = {}
    counter = 0
    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cur[0] + dx, cur[1] + dy)
            if not passable(nxt):
                continue
            step = 1.0 + (NEAR_OBSTACLE_COST if _near_obstacle(world, nxt) else 0.0)
            ng = g[cur] + step
            if ng < g.get(nxt, float("inf")):
                g[nxt] = ng
                parent[nxt] = cur
                counter += 1
                h = abs(nxt[0] - goal[0]) + abs(nxt[1] - goal[1])
                heapq.heappush(open_heap, (ng + h, counter, nxt))
    return None


def path_length(path: list[Cell]) -> int:
    """Number of cell moves."""
    return max(0, len(path) - 1)
