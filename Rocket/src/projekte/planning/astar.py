"""A*-Suche auf dem Belegungsraster samt Pfadglättung (reine Suche, kein Lernen)."""

from __future__ import annotations

import heapq
import math

import numpy as np
import numpy.typing as npt

from projekte.planning.occupancy_grid import OccupancyGrid

SQRT2 = math.sqrt(2.0)
NEIGHBORS = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


def astar(grid: OccupancyGrid, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    """Kürzester 8-Nachbarn-Pfad von ``start`` nach ``goal`` (Zellen) oder None."""
    gh, gw = grid.shape
    blocked = grid.blocked
    if blocked[start[1], start[0]] or blocked[goal[1], goal[0]]:
        return None

    def h(x: int, y: int) -> float:
        dx, dy = abs(x - goal[0]), abs(y - goal[1])
        return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)

    g_cost: dict[tuple[int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, float, tuple[int, int]]] = [(h(*start), 0.0, start)]
    closed: set[tuple[int, int]] = set()
    while heap:
        _, g, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return path
        closed.add(cur)
        cx, cy = cur
        for dx, dy, cost in NEIGHBORS:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < gw and 0 <= ny < gh) or blocked[ny, nx]:
                continue
            if dx != 0 and dy != 0 and (blocked[cy, nx] or blocked[ny, cx]):
                continue  # keine Ecken schneiden
            ng = g + cost
            nxt = (nx, ny)
            if ng < g_cost.get(nxt, 1e18):
                g_cost[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + h(nx, ny), ng, nxt))
    return None


def line_of_sight(grid: OccupancyGrid, a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True, wenn die Strecke a-b keine belegte Zelle schneidet."""
    steps = max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2 + 1
    for i in range(steps + 1):
        t = i / steps
        x = round(a[0] + (b[0] - a[0]) * t)
        y = round(a[1] + (b[1] - a[1]) * t)
        if grid.blocked[y, x]:
            return False
    return True


def smooth_path(grid: OccupancyGrid, cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Gierige Sichtlinien-Glättung (entfernt Zickzack)."""
    if len(cells) <= 2:
        return cells
    out = [cells[0]]
    i = 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not line_of_sight(grid, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def resample(points: npt.NDArray[np.float64], spacing: float) -> npt.NDArray[np.float64]:
    """Tastet einen Polygonzug in gleichmäßigen Abständen ab (inkl. Endpunkt)."""
    if len(points) < 2:
        return points
    seg = np.hypot(*np.diff(points, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-9:
        return points[:1]
    n = max(int(total / spacing), 1)
    s = np.linspace(0.0, total, n + 1)
    x = np.interp(s, cum, points[:, 0])
    y = np.interp(s, cum, points[:, 1])
    return np.stack([x, y], axis=1)
