"""Distanzfeld per Dijkstra: Wegdistanz (nicht Luftlinie) zum Ziel über das Belegungsraster."""

from __future__ import annotations

import heapq

import numpy as np
import numpy.typing as npt

from projekte.planning.astar import NEIGHBORS
from projekte.planning.occupancy_grid import OccupancyGrid


def distance_field(grid: OccupancyGrid, goal: tuple[int, int]) -> npt.NDArray[np.float32]:
    """Wegdistanz in Pixeln von jeder freien Zelle zum Ziel; belegte Zellen erben den Nachbarwert."""
    gh, gw = grid.shape
    blocked = grid.blocked
    dist = np.full((gh, gw), np.inf, dtype=np.float64)
    dist[goal[1], goal[0]] = 0.0
    heap: list[tuple[float, int, int]] = [(0.0, goal[0], goal[1])]
    while heap:
        d, cx, cy = heapq.heappop(heap)
        if d > dist[cy, cx]:
            continue
        for dx, dy, cost in NEIGHBORS:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < gw and 0 <= ny < gh) or blocked[ny, nx]:
                continue
            nd = d + cost
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                heapq.heappush(heap, (nd, nx, ny))
    dist *= grid.cell
    # Belegte Zellen (Rocket knapp an der Wand) bekommen den Wert der besten Nachbarzelle
    for _ in range(3):
        if not np.isinf(dist[blocked]).any():
            break
        padded = np.pad(dist, 1, constant_values=np.inf)
        stack = [padded[1 + dy : 1 + dy + gh, 1 + dx : 1 + dx + gw] for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        best = np.min(np.stack(stack), axis=0) + grid.cell
        fill = blocked & np.isinf(dist)
        dist[fill] = best[fill]
    dist[np.isinf(dist)] = 1e6
    return dist.astype(np.float32)
