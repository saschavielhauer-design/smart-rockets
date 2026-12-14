"""Belegungsraster eines Levels (gröber als das Kollisionsraster, optional aufgebläht)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from projekte.sim.level import CELL, Level

NAV_CELL = 8


@dataclass(frozen=True)
class OccupancyGrid:
    """Gröberes Raster: ``blocked[row, col]`` ist True, wenn die Zelle (aufgebläht) belegt ist."""

    blocked: npt.NDArray[np.bool_]
    cell: int = NAV_CELL

    @staticmethod
    def from_level(level: Level, inflate_cells: int = 0) -> OccupancyGrid:
        """Rastert das Level; ``inflate_cells`` bläht Hindernisse um n Zellen auf."""
        fine = level.static_grid()
        f = NAV_CELL // CELL
        gh, gw = fine.shape[0] // f, fine.shape[1] // f
        coarse = fine[: gh * f, : gw * f].reshape(gh, f, gw, f).any(axis=(1, 3))
        # Weltrand zählt als belegt: äußere Zellenreihe bleibt frei, wird aber aufgebläht
        blocked = coarse.copy()
        for _ in range(inflate_cells):
            grown = blocked.copy()
            grown[1:, :] |= blocked[:-1, :]
            grown[:-1, :] |= blocked[1:, :]
            grown[:, 1:] |= blocked[:, :-1]
            grown[:, :-1] |= blocked[:, 1:]
            grown[1:, 1:] |= blocked[:-1, :-1]
            grown[:-1, :-1] |= blocked[1:, 1:]
            grown[1:, :-1] |= blocked[:-1, 1:]
            grown[:-1, 1:] |= blocked[1:, :-1]
            blocked = grown
        if inflate_cells:
            blocked[:inflate_cells, :] = True
            blocked[-inflate_cells:, :] = True
            blocked[:, :inflate_cells] = True
            blocked[:, -inflate_cells:] = True
        return OccupancyGrid(blocked=blocked)

    @property
    def shape(self) -> tuple[int, int]:
        """(Zeilen, Spalten)."""
        return self.blocked.shape[0], self.blocked.shape[1]

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Weltkoordinate -> (Spalte, Zeile), auf das Raster geklemmt."""
        gh, gw = self.shape
        cx = min(max(int(x // self.cell), 0), gw - 1)
        cy = min(max(int(y // self.cell), 0), gh - 1)
        return cx, cy

    def to_world(self, cx: int, cy: int) -> tuple[float, float]:
        """Zellmitte in Weltkoordinaten."""
        return (cx + 0.5) * self.cell, (cy + 0.5) * self.cell

    def nearest_free(self, cx: int, cy: int, max_radius: int = 6) -> tuple[int, int] | None:
        """Nächste freie Zelle im Quadrat-Radius (oder None)."""
        gh, gw = self.shape
        if not self.blocked[cy, cx]:
            return cx, cy
        for r in range(1, max_radius + 1):
            best: tuple[int, int] | None = None
            best_d = 1e9
            for yy in range(max(cy - r, 0), min(cy + r + 1, gh)):
                for xx in range(max(cx - r, 0), min(cx + r + 1, gw)):
                    if not self.blocked[yy, xx]:
                        d = (xx - cx) ** 2 + (yy - cy) ** 2
                        if d < best_d:
                            best, best_d = (xx, yy), d
            if best is not None:
                return best
        return None
