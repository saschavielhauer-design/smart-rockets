"""Navigationsdaten je Level: Zielreihenfolge, A*-Wegpunkte und Distanzfelder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from projekte.planning.astar import astar, resample, smooth_path
from projekte.planning.distance_field import distance_field
from projekte.planning.occupancy_grid import OccupancyGrid
from projekte.sim.level import Level

APPROACH_HEIGHT = 110.0
PATH_SPACING = 12.0
INFLATE_CELLS = 2
F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]


def approach_point(level: Level) -> tuple[float, float]:
    """Punkt über der Plattformmitte, auf den der Autopilot zuerst zufliegt."""
    p = level.platform
    return p.x + p.w / 2, p.y - APPROACH_HEIGHT


@dataclass(frozen=True)
class LevelNav:
    """Alle aus dem Level ableitbaren Navigationsdaten (unabhängig vom Genom)."""

    targets: tuple[tuple[float, float], ...]  # Checkpoints, dann Anflugpunkt
    fields: F32  # (n_targets, rows, cols)
    seg_len: F64
    cum: F64
    total: float
    path: F64  # dichte Wegpunkte start -> alle Ziele
    cell: int

    def progress(self, stage: npt.NDArray[np.int_], x: F64, y: F64) -> F64:
        """Fortschritt entlang des Parcours in Pixeln (0 .. total)."""
        k = np.minimum(stage, len(self.targets) - 1)
        gh, gw = self.fields.shape[1], self.fields.shape[2]
        cx = np.clip((x // self.cell).astype(np.int64), 0, gw - 1)
        cy = np.clip((y // self.cell).astype(np.int64), 0, gh - 1)
        remaining = self.fields[k, cy, cx].astype(np.float64)
        done = np.clip(self.seg_len[k] - remaining, 0.0, self.seg_len[k])
        return self.cum[k] + done


_NAV_CACHE: dict[str, LevelNav] = {}


def get_nav(level: Level) -> LevelNav:
    """Berechnet (oder holt aus dem Cache) die Navigationsdaten; wirft ValueError, wenn unlösbar."""
    nav = _NAV_CACHE.get(level.key)
    if nav is None:
        nav = build_nav(level)
        if len(_NAV_CACHE) > 256:
            _NAV_CACHE.clear()
        _NAV_CACHE[level.key] = nav
    return nav


def build_nav(level: Level) -> LevelNav:
    """Plant den Weg start -> Checkpoints -> Anflugpunkt und baut die Distanzfelder."""
    raw = OccupancyGrid.from_level(level, inflate_cells=0)
    inflated = OccupancyGrid.from_level(level, inflate_cells=INFLATE_CELLS)
    targets = (*tuple((c.x, c.y) for c in level.checkpoints), approach_point(level))
    waypoints: list[tuple[float, float]] = [level.start]
    fields = []
    seg_len = []
    prev = level.start
    pieces: list[F64] = []
    for tx, ty in targets:
        a = inflated.nearest_free(*inflated.to_cell(*prev))
        b = inflated.nearest_free(*inflated.to_cell(tx, ty))
        if a is None or b is None:
            raise ValueError(f"Level {level.name}: Start oder Ziel liegt in einer Wand")
        cells = astar(inflated, a, b)
        if cells is None:
            raise ValueError(f"Level {level.name}: kein Weg zu Ziel ({tx:.0f}, {ty:.0f})")
        cells = smooth_path(inflated, cells)
        pts = np.array([prev, *[inflated.to_world(*c) for c in cells[1:-1]], (tx, ty)])
        pieces.append(resample(pts, PATH_SPACING))
        goal_cell = raw.nearest_free(*raw.to_cell(tx, ty))
        assert goal_cell is not None
        field = distance_field(raw, goal_cell)
        fields.append(field)
        sx, sy = raw.to_cell(*prev)
        seg_len.append(float(field[sy, sx]))
        waypoints.append((tx, ty))
        prev = (tx, ty)
    seg = np.array(seg_len, dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
    path = np.concatenate([p if i == 0 else p[1:] for i, p in enumerate(pieces)])
    return LevelNav(
        targets=targets,
        fields=np.stack(fields),
        seg_len=seg,
        cum=cum,
        total=float(seg.sum()),
        path=path,
        cell=raw.cell,
    )
