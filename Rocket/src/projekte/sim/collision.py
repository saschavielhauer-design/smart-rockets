"""Kollisionsabfragen: statisches Raster, bewegliche Hindernisse und Laser."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from projekte.sim.level import CELL, Level

F64 = npt.NDArray[np.float64]
BoolArr = npt.NDArray[np.bool_]


def static_blocked(level: Level, x: F64, y: F64) -> BoolArr:
    """True, wo (x, y) in einer Wand liegt oder außerhalb der Welt."""
    grid = level.static_grid()
    gh, gw = grid.shape
    ix = np.floor(x / CELL).astype(np.int64)
    iy = np.floor(y / CELL).astype(np.int64)
    out = (ix < 0) | (ix >= gw) | (iy < 0) | (iy >= gh)
    hit = grid[np.clip(iy, 0, gh - 1), np.clip(ix, 0, gw - 1)]
    return hit | out


def in_rect(x: F64, y: F64, rx: float, ry: float, rw: float, rh: float) -> BoolArr:
    """Punkt-in-Rechteck, vektorisiert."""
    return (x >= rx) & (x <= rx + rw) & (y >= ry) & (y <= ry + rh)


def mover_rect(level: Level, idx: int, t: float) -> tuple[float, float, float, float]:
    """Rechteck (x, y, w, h) des Movers ``idx`` zur Zeit ``t``."""
    m = level.movers[idx]
    arg = 2.0 * np.pi * t / m.period + m.phase
    s = float(np.sin(arg))
    return (m.cx + m.ax * s - m.w / 2, m.cy + m.ay * s - m.h / 2, m.w, m.h)


def laser_active(level: Level, idx: int, t: float) -> bool:
    """True, wenn der Laser ``idx`` zur Zeit ``t`` eingeschaltet ist."""
    lz = level.lasers[idx]
    return ((t / lz.period + lz.phase) % 1.0) < lz.duty


def dynamic_blocked(level: Level, t: float, x: F64, y: F64) -> BoolArr:
    """True, wo (x, y) in einem Mover oder einem aktiven Laser liegt (beliebige Array-Form)."""
    hit = np.zeros(x.shape, dtype=bool)
    for i in range(len(level.movers)):
        rx, ry, rw, rh = mover_rect(level, i, t)
        hit |= in_rect(x, y, rx, ry, rw, rh)
    for i, lz in enumerate(level.lasers):
        if laser_active(level, i, t):
            hit |= in_rect(x, y, lz.x, lz.y, lz.w, lz.h)
    return hit
