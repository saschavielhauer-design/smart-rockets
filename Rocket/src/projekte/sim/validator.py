"""Validator: prüft per A*, ob ein Level (statisch) lösbar ist."""

from __future__ import annotations

from dataclasses import dataclass

from projekte.planning.nav import get_nav
from projekte.planning.occupancy_grid import OccupancyGrid
from projekte.sim.level import Level


@dataclass(frozen=True)
class ValidationReport:
    """Ergebnis der Prüfung."""

    ok: bool
    reason: str = ""
    path_length: float = 0.0


def validate_level(level: Level) -> ValidationReport:
    """Ein Level ist gültig, wenn alle Ziele der Reihe nach über freie Zellen erreichbar sind."""
    if not (0 < level.start[0] < level.width and 0 < level.start[1] < level.height):
        return ValidationReport(False, "Start außerhalb der Welt")
    p = level.platform
    if p.x < 0 or p.x + p.w > level.width:
        return ValidationReport(False, "Plattform außerhalb der Welt")
    inflated = OccupancyGrid.from_level(level, inflate_cells=2)
    for c in [*level.checkpoints, *level.capsules]:
        cx, cy = inflated.to_cell(c.x, c.y)
        if inflated.blocked[cy, cx]:
            return ValidationReport(False, f"Objekt ({c.x:.0f}, {c.y:.0f}) liegt in einer Wand")
    try:
        nav = get_nav(level)
    except ValueError as exc:
        return ValidationReport(False, str(exc))
    if nav.total > 5000:
        return ValidationReport(False, "Weg unplausibel lang")
    return ValidationReport(True, "", nav.total)
