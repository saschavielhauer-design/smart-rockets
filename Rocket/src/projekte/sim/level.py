"""Level-Datenmodell, TOML-Ein-/Ausgabe und Rasterung der statischen Wände."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import tomli_w

CELL = 4  # Kantenlänge einer Kollisionszelle in Pixeln
Poly = tuple[tuple[float, float], ...]
BoolGrid = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Circle:
    """Kreis (Checkpoint oder Treibstoffkapsel)."""

    x: float
    y: float
    r: float = 30.0


@dataclass(frozen=True)
class Platform:
    """Landeplattform; ``y`` ist die Oberkante."""

    x: float
    y: float
    w: float = 90.0
    h: float = 12.0


@dataclass(frozen=True)
class Mover:
    """Bewegliches Hindernis auf einer Sinusbahn (deterministisch über die Zeit)."""

    cx: float
    cy: float
    w: float
    h: float
    ax: float = 0.0
    ay: float = 0.0
    period: float = 4.0
    phase: float = 0.0


@dataclass(frozen=True)
class Wind:
    """Windzone mit konstanter Beschleunigung."""

    x: float
    y: float
    w: float
    h: float
    fx: float = 0.0
    fy: float = 0.0


@dataclass(frozen=True)
class Laser:
    """Laserschranke, die nach einem Zeitplan an- und ausgeht."""

    x: float
    y: float
    w: float
    h: float
    period: float = 4.0
    duty: float = 0.5
    phase: float = 0.0


@dataclass(frozen=True)
class Well:
    """Gravitationsquelle: zieht Raketen im Radius an."""

    x: float
    y: float
    strength: float = 60.0
    radius: float = 200.0


@dataclass(frozen=True)
class Level:
    """Vollständige, unveränderliche Beschreibung eines Levels."""

    name: str
    start: tuple[float, float]
    platform: Platform
    walls: tuple[Poly, ...] = ()
    checkpoints: tuple[Circle, ...] = ()
    capsules: tuple[Circle, ...] = ()
    movers: tuple[Mover, ...] = ()
    winds: tuple[Wind, ...] = ()
    lasers: tuple[Laser, ...] = ()
    wells: tuple[Well, ...] = ()
    width: int = 1000
    height: int = 640
    par_time: float = 30.0
    time_limit: float = 60.0
    seed: int = -1
    key: str = field(init=False, repr=False, compare=False, default="")

    def __post_init__(self) -> None:
        digest = hashlib.sha1(json.dumps(_canonical(self.to_dict()), sort_keys=True).encode()).hexdigest()[:16]
        object.__setattr__(self, "key", digest)

    @property
    def grid_shape(self) -> tuple[int, int]:
        """(Zeilen, Spalten) des Kollisionsrasters."""
        return self.height // CELL, self.width // CELL

    def static_grid(self) -> BoolGrid:
        """Gibt das (gecachte) Kollisionsraster der statischen Wände zurück."""
        grid = _GRID_CACHE.get(self.key)
        if grid is None:
            grid = rasterize_walls(self)
            if len(_GRID_CACHE) > 512:
                _GRID_CACHE.clear()
            _GRID_CACHE[self.key] = grid
        return grid

    def to_dict(self) -> dict[str, Any]:
        """Wandelt das Level in ein TOML-taugliches Dictionary um."""
        d = asdict(self)
        d.pop("key", None)
        d["start"] = list(self.start)
        d["walls"] = [[list(p) for p in poly] for poly in self.walls]
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Level:
        """Baut ein Level aus einem Dictionary (z. B. aus TOML)."""
        return Level(
            name=str(d["name"]),
            start=(float(d["start"][0]), float(d["start"][1])),
            platform=Platform(**d["platform"]),
            walls=tuple(tuple((float(p[0]), float(p[1])) for p in poly) for poly in d.get("walls", [])),
            checkpoints=tuple(Circle(**c) for c in d.get("checkpoints", [])),
            capsules=tuple(Circle(**c) for c in d.get("capsules", [])),
            movers=tuple(Mover(**m) for m in d.get("movers", [])),
            winds=tuple(Wind(**w) for w in d.get("winds", [])),
            lasers=tuple(Laser(**w) for w in d.get("lasers", [])),
            wells=tuple(Well(**w) for w in d.get("wells", [])),
            width=int(d.get("width", 1000)),
            height=int(d.get("height", 640)),
            par_time=float(d.get("par_time", 30.0)),
            time_limit=float(d.get("time_limit", 60.0)),
            seed=int(d.get("seed", -1)),
        )


def _canonical(obj: Any) -> Any:
    """Vereinheitlicht Zahlen (int → float), damit ein TOML-Roundtrip denselben Schlüssel ergibt."""
    if isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int | float):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _canonical(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_canonical(v) for v in obj]
    return obj


_GRID_CACHE: dict[str, BoolGrid] = {}


def rasterize_walls(level: Level) -> BoolGrid:
    """Rastert alle Wand-Polygone (Even-Odd-Regel) in ein bool-Raster."""
    gh, gw = level.grid_shape
    xs = (np.arange(gw) + 0.5) * CELL
    ys = (np.arange(gh) + 0.5) * CELL
    cx, cy = np.meshgrid(xs, ys)
    grid = np.zeros((gh, gw), dtype=bool)
    for poly in level.walls:
        grid |= polygon_mask(poly, cx, cy)
    return grid


def polygon_mask(poly: Poly, cx: npt.NDArray[np.float64], cy: npt.NDArray[np.float64]) -> BoolGrid:
    """Even-Odd-Punkt-in-Polygon-Test, vektorisiert über Koordinatenraster."""
    inside = np.zeros(cx.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if y1 == y2:
            continue
        crosses = (y1 > cy) != (y2 > cy)
        x_int = (x2 - x1) * (cy - y1) / (y2 - y1) + x1
        inside ^= crosses & (cx < x_int)
    return inside


def load_level(path: str | Path) -> Level:
    """Lädt ein Level aus einer TOML-Datei."""
    with open(path, "rb") as fh:
        return Level.from_dict(tomllib.load(fh))


def save_level(level: Level, path: str | Path) -> None:
    """Speichert ein Level als TOML-Datei."""
    with open(path, "wb") as fh:
        tomli_w.dump(level.to_dict(), fh)


def rect_poly(x: float, y: float, w: float, h: float) -> Poly:
    """Rechteck als Polygon."""
    return ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
