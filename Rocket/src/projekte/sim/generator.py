"""Prozeduraler Level-Generator: Seed + Schwierigkeit -> validiertes Level."""

from __future__ import annotations

import functools

import numpy as np

from projekte.rng import STREAM_GENERATOR, make_rng
from projekte.sim.level import (
    Circle,
    Laser,
    Level,
    Mover,
    Platform,
    Well,
    Wind,
    rect_poly,
)
from projekte.sim.validator import validate_level

LEVEL_SETS: dict[str, range] = {
    "train": range(0, 1000),
    "validation": range(1000, 1200),
    "test": range(2000, 2200),
}
FLOOR_Y = 600.0
MAX_ATTEMPTS = 40


def seed_difficulty(seed: int) -> float:
    """Feste, gleichmäßig verteilte Schwierigkeit in [0, 1] je Seed (Goldener-Schnitt-Folge)."""
    return float((seed * 0.6180339887498949) % 1.0)


def _build(seed: int, difficulty: float, attempt: int) -> Level:
    rng = make_rng(seed, STREAM_GENERATOR, attempt)
    d = float(np.clip(difficulty, 0.0, 1.0))
    start = (float(rng.uniform(60, 140)), float(rng.uniform(60, 220)))
    plat_x = float(rng.uniform(640, 880))
    platform = Platform(plat_x, FLOOR_Y - 12.0, 90.0, 12.0)
    walls = [rect_poly(0, FLOOR_Y, 1000, 40)]
    n_bar = 1 + round(d * 3) if d > 0.1 else 0
    gap = float(np.interp(d, [0, 1], [240, 125]))
    xs: list[float] = []
    gaps: list[tuple[float, float]] = []
    if n_bar:
        span = (plat_x - 40) - 230
        for i in range(n_bar):
            bx = 230 + (i + 0.5) * span / n_bar + float(rng.uniform(-25, 25))
            gy = float(rng.uniform(170, 450))
            xs.append(bx)
            gaps.append((bx, gy))
            top_h = gy - gap / 2
            bot_y = gy + gap / 2
            walls.append(rect_poly(bx - 22, 0, 44, top_h))
            walls.append(rect_poly(bx - 22, bot_y, 44, FLOOR_Y - bot_y))
    for _ in range(int(rng.integers(0, 1 + int(2 * d) + 1))):  # frei schwebende Blöcke
        bx = float(rng.uniform(260, plat_x - 120))
        by = float(rng.uniform(120, 480))
        if all(abs(bx - x) > 140 for x in xs):
            w, h = float(rng.uniform(50, 110)), float(rng.uniform(40, 90))
            walls.append(rect_poly(bx, by, w, h))
    cps = tuple(Circle(bx, gy, 34.0) for (bx, gy) in gaps[: max(1, (n_bar + 1) // 2)] if d > 0.25)
    caps = []
    for _ in range(1 + int(2 * d)):
        caps.append(Circle(float(rng.uniform(220, plat_x)), float(rng.uniform(100, 520)), 12.0))
    movers: list[Mover] = []
    for _ in range(int(d * 2.5 * rng.random())):
        mx = float(rng.uniform(260, plat_x - 100))
        if all(abs(mx - x) > 110 for x in xs):
            movers.append(
                Mover(
                    mx,
                    float(rng.uniform(200, 400)),
                    70,
                    18,
                    0,
                    float(rng.uniform(70, 130)),
                    float(rng.uniform(3, 6)),
                    float(rng.uniform(0, 6.28)),
                )
            )
    winds: list[Wind] = []
    if d > 0.3 and rng.random() < 0.7:
        wx = float(rng.uniform(250, plat_x - 200))
        winds.append(Wind(wx, 80, 200, 400, float(rng.choice([-1, 1]) * rng.uniform(25, 55) * d), 0.0))
    lasers: list[Laser] = []
    if d > 0.55 and rng.random() < 0.6:
        lx = float(rng.uniform(300, plat_x - 120))
        if all(abs(lx - x) > 100 for x in xs):
            lasers.append(Laser(lx, float(rng.uniform(150, 300)), 6, 210, 4.0, 0.55, float(rng.random())))
    wells: list[Well] = []
    if d > 0.6 and rng.random() < 0.6:
        wells.append(Well(float(rng.uniform(350, plat_x - 100)), float(rng.uniform(150, 450)), 55.0, 190.0))
    base = Level(
        name=f"gen-{seed}",
        start=start,
        platform=platform,
        walls=tuple(walls),
        checkpoints=cps,
        capsules=tuple(caps),
        movers=tuple(movers),
        winds=tuple(winds),
        lasers=tuple(lasers),
        wells=tuple(wells),
        seed=seed,
    )
    rep = validate_level(base)
    if not rep.ok:
        raise ValueError(rep.reason)
    par = rep.path_length / 85.0 + 6.0
    return Level(
        **{
            **{f: getattr(base, f) for f in base.__dataclass_fields__ if f != "key"},
            "par_time": round(par, 1),
            "time_limit": round(max(35.0, par * 2.2), 1),
        }
    )


@functools.lru_cache(maxsize=2048)
def generate_level(seed: int, difficulty: float | None = None) -> Level:
    """Erzeugt ein lösbares Level; unlösbare Versuche werden verworfen (deterministisch)."""
    diff = seed_difficulty(seed) if difficulty is None else difficulty
    last: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            return _build(seed, diff, attempt)
        except ValueError as exc:
            last = exc
    raise RuntimeError(f"Kein lösbares Level für Seed {seed}: {last}")


def level_set(name: str) -> range:
    """Seed-Bereich eines festen Level-Sets (train, validation, test)."""
    return LEVEL_SETS[name]
