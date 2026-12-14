"""Planung: A*, Distanzfeld, Fortschritt."""

import numpy as np

from projekte.planning.nav import get_nav
from projekte.sim.generator import generate_level


def test_progress_is_monotone_along_path_and_bounded() -> None:
    level = generate_level(7)
    nav = get_nav(level)
    sx, sy = level.start
    p0 = nav.progress(np.zeros(1, dtype=int), np.array([sx]), np.array([sy]))
    assert 0.0 <= float(p0[0]) <= 1.0
    px, py = level.platform.x + level.platform.w / 2, level.platform.y - 5
    stage = np.full(1, len(level.checkpoints), dtype=int)
    p1 = nav.progress(stage, np.array([px]), np.array([py]))
    assert float(p1[0]) > float(p0[0])


def test_nav_cache_returns_same_object() -> None:
    level = generate_level(9)
    assert get_nav(level) is get_nav(level)
