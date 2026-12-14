"""Selektionsverfahren: liefern Indizes der ausgewählten Eltern."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from projekte.ga.schema import F64

IntArr = npt.NDArray[np.int64]
Selection = Callable[[F64, int, np.random.Generator, int], IntArr]


def tournament(fitness: F64, n: int, rng: np.random.Generator, k: int = 3) -> IntArr:
    """Turnierselektion: der Beste von k zufälligen Kandidaten gewinnt."""
    cand = rng.integers(0, len(fitness), size=(n, k))
    best = np.argmax(fitness[cand], axis=1)
    return cand[np.arange(n), best].astype(np.int64)


def rank_based(fitness: F64, n: int, rng: np.random.Generator, k: int = 3) -> IntArr:
    """Rangbasierte Selektion (lineares Ranking, Druck 1.7)."""
    size = len(fitness)
    ranks = np.empty(size)
    ranks[np.argsort(fitness)] = np.arange(size)
    prob = (2 - 1.7) / size + 2 * ranks * (1.7 - 1) / (size * (size - 1) + 1e-12)
    return rng.choice(size, size=n, p=prob / prob.sum()).astype(np.int64)


def roulette(fitness: F64, n: int, rng: np.random.Generator, k: int = 3) -> IntArr:
    """Roulette-Selektion (nur zur Demo: stark anfällig für Ausreißer)."""
    shifted = fitness - fitness.min() + 1e-9
    return rng.choice(len(fitness), size=n, p=shifted / shifted.sum()).astype(np.int64)


SELECTIONS: dict[str, Selection] = {"tournament": tournament, "rank": rank_based, "roulette": roulette}
