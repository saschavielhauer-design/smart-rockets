"""Inselmodell: getrennte Teilpopulationen mit eigener Dynamik und Ring-Migration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from projekte.ga.genome import ORIGIN_MIGRANT, Population


@dataclass
class Island:
    """Eine Teilpopulation mit eigener Mutationsstärke und Stagnationszähler."""

    pop: Population
    rng: np.random.Generator
    mutation_scale: float = 1.0
    best_seen: float = -np.inf
    stagnant: int = 0
    boost_left: int = 0


def migrate_ring(
    sources: list[tuple[np.ndarray, np.ndarray]], new_pops: list[Population], count: int
) -> list[tuple[int, int, int]]:
    """Ring-Migration: die ``count`` Besten der Insel i ersetzen die letzten Plätze der Insel i+1.

    ``sources[i]`` = (Genome, Fitness) der bewerteten Insel i. Gibt (von, nach, Slot) zurück.
    """
    moves: list[tuple[int, int, int]] = []
    n = len(new_pops)
    if n < 2 or count <= 0:
        return moves
    for i in range(n):
        genomes, fitness = sources[i]
        best = np.argsort(-fitness)[:count]
        dst = (i + 1) % n
        for k, b in enumerate(best):
            slot = len(new_pops[dst]) - 1 - k
            new_pops[dst].genomes[slot] = genomes[b]
            new_pops[dst].origin[slot] = ORIGIN_MIGRANT
            new_pops[dst].parents[slot] = (-1, -1)
            moves.append((i, dst, slot))
    return moves
