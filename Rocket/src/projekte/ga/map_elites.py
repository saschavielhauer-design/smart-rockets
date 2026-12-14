"""MAP-Elites: Gitter über zwei Merkmale, je Zelle das beste Individuum (Qualität + Vielfalt)."""

from __future__ import annotations

import numpy as np

from projekte.ga.schema import F64


class MapElitesArchive:
    """Gitter ``bins × bins`` über Merkmale in [0, 1]² (z. B. Flugzeit × Kapselanteil)."""

    def __init__(self, bins: int, genome_len: int) -> None:
        self.bins = bins
        self.fitness = np.full((bins, bins), np.nan)
        self.genomes = np.zeros((bins, bins, genome_len))

    def update(self, features: F64, fitness: F64, genomes: F64) -> int:
        """Trägt bessere Individuen ein; gibt die Zahl neu belegter oder verbesserter Zellen zurück."""
        cell = np.clip((features * self.bins).astype(np.int64), 0, self.bins - 1)
        changed = 0
        for i in np.argsort(fitness):  # schlechtere zuerst, beste überschreiben
            r, c = cell[i, 1], cell[i, 0]
            cur = self.fitness[r, c]
            if np.isnan(cur) or fitness[i] > cur:
                self.fitness[r, c] = fitness[i]
                self.genomes[r, c] = genomes[i]
                changed += 1
        return changed

    @property
    def coverage(self) -> float:
        """Anteil belegter Zellen."""
        return float(np.isfinite(self.fitness).mean())

    def sample(self, rng: np.random.Generator, n: int) -> F64:
        """Zufällige Elite-Genome aus belegten Zellen (leer, falls das Archiv leer ist)."""
        rows, cols = np.nonzero(np.isfinite(self.fitness))
        if len(rows) == 0:
            return np.zeros((0, self.genomes.shape[2]))
        pick = rng.integers(0, len(rows), size=n)
        return self.genomes[rows[pick], cols[pick]].copy()
