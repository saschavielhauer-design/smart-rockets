"""Individuum und Population (Genotypen als numpy-Arrays, Phänotyp = Flugspur)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from projekte.ga.schema import F64

ORIGIN_RANDOM, ORIGIN_ELITE, ORIGIN_CROSSOVER, ORIGIN_MUTANT, ORIGIN_MIGRANT = 0, 1, 2, 3, 4
ORIGIN_NAMES = ("Zufall", "Elite", "Crossover", "Mutation", "Migrant")


@dataclass
class Individual:
    """Ein Genom samt Fitness und Metadaten (für Registry, Replay und Anzeige)."""

    genome: F64
    fitness: float = float("nan")
    generation: int = 0
    parents: tuple[int, int] = (-1, -1)
    descriptor: F64 = field(default_factory=lambda: np.zeros(0))


@dataclass
class Population:
    """Teilpopulation (= Insel) in Array-Form; Zeile i ist Individuum i."""

    genomes: F64
    sigma: F64
    fitness: F64
    origin: npt.NDArray[np.int8]
    parents: npt.NDArray[np.int64]

    @staticmethod
    def new(genomes: F64) -> Population:
        """Frische Population aus Genomen."""
        n = len(genomes)
        return Population(
            genomes=genomes,
            sigma=np.ones(n),
            fitness=np.full(n, np.nan),
            origin=np.full(n, ORIGIN_RANDOM, dtype=np.int8),
            parents=np.full((n, 2), -1, dtype=np.int64),
        )

    def __len__(self) -> int:
        return len(self.genomes)

    def individual(self, i: int, generation: int = 0) -> Individual:
        """Individuum i als Objekt."""
        return Individual(
            self.genomes[i].copy(),
            float(self.fitness[i]),
            generation,
            (int(self.parents[i, 0]), int(self.parents[i, 1])),
        )


def mean_pairwise_distance(unit_genomes: F64) -> float:
    """Diversitätsmetrik: mittlere paarweise euklidische Distanz (auf [0,1] normiert, durch √G geteilt)."""
    n, g = unit_genomes.shape
    if n < 2:
        return 0.0
    sq = (unit_genomes**2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * unit_genomes @ unit_genomes.T, 0.0)
    return float(np.sqrt(d2).sum() / (n * (n - 1)) / np.sqrt(g))
