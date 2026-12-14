"""Variationsoperatoren: Crossover und Mutation für reellwertige Genome."""

from projekte.ga.operators.crossover import CROSSOVERS, segment_crossover
from projekte.ga.operators.mutation import MUTATIONS

__all__ = ["CROSSOVERS", "MUTATIONS", "segment_crossover"]
