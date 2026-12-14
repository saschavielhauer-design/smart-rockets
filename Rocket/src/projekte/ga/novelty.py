"""Novelty Search: bewertet Verhalten nach Neuheit statt nach Zielnähe (gegen täuschende Level)."""

from __future__ import annotations

import numpy as np

from projekte.ga.schema import F64


class NoveltyArchive:
    """Archiv bisher gesehener Verhaltensdeskriptoren."""

    def __init__(self, k: int = 8, capacity: int = 2000) -> None:
        self.k = k
        self.capacity = capacity
        self.items: F64 = np.zeros((0, 0))

    def novelty(self, desc: F64) -> F64:
        """Mittlere Distanz zu den k nächsten Nachbarn in Archiv und aktueller Population."""
        ref = desc if self.items.size == 0 else np.concatenate([self.items, desc])
        d = np.sqrt(((desc[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2))
        k = min(self.k + 1, d.shape[1])
        nearest = np.partition(d, k - 1, axis=1)[:, :k]
        return np.asarray(nearest.sum(axis=1) / max(k - 1, 1))

    def add(self, desc: F64, novelty: F64, count: int) -> None:
        """Nimmt die ``count`` neuesten Individuen ins Archiv auf."""
        if count <= 0:
            return
        top = desc[np.argsort(-novelty)[:count]]
        self.items = top if self.items.size == 0 else np.concatenate([self.items, top])
        if len(self.items) > self.capacity:
            self.items = self.items[-self.capacity :]
