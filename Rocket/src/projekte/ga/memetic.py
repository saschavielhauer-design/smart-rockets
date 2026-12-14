"""Memetischer Schritt: lokales Hill Climbing auf den besten Individuen einer Generation."""

from __future__ import annotations

import numpy as np

from projekte.ga.schema import F64, GenomeSchema


def hill_climb_candidates(top: F64, schema: GenomeSchema, rng: np.random.Generator, sigma_frac: float = 0.03) -> F64:
    """Erzeugt je Elite einen Nachbarn durch kleine gaußsche Störung (nur ein Teil der Gene)."""
    mask = rng.random(top.shape) < 0.3
    noise = rng.normal(size=top.shape) * sigma_frac * schema.span
    return schema.clip(np.where(mask, top + noise, top))
