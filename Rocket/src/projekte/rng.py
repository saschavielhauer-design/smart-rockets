"""Deterministische Zufallsquellen: abgeleitete Seeds pro Insel, Generation und Level."""

from __future__ import annotations

import numpy as np

STREAM_INIT = 1
STREAM_ISLAND = 2
STREAM_LEVELS = 3
STREAM_MEMETIC = 4
STREAM_RESTART = 5
STREAM_BASELINE = 6
STREAM_GENERATOR = 7


def make_rng(seed: int, *keys: int) -> np.random.Generator:
    """Erzeugt einen PCG64-Generator, der nur von ``seed`` und ``keys`` abhängt."""
    seq = np.random.SeedSequence(entropy=int(seed), spawn_key=tuple(int(k) for k in keys))
    return np.random.Generator(np.random.PCG64(seq))
