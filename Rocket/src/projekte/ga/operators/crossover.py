"""Crossover-Operatoren. Jeder erzeugt aus Elternpaaren (n, G) zwei Kinder-Arrays (n, G)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from projekte.ga.schema import F64

Crossover = Callable[..., tuple[F64, F64]]


def sbx(p1: F64, p2: F64, rng: np.random.Generator, eta: float = 15.0, **_: object) -> tuple[F64, F64]:
    """Simulated Binary Crossover (Deb & Agrawal): Kinder streuen um die Eltern, Schärfe via ``eta``."""
    u = rng.random(p1.shape)
    beta = np.where(
        u <= 0.5, (2.0 * u) ** (1.0 / (eta + 1.0)), (1.0 / (2.0 * (1.0 - u) + 1e-12)) ** (1.0 / (eta + 1.0))
    )
    c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
    c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
    swap = rng.random(p1.shape) < 0.5  # je Gen mit 50 % unverändert übernehmen
    return np.where(swap, p1, c1), np.where(swap, p2, c2)


def blx_alpha(p1: F64, p2: F64, rng: np.random.Generator, alpha: float = 0.3, **_: object) -> tuple[F64, F64]:
    """BLX-α: Kinder gleichverteilt im um α erweiterten Intervall der Eltern."""
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    d = hi - lo
    return (
        rng.uniform(lo - alpha * d, hi + alpha * d),
        rng.uniform(lo - alpha * d, hi + alpha * d),
    )


def uniform(p1: F64, p2: F64, rng: np.random.Generator, **_: object) -> tuple[F64, F64]:
    """Uniformes Crossover: jedes Gen stammt zufällig von einem der Eltern."""
    m = rng.random(p1.shape) < 0.5
    return np.where(m, p1, p2), np.where(m, p2, p1)


def one_point(p1: F64, p2: F64, rng: np.random.Generator, **_: object) -> tuple[F64, F64]:
    """Ein-Punkt-Crossover."""
    n, g = p1.shape
    cut = rng.integers(1, g, size=(n, 1))
    m = np.arange(g)[None, :] < cut
    return np.where(m, p1, p2), np.where(m, p2, p1)


def two_point(p1: F64, p2: F64, rng: np.random.Generator, **_: object) -> tuple[F64, F64]:
    """Zwei-Punkt-Crossover."""
    n, g = p1.shape
    a = rng.integers(1, g, size=(n, 1))
    b = rng.integers(1, g, size=(n, 1))
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    idx = np.arange(g)[None, :]
    m = (idx >= lo) & (idx < hi)
    return np.where(m, p2, p1), np.where(m, p1, p2)


def segment_crossover(
    p1: F64, p2: F64, rng: np.random.Generator, genes_per_segment: int = 3, **_: object
) -> tuple[F64, F64]:
    """Typ A: Ein-Punkt-Crossover, der nur an Flugsegment-Grenzen schneidet."""
    n, g = p1.shape
    segs = g // genes_per_segment
    cut = rng.integers(1, max(segs, 2), size=(n, 1)) * genes_per_segment
    m = np.arange(g)[None, :] < cut
    return np.where(m, p1, p2), np.where(m, p2, p1)


CROSSOVERS: dict[str, Crossover] = {
    "sbx": sbx,
    "blx": blx_alpha,
    "uniform": uniform,
    "one_point": one_point,
    "two_point": two_point,
    "segment": segment_crossover,
}
