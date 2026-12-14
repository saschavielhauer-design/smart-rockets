"""Mutationsoperatoren mit Rate und Schrittweite je Individuum (für selbstadaptive σ)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from projekte.ga.schema import F64

Mutation = Callable[..., tuple[F64, np.ndarray]]


def polynomial(
    x: F64,
    low: F64,
    high: F64,
    rng: np.random.Generator,
    rate: F64 | float = 0.1,
    scale: F64 | float = 1.0,
    eta: float = 20.0,
) -> tuple[F64, np.ndarray]:
    """Polynomial Mutation (Deb). ``rate`` = Wahrscheinlichkeit je Gen, ``scale`` skaliert den Schritt."""
    rate_a = np.asarray(rate, dtype=np.float64).reshape(-1, 1) if np.ndim(rate) else float(rate)
    scale_a = np.asarray(scale, dtype=np.float64).reshape(-1, 1) if np.ndim(scale) else float(scale)
    mask = rng.random(x.shape) < rate_a
    u = rng.random(x.shape)
    pw = 1.0 / (eta + 1.0)
    delta = np.where(u < 0.5, (2.0 * u) ** pw - 1.0, 1.0 - (2.0 * (1.0 - u)) ** pw)
    out = np.where(mask, x + delta * scale_a * (high - low), x)
    return np.clip(out, low, high), mask


def gaussian(
    x: F64,
    low: F64,
    high: F64,
    rng: np.random.Generator,
    rate: F64 | float = 0.1,
    scale: F64 | float = 1.0,
    eta: float = 0.0,
) -> tuple[F64, np.ndarray]:
    """Gauß-Mutation mit σ = 0.1 · Wertebereich · scale (``eta`` wird ignoriert)."""
    rate_a = np.asarray(rate, dtype=np.float64).reshape(-1, 1) if np.ndim(rate) else float(rate)
    scale_a = np.asarray(scale, dtype=np.float64).reshape(-1, 1) if np.ndim(scale) else float(scale)
    mask = rng.random(x.shape) < rate_a
    step = rng.normal(size=x.shape) * 0.1 * scale_a * (high - low)
    return np.clip(np.where(mask, x + step, x), low, high), mask


MUTATIONS: dict[str, Mutation] = {"polynomial": polynomial, "gaussian": gaussian}
