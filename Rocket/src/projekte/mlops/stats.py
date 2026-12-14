"""Statistik: Median und Bootstrap-Konfidenzintervalle mit numpy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from projekte.ga.schema import F64


@dataclass(frozen=True)
class CI:
    """Punktschätzer mit Konfidenzintervall."""

    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_ci(values: F64, stat: str = "median", n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> CI:
    """Bootstrap-Konfidenzintervall (Perzentilmethode) für Median oder Mittelwert."""
    v = np.asarray(values, dtype=np.float64)
    fn = np.median if stat == "median" else np.mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = fn(v[idx], axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return CI(float(fn(v)), float(lo), float(hi))


def diff_ci(a: F64, b: F64, paired: bool = False, stat: str = "median", n_boot: int = 2000, seed: int = 0) -> CI:
    """Bootstrap-CI der Differenz a − b (gepaart über gleiche Level oder unabhängig)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    fn = np.median if stat == "median" else np.mean
    rng = np.random.default_rng(seed)
    if paired:
        idx = rng.integers(0, len(a), size=(n_boot, len(a)))
        boots = fn(a[idx] - b[idx], axis=1)
        point = float(fn(a - b))
    else:
        ia = rng.integers(0, len(a), size=(n_boot, len(a)))
        ib = rng.integers(0, len(b), size=(n_boot, len(b)))
        boots = fn(a[ia], axis=1) - fn(b[ib], axis=1)
        point = float(fn(a) - fn(b))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return CI(point, float(lo), float(hi))
