"""GA-Operatoren: Grenzen, Form, Eigenschaften; Benchmarks Sphere/Rastrigin."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from projekte.ga.engine import GAConfig, GAEngine, simple_ga_config
from projekte.ga.evaluators import EvalResult
from projekte.ga.operators.crossover import blx_alpha, one_point, sbx, two_point, uniform
from projekte.ga.operators.mutation import MUTATIONS
from projekte.ga.schema import AUTOPILOT_SCHEMA, FLIGHTPLAN_SCHEMA, GeneSpec, GenomeSchema
from projekte.ga.selection import SELECTIONS
from projekte.rng import make_rng

CROSSOVERS = [sbx, blx_alpha, uniform, one_point, two_point]


@pytest.mark.parametrize("op", CROSSOVERS, ids=lambda f: f.__name__)
def test_crossover_shape_and_finiteness(op) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(1)
    a, b = rng.random((10, 12)), rng.random((10, 12))
    c1, c2 = op(a, b, rng)
    assert c1.shape == a.shape and c2.shape == a.shape
    assert np.isfinite(c1).all() and np.isfinite(c2).all()


@given(st.integers(0, 10_000))
@settings(max_examples=30, deadline=None)
def test_sbx_children_after_clip_stay_in_bounds(seed: int) -> None:
    rng = np.random.default_rng(seed)
    s = AUTOPILOT_SCHEMA
    a, b = s.random(rng, 6), s.random(rng, 6)
    c1, _ = sbx(a, b, rng)
    clipped = s.clip(c1)
    assert (clipped >= s.low).all() and (clipped <= s.high).all()


@pytest.mark.parametrize("name", list(MUTATIONS))
def test_mutation_respects_bounds_and_rate_zero(name: str) -> None:
    rng = np.random.default_rng(3)
    s = FLIGHTPLAN_SCHEMA
    x = s.random(rng, 8)
    y, mask = MUTATIONS[name](x, s.low, s.high, rng, rate=0.3, scale=2.0)
    assert (y >= s.low).all() and (y <= s.high).all() and y.shape == x.shape
    assert np.array_equal(y[~mask], x[~mask])
    z, m0 = MUTATIONS[name](x, s.low, s.high, rng, rate=0.0)
    assert not m0.any() and np.array_equal(z, x)


@pytest.mark.parametrize("name", list(SELECTIONS))
def test_selection_indices_valid_and_prefer_fit(name: str) -> None:
    rng = np.random.default_rng(4)
    fit = np.arange(100, dtype=float)
    idx = SELECTIONS[name](fit, 2000, rng)
    assert idx.min() >= 0 and idx.max() < 100
    assert fit[idx].mean() > fit.mean()


def test_genome_lengths() -> None:
    assert len(FLIGHTPLAN_SCHEMA) == 240 and len(AUTOPILOT_SCHEMA) == 42


class _Benchmark:
    """Minimal-Evaluator für Testfunktionen (Maximierung von −f)."""

    def __init__(self, fn, dim: int) -> None:  # type: ignore[no-untyped-def]
        self.fn = fn
        self.schema = GenomeSchema([GeneSpec(f"x{i}", -5.12, 5.12) for i in range(dim)])

    def evaluate(self, genomes, gen):  # type: ignore[no-untyped-def]
        f = -np.array([self.fn(g) for g in genomes])
        z = np.zeros(len(genomes))
        return EvalResult(f, np.zeros((len(genomes), 4)), np.full((len(genomes), 2), 0.5), z, f)

    def after_generation(self, result) -> None:  # type: ignore[no-untyped-def]
        pass

    def close(self) -> None:
        pass


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x**2))


def rastrigin(x: np.ndarray) -> float:
    return float(10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


def _best(cfg: GAConfig, fn, gens: int, seed: int = 0) -> float:  # type: ignore[no-untyped-def]
    eng = GAEngine(_Benchmark(fn, 8).schema, _Benchmark(fn, 8), cfg, seed)
    for _ in range(gens):
        eng.step()
    return -eng.best_fitness


def test_ga_solves_sphere() -> None:
    cfg = GAConfig(n_islands=2, island_size=30, mutation_rate=0.15, stagnation_window=10**9)
    assert _best(cfg, sphere, 80) < 0.5


def test_ga_beats_random_on_rastrigin() -> None:
    cfg = GAConfig(n_islands=2, island_size=30, mutation_rate=0.15)
    rng = make_rng(0, 99)
    rand_best = min(rastrigin(g) for g in rng.uniform(-5.12, 5.12, (60 * 80, 8)))
    assert _best(cfg, rastrigin, 80) < rand_best


def test_simple_ga_config_runs() -> None:
    assert _best(simple_ga_config(40), sphere, 30) < 20.0


def test_engine_is_deterministic() -> None:
    cfg = GAConfig(n_islands=2, island_size=16)
    assert _best(cfg, sphere, 10, seed=5) == _best(cfg, sphere, 10, seed=5)
