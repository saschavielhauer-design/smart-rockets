"""Fitness vs. menschliche Punkte, Bootstrap-Statistik, Dependency-Blocklist."""

import sys
from pathlib import Path

import numpy as np

from projekte.agents.autopilot_agent import AutopilotAgent
from projekte.ga.fitness import human_score, level_fitness, robust
from projekte.ga.schema import AUTOPILOT_SCHEMA, default_autopilot_genome
from projekte.mlops.stats import bootstrap_ci, diff_ci
from projekte.sim.generator import generate_level
from projekte.sim.physics import Swarm, run

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ci"))
import check_deps


def test_landed_outranks_crashed_in_fitness_and_score() -> None:
    level = generate_level(3)
    genomes = np.tile(default_autopilot_genome(), (30, 1))
    genomes += np.random.default_rng(0).normal(0, 0.05, genomes.shape) * (genomes != 0)
    out, _ = run(Swarm(level, 30), AutopilotAgent(genomes))
    fit, score = level_fitness(level, out), human_score(level, out)
    if out.landed.any() and (~out.landed).any():
        assert fit[out.landed].min() > fit[~out.landed].max() - 1.0
        assert score[out.landed].mean() > score[~out.landed].mean()


def test_robust_penalizes_spread() -> None:
    assert robust(np.array([10.0, 10.0, 10.0]), 1.0) > robust(np.array([0.0, 10.0, 20.0]), 1.0)


def test_bootstrap_ci_contains_median_and_diff_detects_shift() -> None:
    x = np.random.default_rng(1).normal(100, 5, 200)
    ci = bootstrap_ci(x)
    assert ci.low <= np.median(x) <= ci.high
    d = diff_ci(x + 20, x, paired=True)
    assert d.low > 0


def test_dependency_blocklist_passes_and_detects() -> None:
    assert check_deps.check(Path(__file__).resolve().parent.parent) == []
    assert "torch" in check_deps.BLOCKLIST


def test_select_champion_returns_best_ranked_candidate() -> None:
    from projekte.mlops.evaluation import select_champion

    cands = [AUTOPILOT_SCHEMA.low.copy(), default_autopilot_genome(), AUTOPILOT_SCHEMA.high.copy()]
    best, rows = select_champion(cands)
    keys = [r["landing_rate"] * 1000 + r["mean_score"] for r in rows]
    assert len(rows) == 3
    assert np.array_equal(best, cands[int(np.argmax(keys))])
