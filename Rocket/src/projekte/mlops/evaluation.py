"""Auswertung eines Genoms auf festen Level-Sets (Test-Set wird vom Training nie gesehen)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np

from projekte.agents.autopilot_agent import AutopilotAgent
from projekte.ga.fitness import human_score
from projekte.ga.schema import F64
from projekte.sim.generator import generate_level, level_set
from projekte.sim.physics import LANDED, Swarm, run


@dataclass
class EvalSummary:
    """Ergebnis eines Genoms auf einer Menge von Leveln."""

    seeds: list[int]
    landed: np.ndarray
    score: F64
    time_s: F64

    @property
    def landing_rate(self) -> float:
        """Anteil gelandeter Level."""
        return float(self.landed.mean())

    @property
    def median_score(self) -> float:
        """Median der Punktzahlen."""
        return float(np.median(self.score))


def _eval_one(args: tuple[int, F64]) -> tuple[bool, float, float]:
    seed, genome = args
    level = generate_level(seed)
    sim = Swarm(level, 1)
    out, _ = run(sim, AutopilotAgent(genome[None, :]))
    return bool(out.status[0] == LANDED), float(human_score(level, out)[0]), float(out.time_s[0])


def evaluate_autopilot(
    genome: F64,
    set_name: str = "test",
    n: int | None = None,
    workers: int = 1,
    seeds: list[int] | None = None,
) -> EvalSummary:
    """Fliegt ``genome`` auf den ersten ``n`` Seeds des Sets (oder auf ``seeds``) und fasst zusammen."""
    seeds = seeds if seeds is not None else list(level_set(set_name))[: n or None]
    tasks = [(s, genome) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            res = list(pool.map(_eval_one, tasks, chunksize=4))
    else:
        res = [_eval_one(t) for t in tasks]
    return EvalSummary(
        seeds, np.array([r[0] for r in res]), np.array([r[1] for r in res]), np.array([r[2] for r in res])
    )


SELECTION_SEEDS = list(level_set("validation"))[-40:]
"""Feste Auswahl-Level (Ende des Validierungssets), getrennt von den ersten Validierungsleveln des Benchmarks."""


def select_champion(candidates: list[F64], workers: int = 1) -> tuple[F64, list[dict[str, float]]]:
    """Wählt aus ``candidates`` den besten auf festen Leveln.

    Die Trainingsfitness ist nicht vergleichbar zwischen Generationen (Curriculum, wechselnde Level), daher darf der
    Champion nicht einfach das Maximum über alle Generationen sein. Ranking: Landequote, dann mittlere Punkte.
    """
    rows: list[dict[str, float]] = []
    for g in candidates:
        r = evaluate_autopilot(g, workers=workers, seeds=SELECTION_SEEDS)
        rows.append({"landing_rate": r.landing_rate, "mean_score": float(r.score.mean())})
    keys = [row["landing_rate"] * 1000.0 + row["mean_score"] for row in rows]
    return candidates[int(np.argmax(keys))], rows
