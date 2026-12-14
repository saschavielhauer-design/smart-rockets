"""Evaluatoren: bilden Genome über Simulation und Fitness auf Bewertungen ab."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from typing import Any, Protocol

import numpy as np

from projekte.agents.autopilot_agent import AutopilotAgent
from projekte.agents.flightplan_agent import FlightPlanAgent
from projekte.ga.fitness import human_score, level_fitness, robust
from projekte.ga.schema import AUTOPILOT_SCHEMA, F64, FLIGHTPLAN_SCHEMA, GenomeSchema
from projekte.rng import STREAM_LEVELS, make_rng
from projekte.sim.generator import generate_level, level_set, seed_difficulty
from projekte.sim.level import Level
from projekte.sim.physics import LANDED, Outcome, Swarm, run


@dataclass
class EvalResult:
    """Bewertung einer Generation."""

    fitness: F64  # (P,)
    desc: F64  # (P, 4) Verhaltensdeskriptor
    features: F64  # (P, 2) MAP-Elites-Merkmale in [0, 1]
    landed: F64  # (P,) Landequote
    score: F64  # (P,) menschliche Punkteformel (Mittel)
    info: dict[str, Any] = field(default_factory=dict)


class Evaluator(Protocol):
    """Schnittstelle zwischen GA-Engine und Simulation."""

    schema: GenomeSchema

    def evaluate(self, genomes: F64, gen: int) -> EvalResult:
        """Bewertet alle Genome einer Generation."""

    def after_generation(self, result: EvalResult) -> None:
        """Hook für Curricula (Wachstum des Horizonts, schwerere Level)."""

    def close(self) -> None:
        """Gibt Ressourcen frei."""


def train_ticks(level: Level) -> int:
    """Zeithorizont für das Training: gekürzt, damit schwebende Raketen nicht ewig rechnen."""
    return int(min(level.time_limit, 1.5 * level.par_time + 6.0) * 60)


def _summaries(level: Level, out: Outcome) -> tuple[F64, F64, F64, F64, F64, F64]:
    fit = level_fitness(level, out)
    score = human_score(level, out)
    landed = (out.status == LANDED).astype(np.float64)
    horizon = max(train_ticks(level) / 60.0, 1.0)
    return fit, score, landed, out.progress, np.clip(out.time_s / horizon, 0, 1), out.fuel_left / 100.0


def _eval_level_task(args: tuple[int, F64, str]) -> tuple[F64, ...]:
    """Worker-Funktion (muss auf Modulebene stehen, damit Prozesse sie importieren können)."""
    seed, genomes, _kind = args
    level = generate_level(seed)
    sim = Swarm(level, len(genomes))
    out, _ = run(sim, AutopilotAgent(genomes), max_ticks=train_ticks(level))
    caps = out.capsules / max(len(level.capsules), 1)
    return (*_summaries(level, out), caps)


class FlightPlanEvaluator:
    """Typ A: ein festes Level, Flugpläne als Genome, wachsender Horizont."""

    def __init__(self, level: Level, schema: GenomeSchema = FLIGHTPLAN_SCHEMA, horizon: int | None = None) -> None:
        self.level = level
        self.schema = schema
        self.max_segments = len(schema) // 3
        self.horizon = self.max_segments if horizon is None else horizon

    def evaluate(self, genomes: F64, gen: int) -> EvalResult:
        """Simuliert alle Pläne gleichzeitig im Level."""
        sim = Swarm(self.level, len(genomes))
        out, _ = run(sim, FlightPlanAgent(genomes, self.horizon), max_ticks=train_ticks(self.level))
        fit, score, landed, progress, tfrac, _fuel = _summaries(self.level, out)
        caps = out.capsules / max(len(self.level.capsules), 1)
        w, h = self.level.width, self.level.height
        desc = np.stack([out.end_x / w, out.end_y / h, progress, tfrac], axis=1)
        feats = np.stack([tfrac, caps], axis=1)
        return EvalResult(fit, desc, feats, landed, score)

    def after_generation(self, result: EvalResult) -> None:
        """Nichts: das Horizont-Wachstum steuert die Engine über ``grow_horizon``."""

    def grow_horizon(self, step: int = 10) -> bool:
        """Verlängert den Horizont; gibt False zurück, wenn schon das Maximum erreicht ist."""
        if self.horizon >= self.max_segments:
            return False
        self.horizon = min(self.horizon + step, self.max_segments)
        return True

    def close(self) -> None:
        """Nichts freizugeben."""


@dataclass
class Curriculum:
    """Typ B: schwerere Level, sobald die Erfolgsquote über der Schwelle liegt."""

    d_max: float = 0.25
    step: float = 0.1
    threshold: float = 0.5
    top_fraction: float = 0.1

    def update(self, landed: F64) -> None:
        """Erhöht die Schwierigkeit, wenn die besten Individuen zuverlässig landen."""
        top = np.sort(landed)[::-1][: max(1, int(len(landed) * self.top_fraction))]
        if float(top.mean()) >= self.threshold and self.d_max < 1.0:
            self.d_max = min(1.0, self.d_max + self.step)


class AutopilotEvaluator:
    """Typ B: robuste Fitness über eine Stichprobe prozeduraler Trainings-Level je Generation."""

    def __init__(
        self,
        seed: int,
        levels_per_gen: int = 6,
        lam: float = 0.3,
        curriculum: Curriculum | None = None,
        workers: int = 1,
        level_set_name: str = "train",
    ) -> None:
        self.schema = AUTOPILOT_SCHEMA
        self.seed = seed
        self.levels_per_gen = levels_per_gen
        self.lam = lam
        self.curriculum = curriculum or Curriculum(d_max=1.0)
        self.workers = workers
        self.seeds = list(level_set(level_set_name))
        self._pool: ProcessPoolExecutor | None = None
        self.last_level_seeds: list[int] = []

    def pick_levels(self, gen: int) -> list[int]:
        """Deterministische Stichprobe von Level-Seeds für diese Generation."""
        pool = [s for s in self.seeds if seed_difficulty(s) <= self.curriculum.d_max]
        rng = make_rng(self.seed, STREAM_LEVELS, gen)
        n = min(self.levels_per_gen, len(pool))
        return [int(pool[i]) for i in rng.choice(len(pool), size=n, replace=False)]

    def evaluate(self, genomes: F64, gen: int) -> EvalResult:
        """Bewertet alle Genome auf allen gezogenen Leveln (optional parallel)."""
        seeds = self.pick_levels(gen)
        self.last_level_seeds = seeds
        tasks = [(s, genomes, "train") for s in seeds]
        if self.workers > 1:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"))
            results = list(self._pool.map(_eval_level_task, tasks))
        else:
            results = [_eval_level_task(t) for t in tasks]
        stack = [np.stack([r[i] for r in results]) for i in range(7)]  # (L, P) je Größe
        fit, score, landed, progress, tfrac, fuel, caps = stack
        fitness = robust(fit, self.lam)
        desc = np.stack([landed.mean(0), progress.mean(0), tfrac.mean(0), fuel.mean(0)], axis=1)
        feats = np.stack([tfrac.mean(0), caps.mean(0)], axis=1)
        return EvalResult(fitness, desc, feats, landed.mean(0), score.mean(0), {"level_seeds": seeds})

    def after_generation(self, result: EvalResult) -> None:
        """Curriculum fortschreiben."""
        self.curriculum.update(result.landed)

    def close(self) -> None:
        """Beendet den Prozess-Pool."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
