"""Momentaufnahme einer Generation für den Trainings-Viewer (rein numpy, ohne pygame)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from projekte.agents.autopilot_agent import AutopilotAgent
from projekte.agents.flightplan_agent import FlightPlanAgent
from projekte.ga.engine import GAEngine, GenStats
from projekte.ga.evaluators import AutopilotEvaluator, FlightPlanEvaluator
from projekte.ga.schema import AUTOPILOT_SCHEMA, F64
from projekte.mlops.config import RunConfig
from projekte.sim.generator import generate_level
from projekte.sim.physics import Swarm, run

RECORD_EVERY = 4
DISPLAY_TOP = 48
RADAR_GENES = (
    "cruise_speed",
    "brake_factor",
    "velocity_gain",
    "attitude_kp",
    "attitude_kd",
    "max_tilt_deg",
    "landing_vy_target",
    "emergency_dist",
)


@dataclass
class ViewData:
    """Eine Level-Ansicht: Spur (T, N, 5) der gezeigten Individuen."""

    level: dict[str, Any]
    trace: np.ndarray
    members: np.ndarray  # Indizes der gezeigten Individuen in der Generation


@dataclass
class Snapshot:
    """Alles, was der Viewer von einer Generation braucht."""

    gen: int
    stats: dict[str, float]
    views: list[ViewData] = field(default_factory=list)
    eval_origin: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    eval_fitness: np.ndarray = field(default_factory=lambda: np.zeros(0))
    islands: list[dict[str, float]] = field(default_factory=list)
    migrations: list[tuple[int, int, int]] = field(default_factory=list)
    restarted: list[int] = field(default_factory=list)
    strip: dict[str, np.ndarray] | None = None
    champion_unit: np.ndarray | None = None
    radar: tuple[tuple[str, ...], np.ndarray] | None = None
    heat: np.ndarray | None = None
    done: bool = False


def build_snapshot(engine: GAEngine, stats: GenStats, cfg: RunConfig, record: bool) -> Snapshot:
    """Erzeugt eine Momentaufnahme; die (teure) Spuraufzeichnung nur bei ``record``."""
    ev = engine.last_events
    snap = Snapshot(gen=stats.generation, stats=stats.row())
    if ev is None:
        return snap
    schema = engine.schema
    all_genomes = np.concatenate(ev.genomes)
    fitness = np.concatenate(ev.fitness)
    snap.eval_origin, snap.eval_fitness = ev.eval_origin, fitness
    snap.islands = [{"best": float(f.max()), "mean": float(f.mean()), "size": float(len(f))} for f in ev.fitness]
    snap.migrations, snap.restarted = ev.migrations, ev.restarted
    # Genom-Streifen: Eltern A, B und Kind (Insel 0, nächste Generation)
    pa, pb = ev.parent_genomes[0]
    child = engine.islands[0].pop.genomes
    snap.strip = {
        "a": schema.normalize(pa),
        "b": schema.normalize(pb),
        "child": schema.normalize(child),
        "from_b": ev.from_b[0],
        "mutated": ev.mutated[0],
        "origin": ev.origin[0],
    }
    best = int(np.argmax(fitness))
    snap.champion_unit = schema.normalize(all_genomes[best])
    if schema is AUTOPILOT_SCHEMA:
        idx = [schema.index[n] for n in RADAR_GENES]
        snap.radar = (RADAR_GENES, snap.champion_unit[idx])
    if engine.cfg.map_elites:
        snap.heat = engine.map.fitness.copy()
    if record:
        snap.views = _record_views(engine, all_genomes, fitness, stats)
    return snap


def _record_views(engine: GAEngine, genomes: F64, fitness: np.ndarray, stats: GenStats) -> list[ViewData]:
    evaluator = engine.evaluator
    views: list[ViewData] = []
    if isinstance(evaluator, FlightPlanEvaluator):
        sim = Swarm(evaluator.level, len(genomes))
        horizon = int(stats.extra.get("horizon", evaluator.horizon))
        _, trace = run(
            sim,
            FlightPlanAgent(genomes, horizon),
            max_ticks=int(min(evaluator.level.time_limit, 60) * 60),
            record_every=RECORD_EVERY,
        )
        if trace is not None:
            views.append(ViewData(evaluator.level.to_dict(), trace, np.arange(len(genomes))))
    elif isinstance(evaluator, AutopilotEvaluator):
        members = np.argsort(-fitness)[:DISPLAY_TOP]
        for seed in evaluator.last_level_seeds[:4]:
            level = generate_level(seed)
            sim = Swarm(level, len(members))
            _, trace = run(
                sim,
                AutopilotAgent(genomes[members]),
                max_ticks=int(min(level.time_limit, 1.5 * level.par_time + 6) * 60),
                record_every=RECORD_EVERY,
            )
            if trace is not None:
                views.append(ViewData(level.to_dict(), trace, members))
    return views
