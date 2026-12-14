"""Gestufte, robuste Fitness: Stufen (abgestürzt < unterwegs < Checkpoint k < gelandet)."""

from __future__ import annotations

import numpy as np

from projekte.ga.schema import F64
from projekte.sim.level import Level
from projekte.sim.physics import LANDED, TIMEOUT, Outcome, PhysicsConfig


def level_fitness(level: Level, out: Outcome, cfg: PhysicsConfig | None = None) -> F64:
    """Fitness je Rakete in einem Level.

    Fortschritt entlang des Wegs (Distanzfeld) trägt 600 Punkte, ein Überleben bis zum Zeithorizont 80,
    eine Landung 1000 sowie Boni für Zeit, Treibstoff und Landequalität.
    """
    cfg = cfg or PhysicsConfig()
    n_caps = max(len(level.capsules), 1)
    landed = out.status == LANDED
    f = 600.0 * out.progress + 80.0 * (out.status == TIMEOUT) + 25.0 * out.capsules / n_caps
    quality = np.clip(1 - out.speed / cfg.land_vmax, 0, 1) * np.clip(1 - np.abs(out.angle) / cfg.land_amax, 0, 1)
    # Gefälle zur weichen Landung: wer nah an der Plattform crasht, soll langsamer und aufrechter sein
    near = np.clip((out.progress - 0.9) / 0.1, 0.0, 1.0)
    soft = np.clip(1 - out.speed / (3 * cfg.land_vmax), 0, 1) * np.clip(
        1 - np.abs(out.angle) / (3 * cfg.land_amax), 0, 1
    )
    f = f + np.where(landed, 0.0, near * 80.0 * soft)
    time_part = 100.0 * np.clip(1.0 - out.time_s / (1.5 * level.par_time), 0.0, 1.0)
    bonus = 1000.0 + time_part + 0.5 * out.fuel_left + 30.0 * quality
    return f + np.where(landed, bonus, 0.0)


def human_score(level: Level, out: Outcome, cfg: PhysicsConfig | None = None) -> F64:
    """Dieselbe Punkteformel wie für den Menschen, vektorisiert (wird separat geloggt)."""
    cfg = cfg or PhysicsConfig()
    landed = out.status == LANDED
    cp_pts = 150.0 * out.checkpoints
    cap_pts = 100.0 * out.capsules
    time_bonus = np.floor(10.0 * np.maximum(0.0, level.par_time - out.time_s))
    quality = np.floor(
        100.0
        * np.maximum(0.0, 1.0 - out.speed / cfg.land_vmax)
        * np.maximum(0.0, 1.0 - np.abs(out.angle) / cfg.land_amax)
    )
    landed_pts = 1000.0 + time_bonus + np.floor(2.0 * out.fuel_left) + quality
    return cp_pts + cap_pts + np.where(landed, landed_pts, 0.0)


def robust(scores: F64, lam: float) -> F64:
    """``mean(score) − λ·std(score)`` über die Level-Achse 0 (belohnt verlässliche Piloten)."""
    return scores.mean(axis=0) - lam * scores.std(axis=0)
