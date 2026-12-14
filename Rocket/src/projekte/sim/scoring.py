"""Wertung: identische Punkteformel für Mensch und Computer."""

from __future__ import annotations

from dataclasses import dataclass

from projekte.sim.level import Level
from projekte.sim.physics import PhysicsConfig

MEDALS = (("Gold", 0.85), ("Silber", 0.65), ("Bronze", 0.40))


@dataclass(frozen=True)
class ScoreBreakdown:
    """Aufschlüsselung der Punkte für den Ergebnisbildschirm."""

    landing: int
    checkpoints: int
    capsules: int
    time_bonus: int
    fuel: int
    quality: int

    @property
    def total(self) -> int:
        """Gesamtpunktzahl."""
        return self.landing + self.checkpoints + self.capsules + self.time_bonus + self.fuel + self.quality


def score_run(
    level: Level,
    landed: bool,
    checkpoints: int,
    capsules: int,
    time_s: float,
    fuel_left: float,
    speed: float = 0.0,
    angle: float = 0.0,
    cfg: PhysicsConfig | None = None,
) -> ScoreBreakdown:
    """score = 1000*landed + 150*cp + 100*caps + time_bonus + 2*fuel + landing_quality.

    Bei einem Absturz zählen nur Checkpoints und Kapseln.
    """
    cfg = cfg or PhysicsConfig()
    cp_pts = 150 * checkpoints
    cap_pts = 100 * capsules
    if not landed:
        return ScoreBreakdown(0, cp_pts, cap_pts, 0, 0, 0)
    time_bonus = int(10 * max(0.0, level.par_time - time_s))
    quality = int(100 * max(0.0, 1.0 - speed / cfg.land_vmax) * max(0.0, 1.0 - abs(angle) / cfg.land_amax))
    return ScoreBreakdown(1000, cp_pts, cap_pts, time_bonus, int(2 * fuel_left), quality)


def medal_for(score: int, level: Level, max_caps: int | None = None) -> str:
    """Medaille nach Anteil einer Referenz-Höchstpunktzahl des Levels."""
    caps = len(level.capsules) if max_caps is None else max_caps
    best = 1000 + 150 * len(level.checkpoints) + 100 * caps + 10 * level.par_time + 200 + 100
    ratio = score / best
    for name, thr in MEDALS:
        if ratio >= thr:
            return name
    return ""
