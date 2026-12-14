"""Typ A: spielt einen festen Flugplan ab (Open Loop) mit einfachem Lagehalter."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from projekte.ga.schema import F64
from projekte.sim.physics import Swarm

MAX_TILT = 1.0  # rad, Zielwinkel bei turn = ±1
KP, KD = 4.0, 0.8


class FlightPlanAgent:
    """Dekodiert Genome (n, 3*S) in Segmente (Schub, Zielwinkel, Dauer in Ticks)."""

    def __init__(self, genomes: F64, horizon: int | None = None) -> None:
        n, g = genomes.shape
        segs = g // 3
        self.horizon = segs if horizon is None else min(horizon, segs)
        view = genomes.reshape(n, segs, 3)[:, : self.horizon, :]
        self.thrust = np.clip(view[:, :, 0], 0.0, 1.0)
        self.turn = np.clip(view[:, :, 1], -1.0, 1.0)
        self.dur = np.maximum(np.round(view[:, :, 2]).astype(np.int64), 1)
        self.cum = np.cumsum(self.dur, axis=1)
        self.rows = np.arange(n)
        self.seg: npt.NDArray[np.int64] = np.zeros(n, dtype=np.int64)

    def reset(self, sim: Swarm) -> None:
        """Nichts zu tun: der Plan ist rein zeitgesteuert."""

    def act(self, sim: Swarm) -> tuple[F64, F64]:
        """Wählt je Rakete das aktive Segment nach der Tick-Nummer."""
        seg = (self.cum <= sim.tick).sum(axis=1)
        over = seg >= self.horizon
        seg_c = np.minimum(seg, self.horizon - 1)
        self.seg = seg_c
        thrust = np.where(over, 0.0, self.thrust[self.rows, seg_c])
        target = np.where(over, 0.0, self.turn[self.rows, seg_c] * MAX_TILT)
        torque = np.clip(KP * (target - sim.ang) - KD * sim.angv, -1.0, 1.0)
        return thrust, torque
