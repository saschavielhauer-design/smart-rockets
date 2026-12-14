"""Mensch als Pilot: Tastatureingaben werden pro Tick als Steuerung geliefert."""

from __future__ import annotations

import numpy as np

from projekte.ga.schema import F64
from projekte.sim.physics import Swarm


class HumanAgent:
    """Steuerung über ``set_keys``; ``act`` gibt die zuletzt gesetzten Eingaben zurück."""

    def __init__(self) -> None:
        self.up = False
        self.left = False
        self.right = False

    def set_keys(self, up: bool, left: bool, right: bool) -> None:
        """Setzt den aktuellen Tastenzustand."""
        self.up, self.left, self.right = up, left, right

    def reset(self, sim: Swarm) -> None:
        """Nichts zu tun."""

    def act(self, sim: Swarm) -> tuple[F64, F64]:
        """Schub 0/1 und Drehmoment -1/0/+1 (links = gegen den Uhrzeigersinn)."""
        thrust = np.full(sim.n, 1.0 if self.up else 0.0)
        torque = np.full(sim.n, float(self.right) - float(self.left))
        return thrust, torque
