"""Vektorisierte Raketenphysik: ein Schritt für den ganzen Schwarm in numpy.

Konventionen: Bildschirmkoordinaten (y nach unten), Winkel 0 = Nase zeigt nach oben,
positiver Winkel dreht im Uhrzeigersinn. Schub wirkt entlang (sin a, -cos a).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from projekte.planning.nav import LevelNav, get_nav
from projekte.sim.collision import dynamic_blocked, in_rect, static_blocked
from projekte.sim.level import Level

F64 = npt.NDArray[np.float64]

FLYING, CRASHED, LANDED, TIMEOUT = 0, 1, 2, 3
BODY_POINTS = ((14.0, 0.0), (-10.0, -7.0), (-10.0, 7.0), (0.0, 0.0))  # (vorwärts, seitlich)
PICKUP_RADIUS = 10.0
PROGRESS_EVERY = 3


@dataclass(frozen=True)
class PhysicsConfig:
    """Konstanten der Physik (feste Zeitschritte, 60 Hz)."""

    dt: float = 1.0 / 60.0
    gravity: float = 60.0
    thrust_max: float = 150.0
    torque_max: float = 10.0
    ang_drag: float = 2.0
    lin_drag: float = 0.03
    fuel_capacity: float = 100.0
    burn_rate: float = 4.0
    fuel_mass: float = 0.6
    capsule_fuel: float = 25.0
    land_vmax: float = 45.0
    land_vxmax: float = 25.0
    land_amax: float = 0.30
    land_wmax: float = 1.5


class Agent(Protocol):
    """Schnittstelle für alle Piloten (Mensch, Flugplan, Autopilot)."""

    def reset(self, sim: Swarm) -> None:
        """Wird einmal vor dem ersten Schritt aufgerufen."""

    def act(self, sim: Swarm) -> tuple[F64, F64]:
        """Gibt (Schub in 0..1, Drehmoment in -1..1) je Rakete zurück."""


@dataclass
class Outcome:
    """Zusammenfassung eines Laufs je Rakete."""

    status: npt.NDArray[np.int8]
    checkpoints: npt.NDArray[np.int64]
    capsules: npt.NDArray[np.int64]
    fuel_left: F64
    time_s: F64
    progress: F64  # 0..1 Anteil des Parcours
    end_x: F64
    end_y: F64
    speed: F64
    angle: F64
    landed: npt.NDArray[np.bool_]


class Swarm:
    """Zustand von N Raketen in einem Level (parallel simuliert)."""

    def __init__(self, level: Level, n: int, cfg: PhysicsConfig | None = None) -> None:
        self.level = level
        self.cfg = cfg or PhysicsConfig()
        self.n = n
        self.nav: LevelNav = get_nav(level)
        sx, sy = level.start
        self.x: F64 = np.full(n, sx)
        self.y: F64 = np.full(n, sy)
        self.vx: F64 = np.zeros(n)
        self.vy: F64 = np.zeros(n)
        self.ang: F64 = np.zeros(n)
        self.angv: F64 = np.zeros(n)
        self.fuel: F64 = np.full(n, self.cfg.fuel_capacity)
        self.status = np.zeros(n, dtype=np.int8)
        self.cp = np.zeros(n, dtype=np.int64)
        self.caps = np.zeros((n, len(level.capsules)), dtype=bool)
        self.finish_tick = np.full(n, -1, dtype=np.int64)
        self.best_progress: F64 = np.zeros(n)
        self.tick = 0
        self.last_thrust: F64 = np.zeros(n)
        self.last_torque: F64 = np.zeros(n)

    # ------------------------------------------------------------------ Zustand
    @property
    def t(self) -> float:
        """Simulationszeit in Sekunden."""
        return self.tick * self.cfg.dt

    @property
    def alive(self) -> npt.NDArray[np.bool_]:
        """Maske der noch fliegenden Raketen."""
        return self.status == FLYING

    def mass(self) -> F64:
        """Aktuelle Masse (sinkt mit dem Treibstoff)."""
        return 1.0 + self.cfg.fuel_mass * self.fuel / self.cfg.fuel_capacity

    def body_points(self) -> tuple[F64, F64]:
        """Weltkoordinaten der Kollisionspunkte, Form (n, 4)."""
        sa, ca = np.sin(self.ang)[:, None], np.cos(self.ang)[:, None]
        f = np.array([p[0] for p in BODY_POINTS])[None, :]
        s = np.array([p[1] for p in BODY_POINTS])[None, :]
        px = self.x[:, None] + f * sa + s * ca
        py = self.y[:, None] - f * ca + s * sa
        return px, py

    # ------------------------------------------------------------------ Schritt
    def step(self, thrust: F64, torque: F64) -> None:
        """Ein fester Zeitschritt (semi-implizites Euler)."""
        cfg, lvl = self.cfg, self.level
        alive = self.alive
        m = alive.astype(np.float64)
        thrust = np.where(alive & (self.fuel > 0.0), np.clip(thrust, 0.0, 1.0), 0.0)
        torque = np.where(alive, np.clip(torque, -1.0, 1.0), 0.0)
        self.last_thrust, self.last_torque = thrust, torque
        mass = self.mass()
        acc = thrust * cfg.thrust_max / mass
        ax = acc * np.sin(self.ang) - cfg.lin_drag * self.vx
        ay = -acc * np.cos(self.ang) + cfg.gravity - cfg.lin_drag * self.vy
        for w in lvl.winds:
            inside = in_rect(self.x, self.y, w.x, w.y, w.w, w.h)
            ax = ax + inside * w.fx
            ay = ay + inside * w.fy
        for well in lvl.wells:
            dx, dy = well.x - self.x, well.y - self.y
            dist = np.hypot(dx, dy) + 1e-6
            pull = np.clip(1.0 - dist / well.radius, 0.0, 1.0) * well.strength
            ax = ax + pull * dx / dist
            ay = ay + pull * dy / dist
        self.vx = self.vx + ax * cfg.dt * m
        self.vy = self.vy + ay * cfg.dt * m
        self.x = self.x + self.vx * cfg.dt * m
        self.y = self.y + self.vy * cfg.dt * m
        angacc = torque * cfg.torque_max / mass - cfg.ang_drag * self.angv
        self.angv = self.angv + angacc * cfg.dt * m
        self.ang = self.ang + self.angv * cfg.dt * m
        self.fuel = np.maximum(self.fuel - thrust * cfg.burn_rate * cfg.dt, 0.0)
        self.tick += 1
        self._pickups(alive)
        self._collisions(alive)
        if self.tick % PROGRESS_EVERY == 0:
            prog = self.nav.progress(self.cp, self.x, self.y)
            self.best_progress = np.where(alive, np.maximum(self.best_progress, prog), self.best_progress)

    def _pickups(self, alive: npt.NDArray[np.bool_]) -> None:
        lvl = self.level
        n_cp = len(lvl.checkpoints)
        if n_cp:
            idx = np.minimum(self.cp, n_cp - 1)
            cx = np.array([c.x for c in lvl.checkpoints])[idx]
            cy = np.array([c.y for c in lvl.checkpoints])[idx]
            cr = np.array([c.r for c in lvl.checkpoints])[idx]
            hit = alive & (self.cp < n_cp) & ((self.x - cx) ** 2 + (self.y - cy) ** 2 < cr**2)
            self.cp = self.cp + hit
        for j, cap in enumerate(lvl.capsules):
            near = (self.x - cap.x) ** 2 + (self.y - cap.y) ** 2 < (cap.r + PICKUP_RADIUS) ** 2
            got = alive & near & ~self.caps[:, j]
            self.caps[:, j] |= got
            self.fuel = np.where(got, np.minimum(self.fuel + self.cfg.capsule_fuel, self.cfg.fuel_capacity), self.fuel)

    def _collisions(self, alive: npt.NDArray[np.bool_]) -> None:
        lvl, cfg = self.level, self.cfg
        px, py = self.body_points()
        p = lvl.platform
        touch = in_rect(px, py, p.x, p.y, p.w, p.h).any(axis=1) & alive
        speed = np.hypot(self.vx, self.vy)
        soft = (
            (speed < cfg.land_vmax)
            & (np.abs(self.vx) < cfg.land_vxmax)
            & (np.abs(self.ang) < cfg.land_amax)
            & (np.abs(self.angv) < cfg.land_wmax)
            & (self.x >= p.x)
            & (self.x <= p.x + p.w)
            & (self.cp >= len(lvl.checkpoints))
        )
        landed = touch & soft
        crashed_pf = touch & ~soft
        hard = static_blocked(lvl, px, py) | dynamic_blocked(lvl, self.t, px, py)
        crashed = (hard.any(axis=1) & alive & ~landed) | crashed_pf
        timeout = alive & ~landed & ~crashed if self.tick >= int(lvl.time_limit / cfg.dt) else np.zeros_like(alive)
        done = landed | crashed | timeout
        new_status = np.where(crashed, CRASHED, np.where(timeout, TIMEOUT, self.status))
        self.status = np.where(landed, LANDED, new_status).astype(np.int8)
        self.finish_tick = np.where(done & (self.finish_tick < 0), self.tick, self.finish_tick)

    # ------------------------------------------------------------------ Lauf
    def outcome(self) -> Outcome:
        """Fasst den aktuellen Zustand zusammen."""
        end_tick = np.where(self.finish_tick >= 0, self.finish_tick, self.tick)
        total = max(self.nav.total, 1.0)
        landed = self.status == LANDED
        progress = np.where(landed, 1.0, np.minimum(self.best_progress / total, 0.999))
        return Outcome(
            status=self.status.copy(),
            checkpoints=self.cp.copy(),
            capsules=self.caps.sum(axis=1).astype(np.int64),
            fuel_left=self.fuel.copy(),
            time_s=end_tick * self.cfg.dt,
            progress=progress,
            end_x=self.x.copy(),
            end_y=self.y.copy(),
            speed=np.hypot(self.vx, self.vy),
            angle=self.ang.copy(),
            landed=landed,
        )


def run(
    sim: Swarm,
    agent: Agent,
    max_ticks: int | None = None,
    record_every: int = 0,
) -> tuple[Outcome, npt.NDArray[np.float32] | None]:
    """Lässt ``agent`` fliegen, bis alle Raketen fertig sind. Optional Spur (T, n, 5: x, y, ang, status, Modus)."""
    limit = int(sim.level.time_limit / sim.cfg.dt) + 1 if max_ticks is None else max_ticks
    agent.reset(sim)
    frames: list[npt.NDArray[np.float32]] = []
    for _ in range(limit):
        if not sim.alive.any():
            break
        thrust, torque = agent.act(sim)
        sim.step(thrust, torque)
        if record_every and sim.tick % record_every == 0:
            mode = np.asarray(getattr(agent, "mode", np.zeros(sim.n)), dtype=np.float64)
            frames.append(
                np.stack([sim.x, sim.y, sim.ang, sim.status.astype(np.float64), mode], axis=1).astype(np.float32)
            )
    still = sim.alive
    if still.any():  # Horizont erreicht: noch fliegende Raketen gelten als "unterwegs"
        sim.status[still] = TIMEOUT
        sim.finish_tick[still] = sim.tick
    trace = np.stack(frames) if frames else None
    return sim.outcome(), trace
