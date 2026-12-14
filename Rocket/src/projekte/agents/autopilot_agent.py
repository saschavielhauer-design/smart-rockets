"""Typ B: regelbasierter Autopilot (klassische KI) mit 42 evolvierbaren Konstanten.

Bausteine: A*-Wegpunkte (aus :mod:`projekte.planning.nav`), Wegpunktverfolgung mit Look-ahead und
Bremsweg, PD-Lageregelung, Raycast-Ausweichen, Landeanflug und Prioritätsregeln
(Notausweichen > Landeanflug > Kapsel-Umweg > Wegpunkt folgen). Kein Lernen im Pilot selbst.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from projekte.ga.schema import AUTOPILOT_SCHEMA, F64, N_RAYS
from projekte.planning.nav import PATH_SPACING
from projekte.sim.collision import dynamic_blocked, static_blocked
from projekte.sim.physics import Swarm

MODE_FOLLOW, MODE_CAPSULE, MODE_LANDING, MODE_AVOID = 0, 1, 2, 3
MODE_NAMES = ("Wegpunkt", "Kapsel", "Landung", "Ausweichen")
RAY_STEP = 10.0
RAY_STEPS = 10
RAY_ANGLES = np.radians(np.linspace(-135.0, 135.0, N_RAYS))
WINDOW = 12
PREDICT_BUCKET = 0.5
_THR_IDX = [AUTOPILOT_SCHEMA.index[f"ray_k_threshold_{j}"] for j in range(N_RAYS)]
_GAIN_IDX = [AUTOPILOT_SCHEMA.index[f"ray_k_gain_{j}"] for j in range(N_RAYS)]


class AutopilotAgent:
    """Fliegt N Raketen mit je eigenem Genom (n, 42) durch dasselbe Level."""

    def __init__(self, genomes: F64, decision_every: int = 2) -> None:
        self.genomes = np.atleast_2d(genomes)
        self.every = decision_every
        s = AUTOPILOT_SCHEMA
        self.p = {name: self.genomes[:, i] for name, i in s.index.items() if "ray_k" not in name}
        self.ray_thr = self.genomes[:, _THR_IDX]
        self.ray_gain = self.genomes[:, _GAIN_IDX]

    def reset(self, sim: Swarm) -> None:
        """Holt die Wegpunkte des Levels und initialisiert den Zustand."""
        n = sim.n
        self.path = sim.nav.path
        self.pidx = np.zeros(n, dtype=np.int64)
        self.engine_on = np.zeros(n, dtype=bool)
        self.mode: npt.NDArray[np.int8] = np.zeros(n, dtype=np.int8)
        self.rows = np.arange(n)
        self.cached: tuple[F64, F64] = (np.zeros(n), np.zeros(n))
        self.caps_xy = np.array([[c.x, c.y] for c in sim.level.capsules]).reshape(-1, 2)
        self.has_dyn = bool(sim.level.movers or sim.level.lasers)

    # ------------------------------------------------------------------ Sensoren
    def _rays(self, sim: Swarm, base_angle: F64) -> tuple[F64, F64, F64]:
        """Abstände (n, 10) der Raycasts sowie deren Richtungen (dx, dy)."""
        ang = base_angle[:, None] + RAY_ANGLES[None, :]
        dx, dy = np.cos(ang), np.sin(ang)
        steps = (np.arange(1, RAY_STEPS + 1) * RAY_STEP)[None, None, :]
        px = sim.x[:, None, None] + dx[:, :, None] * steps
        py = sim.y[:, None, None] + dy[:, :, None] * steps
        blocked = static_blocked(sim.level, px, py)
        if self.has_dyn:
            kmax = 3
            hits = np.stack([dynamic_blocked(sim.level, sim.t + k * PREDICT_BUCKET, px, py) for k in range(kmax + 1)])
            k = np.clip(np.round(self.p["obstacle_predict_s"] / PREDICT_BUCKET).astype(np.int64), 0, kmax)
            blocked = blocked | hits[k, self.rows]
        first = np.argmax(blocked, axis=2)
        dist = np.where(blocked.any(axis=2), (first + 1) * RAY_STEP, (RAY_STEPS + 1) * RAY_STEP)
        return dist, dx, dy

    # ------------------------------------------------------------------ Entscheidung
    def act(self, sim: Swarm) -> tuple[F64, F64]:
        """Berechnet (Schub, Drehmoment); wird nur alle ``every`` Ticks neu entschieden."""
        if sim.tick % self.every != 0:
            return self.cached
        p, lvl, cfg = self.p, sim.level, sim.cfg
        n = sim.n
        path, m_pts = self.path, len(self.path)
        x, y = sim.x, sim.y

        # 1) Wegpunktverfolgung -------------------------------------------------
        idx = np.minimum(self.pidx[:, None] + np.arange(WINDOW)[None, :], m_pts - 1)
        pts = path[idx]
        d2 = (pts[..., 0] - x[:, None]) ** 2 + (pts[..., 1] - y[:, None]) ** 2
        self.pidx = idx[self.rows, np.argmin(d2, axis=1)]
        off = np.maximum(np.round(p["lookahead_px"] / PATH_SPACING).astype(np.int64), 1)
        i1 = np.minimum(self.pidx + off, m_pts - 1)
        i2 = np.minimum(i1 + off, m_pts - 1)
        target = path[i1].copy()

        # 2) Kapsel-Umweg ----------------------------------------------------------
        fuel_pct = 100.0 * sim.fuel / cfg.fuel_capacity
        pl = lvl.platform
        pcx = pl.x + pl.w / 2
        alt = pl.y - (y + 10.0)
        n_cp = len(lvl.checkpoints)
        landing = (sim.cp >= n_cp) & (np.abs(x - pcx) < 60.0) & (alt < p["landing_start_alt"]) & (alt > -20.0)
        detour = np.zeros(n, dtype=bool)
        if len(self.caps_xy):
            dc = np.hypot(x[:, None] - self.caps_xy[None, :, 0], y[:, None] - self.caps_xy[None, :, 1])
            dc = np.where(sim.caps, np.inf, dc)
            jc = np.argmin(dc, axis=1)
            dmin = dc[self.rows, jc]
            detour = (dmin < p["capsule_detour_px"]) & (fuel_pct > p["capsule_min_fuel"]) & ~landing
            target = np.where(detour[:, None], self.caps_xy[jc], target)

        # 3) Sollgeschwindigkeit ------------------------------------------------------
        to = target - np.stack([x, y], axis=1)
        dist = np.hypot(to[:, 0], to[:, 1]) + 1e-6
        dirv = to / dist[:, None]
        seg2 = path[i2] - path[i1]
        l2 = np.hypot(seg2[:, 0], seg2[:, 1]) + 1e-6
        cos_turn = np.clip((dirv * seg2).sum(axis=1) / l2, -1.0, 1.0)
        turn_ang = np.arccos(cos_turn)
        speed = p["cruise_speed"] * np.clip(1.0 - p["corner_slow"] * turn_ang / np.pi, 0.3, 1.0)
        remaining = dist + (m_pts - 1 - i1) * PATH_SPACING
        speed = np.minimum(speed, p["brake_factor"] * np.sqrt(remaining) + 15.0)
        speed = np.where(fuel_pct < p["fuel_reserve"], speed * 0.5, speed)
        vdx, vdy = dirv[:, 0] * speed, dirv[:, 1] * speed

        # 4) Landeanflug ---------------------------------------------------------------
        vy_land = np.minimum(p["landing_vy_target"] + p["landing_k"] * np.maximum(alt - p["flare_alt"], 0.0), 90.0)
        vx_land = np.clip(p["landing_vx_gain"] * (pcx - x), -40.0, 40.0)
        vdx = np.where(landing, vx_land, vdx)
        vdy = np.where(landing, vy_land, vdy)

        # 5) Ausweichen (Raycasts) -----------------------------------------------------
        base_angle = np.arctan2(np.where(landing, 1.0, dirv[:, 1]), np.where(landing, 0.0, dirv[:, 0]))
        rdist, rdx, rdy = self._rays(sim, base_angle)
        active = ~(landing[:, None] & (rdy > 0.5))
        pen = np.clip((self.ray_thr - rdist) / self.ray_thr, 0.0, 1.0) * active
        rep_x = -(self.ray_gain * pen * rdx).sum(axis=1)
        rep_y = -(self.ray_gain * pen * rdy).sum(axis=1)
        dmin_ray = np.where(active, rdist, 1e9).min(axis=1)
        emergency = dmin_ray < p["emergency_dist"]
        boost = np.where(emergency, p["emergency_boost"], 1.0)
        rep_x, rep_y = rep_x * boost, rep_y * boost
        vdx, vdy = np.where(emergency, vdx * 0.5, vdx), np.where(emergency, vdy * 0.5, vdy)

        # 6) Regelung: Wunschbeschleunigung -> Schubvektor -> Lage + Schub ------------------
        acc_cap = 0.9 * cfg.thrust_max
        ax = np.clip(p["velocity_gain"] * (vdx - sim.vx) + rep_x, -acc_cap, acc_cap)
        ay = np.clip(p["velocity_gain"] * (vdy - sim.vy) + rep_y, -acc_cap, acc_cap)
        fx, fy = ax, ay - cfg.gravity
        tilt = np.radians(np.where(landing & (alt < p["flare_alt"]), p["flare_tilt_deg"], p["max_tilt_deg"]))
        target_ang = np.clip(np.arctan2(fx, -fy), -tilt, tilt)
        err = target_ang - sim.ang
        # Schub so wählen, dass die vertikale Wunschbeschleunigung erreicht wird (Höhe hat Vorrang)
        lift = np.maximum(-fy, 0.0) / np.maximum(np.cos(sim.ang), 0.5)
        u_cmd = lift * sim.mass() / cfg.thrust_max * (np.abs(err) < 0.9)
        on = np.where(self.engine_on, u_cmd > p["thrust_on"] * p["thrust_hysteresis"], u_cmd > p["thrust_on"])
        self.engine_on = on
        thrust = np.where(on, np.clip(u_cmd, 0.0, 1.0), 0.0)
        torque = np.clip(p["attitude_kp"] * err - p["attitude_kd"] * sim.angv, -1.0, 1.0)

        mode = np.full(n, MODE_FOLLOW, dtype=np.int8)
        mode[detour] = MODE_CAPSULE
        mode[landing] = MODE_LANDING
        mode[emergency] = MODE_AVOID
        self.mode = mode
        self.cached = (thrust, torque)
        return self.cached
