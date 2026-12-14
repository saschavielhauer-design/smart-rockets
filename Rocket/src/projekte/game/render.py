"""Zeichnen von Level, Rakete, Schwarm und Partikeln (nutzt nur Simulationsdaten, keine Spiellogik)."""

from __future__ import annotations

import math
import random

import numpy as np
import numpy.typing as npt
import pygame

from projekte.game.assets import Assets
from projekte.sim.collision import laser_active, mover_rect
from projekte.sim.level import Level

WORLD_W, WORLD_H = 1000, 640
TOP = 40
BLUE, GOLD, ORANGE, VIOLET, GREY, WHITE = (
    (70, 140, 255),
    (255, 205, 40),
    (255, 140, 30),
    (170, 90, 240),
    (110, 110, 120),
    (240, 240, 240),
)
ORIGIN_COLORS = {0: WHITE, 1: GOLD, 2: BLUE, 3: ORANGE, 4: VIOLET}
MODE_COLORS = {0: (120, 200, 255), 1: (90, 230, 120), 2: (255, 230, 90), 3: (255, 90, 90)}


class LevelRenderer:
    """Zeichnet ein Level; die statische Ebene (Hintergrund, Wände) wird einmal vorberechnet."""

    def __init__(self, level: Level, assets: Assets) -> None:
        self.level = level
        self.assets = assets
        self.static = self._build_static()
        self.buffer = pygame.Surface((level.width, level.height))

    def _build_static(self) -> pygame.Surface:
        lvl, a = self.level, self.assets
        surf = a.background.copy()
        if surf.get_size() != (lvl.width, lvl.height):
            surf = pygame.transform.smoothscale(surf, (lvl.width, lvl.height))
        rock = pygame.Surface((lvl.width, lvl.height), pygame.SRCALPHA)
        tw, th = a.rock.get_size()
        for x in range(0, lvl.width, tw):
            for y in range(0, lvl.height, th):
                rock.blit(a.rock, (x, y))
        mask = pygame.Surface((lvl.width, lvl.height), pygame.SRCALPHA)
        for poly in lvl.walls:
            pygame.draw.polygon(mask, (255, 255, 255, 255), poly)
        rock.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(rock, (0, 0))
        for poly in lvl.walls:
            pygame.draw.polygon(surf, (150, 140, 160), poly, 3)
        p = lvl.platform
        pygame.draw.rect(surf, (190, 190, 205), (p.x, p.y, p.w, p.h), border_radius=3)
        pygame.draw.rect(surf, (40, 200, 90), (p.x + 4, p.y + 2, p.w - 8, 4))
        return surf

    def render(self, t: float, next_cp: int = 0, caps_taken: npt.NDArray[np.bool_] | None = None) -> pygame.Surface:
        """Zeichnet die dynamischen Elemente zur Zeit ``t`` über die statische Ebene."""
        lvl, surf = self.level, self.buffer
        surf.blit(self.static, (0, 0))
        for w in lvl.winds:
            self._wind(surf, w, t)
        for well in lvl.wells:
            self._well(surf, well, t)
        for i, lz in enumerate(lvl.lasers):
            on = laser_active(lvl, i, t)
            if on:
                pygame.draw.rect(surf, (255, 50, 70), (lz.x, lz.y, lz.w, lz.h))
                pygame.draw.rect(surf, (255, 190, 200), (lz.x + lz.w / 2 - 1, lz.y, 2, lz.h))
            else:
                for yy in range(int(lz.y), int(lz.y + lz.h), 12):
                    pygame.draw.line(surf, (120, 50, 70), (lz.x + lz.w / 2, yy), (lz.x + lz.w / 2, yy + 5), 1)
            pygame.draw.rect(surf, (90, 90, 110), (lz.x - 4, lz.y - 6, lz.w + 8, 8))
            pygame.draw.rect(surf, (90, 90, 110), (lz.x - 4, lz.y + lz.h - 2, lz.w + 8, 8))
        for i in range(len(lvl.movers)):
            mx, my, mw, mh = mover_rect(lvl, i, t)
            pygame.draw.rect(surf, (200, 120, 60), (mx, my, mw, mh), border_radius=4)
            pygame.draw.rect(surf, (255, 190, 120), (mx, my, mw, mh), 2, border_radius=4)
        for j, c in enumerate(lvl.capsules):
            if caps_taken is None or not caps_taken[j]:
                bob = 2.5 * math.sin(t * 3 + j)
                surf.blit(self.assets.capsule, (c.x - 14, c.y - 14 + bob))
        for k, c in enumerate(lvl.checkpoints):
            done, nxt = k < next_cp, k == next_cp
            col = (90, 90, 100) if done else ((120, 255, 150) if nxt else (110, 170, 255))
            pulse = 3 * math.sin(t * 4) if nxt else 0
            pygame.draw.circle(surf, col, (c.x, c.y), c.r + pulse, 3)
            lbl = pygame.font.Font(None, 22).render(str(k + 1), True, col)
            surf.blit(lbl, (c.x - lbl.get_width() / 2, c.y - lbl.get_height() / 2))
        p = lvl.platform
        for i in range(4):
            on = int(t * 2 + i) % 2 == 0
            pygame.draw.circle(
                surf, (255, 220, 80) if on else (90, 80, 40), (p.x + 10 + i * (p.w - 20) / 3, p.y - 3), 3
            )
        return surf

    @staticmethod
    def _wind(surf: pygame.Surface, w, t: float) -> None:  # type: ignore[no-untyped-def]
        over = pygame.Surface((int(w.w), int(w.h)), pygame.SRCALPHA)
        over.fill((120, 200, 255, 26))
        dx, dy = w.fx, w.fy
        norm = math.hypot(dx, dy) + 1e-6
        ux, uy = dx / norm, dy / norm
        for k in range(8):
            phase = (t * 0.6 + k / 8) % 1.0
            cx = (0.1 + 0.8 * ((k * 0.37) % 1.0)) * w.w
            cy = (0.1 + 0.8 * ((k * 0.61) % 1.0)) * w.h
            ox, oy = (phase - 0.5) * 60 * ux, (phase - 0.5) * 60 * uy
            p0 = (cx + ox, cy + oy)
            p1 = (cx + ox + ux * 18, cy + oy + uy * 18)
            pygame.draw.line(over, (170, 225, 255, 150), p0, p1, 2)
        surf.blit(over, (w.x, w.y))

    @staticmethod
    def _well(surf: pygame.Surface, well, t: float) -> None:  # type: ignore[no-untyped-def]
        size = int(well.radius * 2)
        over = pygame.Surface((size, size), pygame.SRCALPHA)
        for k in range(4):
            r = int(well.radius * ((t * 0.4 + k / 4) % 1.0))
            alpha = int(90 * (1 - r / well.radius))
            pygame.draw.circle(over, (190, 110, 255, max(alpha, 0)), (size // 2, size // 2), max(r, 1), 2)
        pygame.draw.circle(over, (120, 60, 200, 255), (size // 2, size // 2), 9)
        pygame.draw.circle(over, (230, 200, 255, 255), (size // 2, size // 2), 4)
        surf.blit(over, (well.x - well.radius, well.y - well.radius))


def draw_rocket(
    surf: pygame.Surface,
    assets: Assets,
    x: float,
    y: float,
    ang: float,
    thrusting: bool,
    tick: int,
    ghost: bool = False,
    offset: tuple[float, float] = (0, 0),
) -> None:
    """Zeichnet eine Rakete mit Sprite (Nase zeigt bei ang=0 nach oben)."""
    deg = -math.degrees(ang)
    ux, uy = math.sin(ang), -math.cos(ang)
    ox, oy = offset
    if thrusting:
        fl = pygame.transform.rotate(assets.flames[(tick // 2) % 3], deg)
        fx, fy = x - ux * 22, y - uy * 22
        surf.blit(fl, fl.get_rect(center=(fx + ox, fy + oy)))
    body = pygame.transform.rotate(assets.ghost if ghost else assets.rocket, deg)
    surf.blit(body, body.get_rect(center=(x + ox, y + oy)))


def draw_swarm(
    surf: pygame.Surface,
    xs: npt.NDArray[np.float32],
    ys: npt.NDArray[np.float32],
    angs: npt.NDArray[np.float32],
    colors: list[tuple[int, int, int]],
    scale: float = 1.0,
    offset: tuple[float, float] = (0, 0),
    size: float = 7.0,
) -> None:
    """Zeichnet viele Raketen als kleine Dreiecke (schnell)."""
    s = size * max(scale, 0.6)
    for x, y, a, c in zip(xs.tolist(), ys.tolist(), angs.tolist(), colors, strict=True):
        ca, sa = math.cos(a), math.sin(a)
        px, py = x * scale + offset[0], y * scale + offset[1]
        pts = [
            (px + sa * s * 1.6, py - ca * s * 1.6),
            (px - ca * s * 0.8 - sa * s, py - sa * s * 0.8 + ca * s),
            (px + ca * s * 0.8 - sa * s, py + sa * s * 0.8 + ca * s),
        ]
        pygame.draw.polygon(surf, c, pts)


class Particles:
    """Einfache Partikel (Flammenfunken, Explosion)."""

    def __init__(self) -> None:
        self.items: list[list[float]] = []
        self.colors: list[tuple[int, int, int]] = []
        self.rng = random.Random(1)

    def emit(self, x: float, y: float, vx: float, vy: float, life: float, color: tuple[int, int, int]) -> None:
        """Neuer Partikel."""
        self.items.append([x, y, vx, vy, life, life])
        self.colors.append(color)

    def explode(self, x: float, y: float, n: int = 60) -> None:
        """Explosion."""
        for _ in range(n):
            a, v = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(30, 260)
            self.emit(
                x,
                y,
                math.cos(a) * v,
                math.sin(a) * v,
                self.rng.uniform(0.4, 1.2),
                self.rng.choice([(255, 200, 60), (255, 110, 30), (220, 220, 220), (255, 60, 40)]),
            )

    def update(self, dt: float) -> None:
        """Bewegt und altert die Partikel."""
        keep, keep_c = [], []
        for p, c in zip(self.items, self.colors, strict=True):
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += 60 * dt
            p[4] -= dt
            if p[4] > 0:
                keep.append(p)
                keep_c.append(c)
        self.items, self.colors = keep, keep_c

    def draw(self, surf: pygame.Surface, offset: tuple[float, float] = (0, 0)) -> None:
        """Zeichnet alle Partikel."""
        for p, c in zip(self.items, self.colors, strict=True):
            r = max(1, int(3 * p[4] / p[5]))
            pygame.draw.circle(surf, c, (p[0] + offset[0], p[1] + offset[1]), r)


def text(
    surf: pygame.Surface,
    font: pygame.font.Font,
    msg: str,
    pos: tuple[float, float],
    color: tuple[int, int, int] = WHITE,
    center: bool = False,
) -> None:
    """Text zeichnen (optional zentriert)."""
    img = font.render(msg, True, color)
    rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
    surf.blit(img, rect)
