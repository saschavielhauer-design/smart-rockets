"""Diagramme des Trainings-Viewers: Kurven, Genom-Streifen, Inseln, MAP-Elites, Radar."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pygame

from projekte.game.render import BLUE, GOLD, GREY, VIOLET, WHITE, text
from projekte.game.snapshot import Snapshot

PANEL_BG = (22, 24, 40)
GREEN = (90, 220, 120)


def color_ramp(u: float) -> tuple[int, int, int]:
    """Farbverlauf für normierte Genwerte (blau → türkis → gelb)."""
    u = min(max(u, 0.0), 1.0)
    stops = [(40, 60, 170), (30, 190, 170), (245, 225, 70)]
    x = u * 2
    i = min(int(x), 1)
    f = x - i
    return tuple(int(stops[i][k] * (1 - f) + stops[i + 1][k] * f) for k in range(3))  # type: ignore[return-value]


def panel(surf: pygame.Surface, rect: pygame.Rect, title: str, font: pygame.font.Font) -> None:
    """Rahmen mit Titel."""
    pygame.draw.rect(surf, PANEL_BG, rect, border_radius=6)
    pygame.draw.rect(surf, (60, 64, 96), rect, 1, border_radius=6)
    text(surf, font, title, (rect.x + 8, rect.y + 5), (255, 215, 90))


def draw_curve(surf: pygame.Surface, rect: pygame.Rect, rows: list[dict[str, float]], font: pygame.font.Font) -> None:
    """Bestwert, Mittelwert, Median und Diversität über die Generationen."""
    panel(surf, rect, "Fitness / Diversität (grün)", font)
    if len(rows) < 2:
        return
    inner = pygame.Rect(rect.x + 8, rect.y + 24, rect.w - 16, rect.h - 32)
    series = [("best", GOLD), ("mean", BLUE), ("median", GREY)]
    vals = [r[k] for r in rows for k, _ in series]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    n = len(rows)
    for key, col in series:
        pts = [
            (inner.x + inner.w * i / (n - 1), inner.bottom - inner.h * (r[key] - lo) / span) for i, r in enumerate(rows)
        ]
        pygame.draw.lines(surf, col, False, pts, 2 if key == "best" else 1)
    div = [r["diversity"] for r in rows]
    dlo, dhi = min(div), max(div)
    dspan = (dhi - dlo) or 1.0
    pts = [(inner.x + inner.w * i / (n - 1), inner.bottom - inner.h * (d - dlo) / dspan) for i, d in enumerate(div)]
    pygame.draw.lines(surf, GREEN, False, pts, 1)
    text(surf, font, f"{hi:.0f}", (inner.x + 2, inner.y), GOLD)


def draw_genome_strip(
    surf: pygame.Surface, rect: pygame.Rect, snap: Snapshot, child_idx: int, font: pygame.font.Font
) -> int:
    """Eltern A, B und Kind als Farbzellen; Herkunft (cyan = A, magenta = B) und Mutationen (weiß)."""
    panel(surf, rect, "Genom-Streifen (TAB: Kind)", font)
    st = snap.strip
    if st is None:
        return child_idx
    n_children = len(st["child"])
    child_idx %= max(n_children, 1)
    g = st["child"].shape[1]
    cols = min(g, 60)
    rows = math.ceil(g / cols)
    cw = (rect.w - 16) / cols
    ch = 5
    y = rect.y + 26
    labels = (("A", st["a"][child_idx]), ("B", st["b"][child_idx]), ("Kind", st["child"][child_idx]))
    for name, vec in labels:
        text(surf, font, name, (rect.x + 8, y - 2), WHITE)
        y += 14
        for k, v in enumerate(vec):
            cx, cy = rect.x + 8 + (k % cols) * cw, y + (k // cols) * ch
            pygame.draw.rect(surf, color_ramp(float(v)), (cx, cy, max(cw - 0.5, 1), ch - 1))
            if name == "Kind":
                pygame.draw.rect(
                    surf,
                    (255, 90, 220) if st["from_b"][child_idx][k] else (80, 230, 240),
                    (cx, cy, max(cw - 0.5, 1), 1),
                )
                if st["mutated"][child_idx][k]:
                    pygame.draw.rect(surf, WHITE, (cx - 0.5, cy - 0.5, max(cw, 2), ch), 1)
        y += rows * ch + 6
    muts = int(st["mutated"][child_idx].sum())
    fb = int(st["from_b"][child_idx].sum())
    text(surf, font, f"{muts} mutiert, {fb}/{g} Gene näher an B", (rect.x + 8, rect.bottom - 18), (190, 190, 210))
    return child_idx


def draw_islands(surf: pygame.Surface, rect: pygame.Rect, snap: Snapshot, font: pygame.font.Font) -> None:
    """Inseln im Ring mit Migrationspfeilen (violett = Migration in dieser Generation)."""
    panel(surf, rect, "Inseln (Ring-Migration)", font)
    n = len(snap.islands)
    if n == 0:
        return
    cx, cy = rect.centerx, rect.centery + 8
    r = min(rect.w, rect.h) * 0.32
    pos = [
        (cx + r * math.cos(2 * math.pi * i / n - math.pi / 2), cy + r * math.sin(2 * math.pi * i / n - math.pi / 2))
        for i in range(n)
    ]
    moved = {(a, b) for a, b, _ in snap.migrations}
    for i in range(n):
        j = (i + 1) % n
        if n > 1:
            col = VIOLET if (i, j) in moved else (70, 74, 100)
            pygame.draw.line(surf, col, pos[i], pos[j], 4 if (i, j) in moved else 1)
            ang = math.atan2(pos[j][1] - pos[i][1], pos[j][0] - pos[i][0])
            mid = ((pos[i][0] + pos[j][0]) / 2, (pos[i][1] + pos[j][1]) / 2)
            pygame.draw.polygon(
                surf,
                col,
                [
                    (mid[0] + 7 * math.cos(ang), mid[1] + 7 * math.sin(ang)),
                    (mid[0] + 6 * math.cos(ang + 2.5), mid[1] + 6 * math.sin(ang + 2.5)),
                    (mid[0] + 6 * math.cos(ang - 2.5), mid[1] + 6 * math.sin(ang - 2.5)),
                ],
            )
    for i, isl in enumerate(snap.islands):
        pygame.draw.circle(surf, (50, 60, 110), pos[i], 15)
        pygame.draw.circle(surf, (255, 90, 80) if i in snap.restarted else (130, 150, 230), pos[i], 15, 2)
        text(surf, font, f"{isl['best']:.0f}", (pos[i][0], pos[i][1]), WHITE, center=True)


def draw_heatmap(surf: pygame.Surface, rect: pygame.Rect, heat: np.ndarray | None, font: pygame.font.Font) -> None:
    """MAP-Elites: Fitness je Zelle (Flugzeit horizontal, Kapselanteil vertikal)."""
    panel(surf, rect, "MAP-Elites", font)
    if heat is None:
        text(surf, font, "aus", (rect.x + 8, rect.y + 28), GREY)
        return
    bins = heat.shape[0]
    side = min(rect.w - 16, rect.h - 32)
    cell = side / bins
    finite = heat[np.isfinite(heat)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    for r in range(bins):
        for c in range(bins):
            v = heat[r, c]
            col = (30, 32, 50) if not np.isfinite(v) else color_ramp((v - lo) / ((hi - lo) or 1.0))
            pygame.draw.rect(surf, col, (rect.x + 8 + c * cell, rect.bottom - 8 - (r + 1) * cell, cell - 1, cell - 1))
    text(surf, font, f"{finite.size}", (rect.right - 28, rect.y + 5), (190, 190, 210))


def draw_radar(
    surf: pygame.Surface, rect: pygame.Rect, radar: tuple[tuple[str, ...], np.ndarray] | None, font: pygame.font.Font
) -> None:
    """Radardiagramm der wichtigsten Gene des besten Individuums (Typ B)."""
    panel(surf, rect, "Radar", font)
    if radar is None:
        text(surf, font, "nur Typ B", (rect.x + 8, rect.y + 28), GREY)
        return
    names, vals = radar
    n = len(names)
    cx, cy, rad = rect.centerx, rect.centery + 10, min(rect.w, rect.h) * 0.33
    for k in (0.5, 1.0):
        pygame.draw.polygon(
            surf,
            (60, 64, 96),
            [
                (
                    cx + rad * k * math.cos(2 * math.pi * i / n - math.pi / 2),
                    cy + rad * k * math.sin(2 * math.pi * i / n - math.pi / 2),
                )
                for i in range(n)
            ],
            1,
        )
    pts = []
    for i, v in enumerate(vals):
        a = 2 * math.pi * i / n - math.pi / 2
        pygame.draw.line(surf, (50, 54, 84), (cx, cy), (cx + rad * math.cos(a), cy + rad * math.sin(a)))
        pts.append((cx + rad * float(v) * math.cos(a), cy + rad * float(v) * math.sin(a)))
        text(
            surf,
            font,
            names[i][:4],
            (cx + (rad + 12) * math.cos(a), cy + (rad + 12) * math.sin(a)),
            (150, 160, 190),
            center=True,
        )
    pygame.draw.polygon(surf, (255, 205, 40), pts, 2)


def draw_legend(
    surf: pygame.Surface, pos: tuple[int, int], items: list[tuple[str, tuple[int, int, int]]], font: pygame.font.Font
) -> None:
    """Farblegende als Zeile."""
    x, y = pos
    for label, col in items:
        pygame.draw.circle(surf, col, (x + 5, y + 8), 5)
        img: Any = font.render(label, True, (200, 200, 220))
        surf.blit(img, (x + 14, y))
        x += 24 + img.get_width()
