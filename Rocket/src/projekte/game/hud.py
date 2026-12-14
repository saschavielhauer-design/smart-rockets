"""HUD: Treibstoff, Geschwindigkeit, Winkel, Zeit, Punkte, Landefreigabe, Minikarte im Duell."""

from __future__ import annotations

import pygame

from projekte.game.render import TOP, WORLD_H, WORLD_W, text
from projekte.sim.level import Level
from projekte.sim.physics import Swarm
from projekte.sim.scoring import score_run


def landing_clear(sim: Swarm, i: int = 0) -> bool:
    """Landefreigabe (grün), wenn alle Landebedingungen aktuell erfüllt wären."""
    c = sim.cfg
    return bool(
        sim.cp[i] >= len(sim.level.checkpoints)
        and (sim.vx[i] ** 2 + sim.vy[i] ** 2) ** 0.5 < c.land_vmax
        and abs(sim.vx[i]) < c.land_vxmax
        and abs(sim.ang[i]) < c.land_amax
        and abs(sim.angv[i]) < c.land_wmax
    )


def live_score(sim: Swarm, i: int = 0) -> int:
    """Punkte, die aktuell sicher sind (Checkpoints + Kapseln)."""
    return score_run(sim.level, False, int(sim.cp[i]), int(sim.caps[i].sum()), sim.t, float(sim.fuel[i])).total


def draw_hud(surf: pygame.Surface, fonts: dict[str, pygame.font.Font], sim: Swarm, name: str, level_name: str) -> None:
    """Obere Leiste mit allen Anzeigen für die menschliche Rakete."""
    pygame.draw.rect(surf, (18, 20, 34), (0, 0, WORLD_W, TOP))
    f = fonts["small"]
    fuel = float(sim.fuel[0]) / sim.cfg.fuel_capacity
    pygame.draw.rect(surf, (60, 60, 70), (10, 12, 120, 16), border_radius=3)
    col = (80, 220, 110) if fuel > 0.3 else (240, 80, 60)
    pygame.draw.rect(surf, col, (10, 12, int(120 * fuel), 16), border_radius=3)
    text(surf, f, "Treibstoff", (16, 13), (10, 10, 10))
    speed = (sim.vx[0] ** 2 + sim.vy[0] ** 2) ** 0.5
    text(surf, f, f"Tempo {speed:4.0f}", (150, 13))
    text(surf, f, f"Winkel {sim.ang[0] * 57.2958:5.0f}°", (250, 13))
    text(surf, f, f"Zeit {sim.t:5.1f}s", (360, 13))
    text(surf, f, f"Punkte {live_score(sim)}", (460, 13), (255, 215, 90))
    text(surf, f, f"CP {int(sim.cp[0])}/{len(sim.level.checkpoints)}", (580, 13))
    clear = landing_clear(sim)
    pygame.draw.circle(surf, (60, 230, 100) if clear else (90, 40, 40), (680, 20), 9)
    text(
        surf,
        f,
        "Landung frei" if clear else "Landung gesperrt",
        (696, 13),
        (120, 240, 150) if clear else (170, 110, 110),
    )
    text(surf, f, level_name, (WORLD_W - 10 - f.size(level_name)[0], 13), (190, 190, 210))


def draw_minimap(
    surf: pygame.Surface,
    level: Level,
    human: Swarm,
    ghost: Swarm | None,
    pos: tuple[int, int] = (WORLD_W - 210, TOP + WORLD_H - 140),
) -> None:
    """Minikarte mit beiden Raketen (Duell)."""
    w, h = 200, int(200 * WORLD_H / WORLD_W)
    mini = pygame.Surface((w, h), pygame.SRCALPHA)
    mini.fill((10, 10, 20, 170))
    sx = w / WORLD_W
    for poly in level.walls:
        pygame.draw.polygon(mini, (120, 110, 130, 220), [(x * sx, y * sx) for x, y in poly])
    p = level.platform
    pygame.draw.rect(mini, (60, 230, 100), (p.x * sx, p.y * sx, p.w * sx, 3))
    for c in level.checkpoints:
        pygame.draw.circle(mini, (110, 170, 255), (c.x * sx, c.y * sx), max(2, c.r * sx), 1)
    pygame.draw.circle(mini, (255, 215, 60), (human.x[0] * sx, human.y[0] * sx), 4)
    if ghost is not None:
        pygame.draw.circle(mini, (70, 150, 255), (ghost.x[0] * sx, ghost.y[0] * sx), 4)
    pygame.draw.rect(mini, (200, 200, 220), (0, 0, w, h), 1)
    surf.blit(mini, pos)


def draw_duel_gap(surf: pygame.Surface, fonts: dict[str, pygame.font.Font], gap_px: float, ghost_done: bool) -> None:
    """Live-Abstand zum Gegner (Weglänge entlang des Parcours)."""
    ahead = gap_px >= 0
    msg = f"{abs(gap_px):4.0f} px {'vor' if ahead else 'hinter'} dem Computer"
    col = (110, 240, 140) if ahead else (255, 120, 100)
    text(
        surf,
        fonts["mid"],
        msg + ("  (Computer im Ziel)" if ghost_done else ""),
        (WORLD_W / 2, TOP + 22),
        col,
        center=True,
    )
