"""Hauptmenü: Solo, Duell, Training ansehen, Replay, Ton, Beenden."""

from __future__ import annotations

import random
import time
from typing import TYPE_CHECKING

import pygame

from projekte.game.levels import campaign_files, campaign_level, level_from_seed
from projekte.game.render import text
from projekte.game.scenes.base import Scene
from projekte.mlops.registry import load_champion
from projekte.sim.level import Level

if TYPE_CHECKING:
    from projekte.game.app import App

TIERS = [("beginner", "Einsteiger"), ("medium", "Mittel"), ("pro", "Profi")]


class MenuScene(Scene):
    """Pfeiltasten wählen, links/rechts ändern, Enter startet."""

    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.sel = 0
        self.level_idx = 0
        self.tier_idx = 2
        self.seed = random.randrange(10000, 99999)
        self.champion = load_champion("autopilot")
        self.n_levels = len(campaign_files())
        self.t = 0.0
        self.msg = ""

    def items(self) -> list[tuple[str, bool]]:
        lvl = (
            f"Zufallslevel (Seed {self.seed})"
            if self.level_idx >= self.n_levels
            else campaign_level(self.level_idx).name
        )
        duel_ok = self.champion is not None
        return [
            ("Solo starten", True),
            ("Duell starten" + ("" if duel_ok else "  (kein freigegebener Champion)"), duel_ok),
            (f"Level:  <  {lvl}  >", True),
            (f"Gegner:  <  {TIERS[self.tier_idx][1]}  >", duel_ok),
            ("Training ansehen (Autopilot, Typ B)", True),
            ("Training ansehen (Flugplan, Typ A)", True),
            ("Replay: Champion fliegt das Level", duel_ok),
            ("Ton an/aus", True),
            ("Beenden", True),
        ]

    def _level(self) -> Level:
        return level_from_seed(self.seed) if self.level_idx >= self.n_levels else campaign_level(self.level_idx)

    def handle(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        n = len(self.items())
        if event.key == pygame.K_DOWN:
            self.sel = (self.sel + 1) % n
        elif event.key == pygame.K_UP:
            self.sel = (self.sel - 1) % n
        elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
            d = 1 if event.key == pygame.K_RIGHT else -1
            if self.sel == 2:
                self.level_idx = (self.level_idx + d) % (self.n_levels + 1)
                if self.level_idx >= self.n_levels:
                    self.seed = random.randrange(10000, 99999)
            elif self.sel == 3:
                self.tier_idx = (self.tier_idx + d) % len(TIERS)
        elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
            self._activate()
        elif event.key == pygame.K_ESCAPE:
            self.app.quit()

    def _activate(self) -> None:
        from pathlib import Path

        from projekte.game.scenes.play import PlayScene
        from projekte.game.scenes.replay import ReplayScene
        from projekte.game.scenes.train_view import TrainViewScene
        from projekte.mlops.config import load_config

        items = self.items()
        if not items[self.sel][1]:
            self.msg = "Nicht verfügbar: erst trainieren und promoten (train → promote)."
            return
        if self.sel == 0:
            self.app.change(PlayScene(self.app, self._level(), duel=False))
        elif self.sel == 1:
            self.app.change(PlayScene(self.app, self._level(), duel=True, tier=TIERS[self.tier_idx][0]))
        elif self.sel in (4, 5):
            cfg = load_config("configs/train_autopilot.toml" if self.sel == 4 else "configs/train_flightplan.toml")
            run_dir = Path("runs") / f"view-{time.strftime('%Y%m%d-%H%M%S')}"
            self.app.change(TrainViewScene(self.app, cfg, run_dir))
        elif self.sel == 6 and self.champion is not None:
            self.app.change(ReplayScene(self.app, self._level(), None, self.champion.tiers[TIERS[self.tier_idx][0]]))
        elif self.sel == 7:
            self.app.assets.toggle_mute()
        elif self.sel == 8:
            self.app.quit()

    def update(self, dt: float) -> None:
        self.t += dt

    def draw(self, screen: pygame.Surface) -> None:
        a = self.app.assets
        screen.blit(pygame.transform.smoothscale(a.background, (1280, 720)), (0, 0))
        from projekte.game.render import draw_rocket

        draw_rocket(
            screen,
            a,
            1060 + 30 * pygame.math.Vector2(1, 0).rotate(self.t * 40).x,
            330 + 10 * pygame.math.Vector2(0, 1).rotate(self.t * 90).y,
            0.2 * pygame.math.Vector2(1, 0).rotate(self.t * 60).x,
            True,
            int(self.t * 30),
        )
        text(screen, self.app.fonts["huge"], "SMART ROCKETS", (640, 110), (255, 215, 90), center=True)
        text(
            screen,
            self.app.fonts["mid"],
            "Mensch gegen einen Computergegner, der per genetischem Algorithmus entsteht",
            (640, 170),
            (190, 200, 230),
            center=True,
        )
        for i, (label, enabled) in enumerate(self.items()):
            sel = i == self.sel
            col = (
                (255, 255, 255)
                if sel and enabled
                else ((255, 215, 90) if enabled and sel else ((230, 230, 240) if enabled else (110, 110, 120)))
            )
            if sel:
                pygame.draw.rect(screen, (40, 50, 90), (360, 228 + i * 44, 560, 38), border_radius=6)
            text(screen, self.app.fonts["mid"], label, (640, 247 + i * 44), col, center=True)
        text(
            screen,
            self.app.fonts["small"],
            self.msg or "Hoch/Runter wählen, Links/Rechts ändern, Enter starten, M Ton, ESC beenden",
            (640, 680),
            (200, 150, 150) if self.msg else (160, 170, 200),
            center=True,
        )
        text(
            screen,
            self.app.fonts["small"],
            "Champion: " + (f"Version {self.champion.version}" if self.champion else "keiner freigegeben"),
            (1000, 700),
            (140, 150, 180),
        )
