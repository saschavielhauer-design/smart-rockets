"""Anwendung: Fenster, Hauptschleife, Szenenwechsel und Start aus der CLI."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pygame

from projekte.game.assets import Assets
from projekte.game.scenes.base import Scene

WINDOW = (1280, 720)


class App:
    """Hält Fenster, Assets, Schriften und die aktive Szene."""

    def __init__(self, headless: bool = False) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        pygame.init()
        pygame.display.set_caption("Smart Rockets")
        self.screen = pygame.display.set_mode(WINDOW)
        self.clock = pygame.time.Clock()
        self.assets = Assets()
        self.fonts = {
            "small": pygame.font.Font(None, 22),
            "mid": pygame.font.Font(None, 30),
            "big": pygame.font.Font(None, 56),
            "huge": pygame.font.Font(None, 96),
        }
        self.scene: Scene | None = None
        self.running = True
        self.last_replay: dict[str, object] | None = None

    def change(self, scene: Scene) -> None:
        """Wechselt die Szene."""
        if self.scene is not None:
            self.scene.on_exit()
        self.scene = scene
        scene.on_enter()

    def quit(self) -> None:
        """Beendet die Hauptschleife."""
        self.running = False

    def step(self, dt: float, events: list[pygame.event.Event] | None = None) -> None:
        """Ein Frame: Ereignisse, Update, Zeichnen."""
        assert self.scene is not None
        for e in pygame.event.get() if events is None else events:
            if e.type == pygame.QUIT:
                self.quit()
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_m and not getattr(self.scene, "captures_text", False):
                self.assets.toggle_mute()
            else:
                self.scene.handle(e)
        self.scene.update(dt)
        self.scene.draw(self.screen)
        pygame.display.flip()

    def run(self, scene: Scene) -> None:
        """Hauptschleife mit 60 FPS."""
        self.change(scene)
        self.assets.start_music()
        while self.running:
            dt = min(self.clock.tick(60) / 1000.0, 0.1)
            self.step(dt)
        self.assets.thrust(False)
        if self.scene is not None:
            self.scene.on_exit()
        pygame.quit()

    def screenshot(self, path: str | Path) -> None:
        """Speichert das aktuelle Bild (für Tests und Doku)."""
        pygame.image.save(self.screen, str(path))


def run_app(a: argparse.Namespace) -> int:
    """Startet das Spiel für die CLI-Befehle play, duel, train-view und replay."""
    from projekte.game.levels import campaign_level, level_from_seed
    from projekte.game.scenes.menu import MenuScene
    from projekte.game.scenes.play import PlayScene
    from projekte.game.scenes.replay import ReplayScene
    from projekte.game.scenes.train_view import TrainViewScene
    from projekte.mlops.registry import load_champion

    app = App()
    cmd = a.command
    scene: Scene
    if cmd == "play":
        scene = PlayScene(app, campaign_level(a.level - 1), duel=False)
    elif cmd == "duel":
        champ = load_champion("autopilot")
        if champ is None:
            print("Kein freigegebener Champion: starte Solo-Modus. (train → promote)")
            scene = PlayScene(app, campaign_level((a.level or 1) - 1), duel=False)
        else:
            lvl = level_from_seed(a.seed) if a.seed is not None else campaign_level((a.level or 1) - 1)
            scene = PlayScene(app, lvl, duel=True, tier=a.tier)
    elif cmd == "train-view":
        from projekte.cli import _cfg_from_args, _run_dir

        cfg = _cfg_from_args(a)
        scene = TrainViewScene(app, cfg, _run_dir(a, cfg), resume=a.resume)
    elif cmd == "replay":
        lvl = level_from_seed(a.seed) if a.seed is not None else campaign_level((a.level or 1) - 1)
        scene = ReplayScene(app, lvl, human_inputs=None, genome=None, genome_type=a.genome_type)
    else:
        scene = MenuScene(app)
    app.run(scene)
    return 0
