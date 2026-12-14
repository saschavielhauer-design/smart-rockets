"""Ergebnisbildschirm: Punkte-Aufschlüsselung, Medaille, lokale Bestenliste (JSON je Level)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pygame

from projekte.game.render import text
from projekte.game.scenes.base import Scene
from projekte.sim.level import Level
from projekte.sim.physics import CRASHED, LANDED
from projekte.sim.scoring import ScoreBreakdown, medal_for

if TYPE_CHECKING:
    from projekte.game.app import App

HIGHSCORE_DIR = Path("data/highscores")
MEDAL_COLORS = {"Gold": (255, 205, 40), "Silber": (200, 205, 215), "Bronze": (205, 130, 70), "": (90, 90, 100)}


def highscore_path(level: Level, root: Path = HIGHSCORE_DIR) -> Path:
    """Datei der Bestenliste dieses Levels."""
    return root / (re.sub(r"[^A-Za-z0-9äöüÄÖÜß_-]+", "_", level.name).strip("_") + ".json")


def load_highscores(level: Level, root: Path = HIGHSCORE_DIR) -> list[dict[str, object]]:
    """Liest die Bestenliste (leer, wenn es noch keine gibt)."""
    p = highscore_path(level, root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def add_highscore(level: Level, score: int, medal: str, root: Path = HIGHSCORE_DIR) -> list[dict[str, object]]:
    """Trägt ein Ergebnis ein, sortiert und kürzt auf die besten zehn."""
    root.mkdir(parents=True, exist_ok=True)
    entries = load_highscores(level, root)
    entries.append({"score": score, "medal": medal, "date": time.strftime("%Y-%m-%d %H:%M")})
    entries.sort(key=lambda e: -int(e["score"]))  # type: ignore[call-overload]
    entries = entries[:10]
    highscore_path(level, root).write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    return entries


class ResultsScene(Scene):
    """Zeigt Mensch (und im Duell den Computer) nebeneinander."""

    def __init__(
        self,
        app: App,
        level: Level,
        human: ScoreBreakdown,
        human_status: int,
        ghost: ScoreBreakdown | None = None,
        ghost_status: int = -1,
        duel: bool = False,
        tier: str = "pro",
    ) -> None:
        super().__init__(app)
        self.level, self.human, self.hs, self.ghost, self.gs, self.duel, self.tier = (
            level,
            human,
            human_status,
            ghost,
            ghost_status,
            duel,
            tier,
        )
        self.medal = medal_for(human.total, level) if human_status == LANDED else ""
        self.scores = add_highscore(level, human.total, self.medal) if human.total > 0 else load_highscores(level)

    def handle(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        from projekte.game.scenes.menu import MenuScene
        from projekte.game.scenes.play import PlayScene
        from projekte.game.scenes.replay import ReplayScene

        if event.key in (pygame.K_RETURN, pygame.K_r):
            self.app.change(PlayScene(self.app, self.level, self.duel, self.tier))
        elif event.key == pygame.K_ESCAPE:
            self.app.change(MenuScene(self.app))
        elif event.key == pygame.K_p and self.app.last_replay:
            rp = self.app.last_replay
            self.app.change(ReplayScene(self.app, rp["level"], rp["inputs"], rp["genome"]))  # type: ignore[arg-type]

    def draw(self, screen: pygame.Surface) -> None:
        screen.fill((14, 16, 30))
        f, m, b = self.app.fonts["small"], self.app.fonts["mid"], self.app.fonts["big"]
        text(screen, b, "Ergebnis: " + self.level.name, (640, 50), (255, 215, 90), center=True)
        cols = [("Mensch", self.human, self.hs, 220)] + ([("Computer", self.ghost, self.gs, 560)] if self.ghost else [])
        for title, bd, status, x in cols:
            text(screen, m, title, (x, 110), (110, 170, 255) if title == "Computer" else (255, 255, 255))
            state = "gelandet" if status == LANDED else ("abgestürzt" if status == CRASHED else "Zeit abgelaufen")
            text(screen, f, state, (x, 138), (120, 240, 150) if status == LANDED else (255, 120, 100))
            rows = [
                ("Landung", bd.landing),
                ("Checkpoints", bd.checkpoints),
                ("Kapseln", bd.capsules),
                ("Zeitbonus", bd.time_bonus),
                ("Treibstoff", bd.fuel),
                ("Landequalität", bd.quality),
            ]
            for i, (name, val) in enumerate(rows):
                text(screen, f, name, (x, 175 + i * 28))
                text(screen, f, f"{val:5d}", (x + 190, 175 + i * 28))
            pygame.draw.line(screen, (120, 120, 140), (x, 350), (x + 250, 350))
            text(screen, m, "Summe", (x, 362))
            text(screen, m, f"{bd.total:5d}", (x + 170, 362), (255, 215, 90))
        if self.ghost is not None:
            hw = (self.human.total, -1) > (self.ghost.total, -1)
            tie = self.human.total == self.ghost.total
            msg, col = (
                ("Unentschieden", (230, 230, 230))
                if tie
                else (("Du gewinnst das Duell!", (120, 255, 160)) if hw else ("Der Computer gewinnt.", (255, 130, 110)))
            )
            text(screen, b, msg, (390, 450), col, center=True)
        col = MEDAL_COLORS[self.medal]
        pygame.draw.circle(screen, col, (1010, 170), 50)
        pygame.draw.circle(screen, (30, 30, 40), (1010, 170), 50, 4)
        text(screen, m, self.medal or "keine", (1010, 170), (20, 20, 20), center=True)
        text(screen, m, "Medaille", (1010, 245), (200, 200, 220), center=True)
        text(screen, m, "Bestenliste", (900, 300), (255, 215, 90))
        for i, e in enumerate(self.scores[:8]):
            text(screen, f, f"{i + 1}.  {e['score']:5}   {e['medal'] or '-':7}  {e['date']}", (900, 335 + i * 24))
        text(
            screen,
            f,
            "ENTER / R  nochmal     P  Replay ansehen     ESC  Menü",
            (640, 680),
            (190, 190, 210),
            center=True,
        )
