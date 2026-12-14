"""Solo- und Duell-Modus: Mensch (Tastatur) gegen den freigegebenen Champion als Ghost."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pygame

from projekte.agents.autopilot_agent import AutopilotAgent
from projekte.agents.human_agent import HumanAgent
from projekte.game.hud import draw_duel_gap, draw_hud, draw_minimap
from projekte.game.render import TOP, WORLD_H, WORLD_W, LevelRenderer, Particles, draw_rocket, text
from projekte.game.scenes.base import Scene
from projekte.mlops.registry import Champion, load_champion
from projekte.sim.level import Level
from projekte.sim.physics import CRASHED, LANDED, TIMEOUT, Swarm
from projekte.sim.scoring import ScoreBreakdown, score_run

if TYPE_CHECKING:
    from projekte.game.app import App

TIER_LABELS = {
    "beginner": "Einsteiger (Generation 10)",
    "medium": "Mittel (Generation 50)",
    "pro": "Profi (bester Champion)",
}


def breakdown(sim: Swarm) -> ScoreBreakdown:
    """Punkte einer fertigen Rakete nach der gemeinsamen Formel."""
    end_t = (sim.finish_tick[0] if sim.finish_tick[0] >= 0 else sim.tick) * sim.cfg.dt
    return score_run(
        sim.level,
        bool(sim.status[0] == LANDED),
        int(sim.cp[0]),
        int(sim.caps[0].sum()),
        float(end_t),
        float(sim.fuel[0]),
        float(np.hypot(sim.vx[0], sim.vy[0])),
        float(sim.ang[0]),
        sim.cfg,
    )


class PlayScene(Scene):
    """Ein Level, ein Mensch, optional ein Computer-Ghost ohne Kollision mit dem Menschen."""

    def __init__(
        self, app: App, level: Level, duel: bool = False, tier: str = "pro", champion: Champion | None = None
    ) -> None:
        super().__init__(app)
        self.level, self.duel, self.tier = level, duel, tier
        self.renderer = LevelRenderer(level, app.assets)
        self.human = HumanAgent()
        self.sim = Swarm(level, 1)
        self.ghost: Swarm | None = None
        self.ghost_agent: AutopilotAgent | None = None
        self.ghost_genome: np.ndarray | None = None
        if duel:
            champ = champion or load_champion("autopilot")
            if champ is not None:
                self.ghost_genome = champ.tiers[tier]
                self.ghost = Swarm(level, 1)
                self.ghost_agent = AutopilotAgent(self.ghost_genome[None, :])
                self.ghost_agent.reset(self.ghost)
        self.inputs: list[int] = []
        self.countdown = 3.0
        self._last_beep = 4
        self._go_played = False
        self.acc = 0.0
        self.end_timer = 0.0
        self.particles = Particles()
        self.prev_cp, self.prev_caps = 0, 0
        self.done = False

    def on_enter(self) -> None:
        self.app.assets.start_music()

    def on_exit(self) -> None:
        self.app.assets.thrust(False)

    # ------------------------------------------------------------------ Eingabe
    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                from projekte.game.scenes.menu import MenuScene

                self.app.change(MenuScene(self.app))
            elif event.key == pygame.K_r:
                self.app.change(PlayScene(self.app, self.level, self.duel, self.tier))

    # ------------------------------------------------------------------ Logik
    def update(self, dt: float) -> None:
        self.particles.update(dt)
        if self.countdown > -1.0:
            self.countdown -= dt
        if self.countdown > 0:
            whole = math.ceil(self.countdown)
            if whole < self._last_beep and whole >= 1:
                self.app.assets.play("beep")
                self._last_beep = whole
            return
        if not self._go_played:
            self._go_played = True
            self.app.assets.play("go")
        if self.done:
            return
        self.acc += dt
        keys = pygame.key.get_pressed()
        step = self.sim.cfg.dt
        while self.acc >= step and not self.done:
            self.acc -= step
            self._tick(keys)

    def _tick(self, keys: pygame.key.ScancodeWrapper) -> None:
        up = keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        if self.sim.alive.any():
            self.human.set_keys(bool(up), bool(left), bool(right))
            thrust, torque = self.human.act(self.sim)
            self.inputs.append(int(up) | int(left) << 1 | int(right) << 2)
            self.sim.step(thrust, torque)
            self._events()
        if self.ghost is not None and self.ghost_agent is not None and self.ghost.alive.any():
            th, tq = self.ghost_agent.act(self.ghost)
            self.ghost.step(th, tq)
        if not self.sim.alive.any():
            self.end_timer += self.sim.cfg.dt
            if self.end_timer > 2.0:
                self._finish()

    def _events(self) -> None:
        a, s = self.app.assets, self.sim
        thrusting = bool(s.last_thrust[0] > 0)
        a.thrust(thrusting and s.alive[0])
        if thrusting:
            ux, uy = math.sin(s.ang[0]), -math.cos(s.ang[0])
            for _ in range(2):
                self.particles.emit(
                    s.x[0] - ux * 14,
                    s.y[0] - uy * 14,
                    -ux * 80 + np.random.uniform(-30, 30),
                    -uy * 80 + np.random.uniform(-30, 30),
                    0.35,
                    (255, 170, 60),
                )
        if s.cp[0] > self.prev_cp:
            a.play("checkpoint")
        if s.caps[0].sum() > self.prev_caps:
            a.play("capsule")
        self.prev_cp, self.prev_caps = int(s.cp[0]), int(s.caps[0].sum())
        if not s.alive[0]:
            a.thrust(False)
            if s.status[0] == LANDED:
                a.play("land")
            else:
                a.play("crash")
                self.particles.explode(float(s.x[0]), float(s.y[0]))

    def _finish(self) -> None:
        if self.done:
            return
        self.done = True
        if self.ghost is not None and self.ghost_agent is not None:
            limit = int(self.level.time_limit / self.ghost.cfg.dt) + 2
            while self.ghost.alive.any() and self.ghost.tick < limit:
                th, tq = self.ghost_agent.act(self.ghost)
                self.ghost.step(th, tq)
        self.app.last_replay = {"level": self.level, "inputs": list(self.inputs), "genome": self.ghost_genome}
        from projekte.game.scenes.results import ResultsScene

        self.app.change(
            ResultsScene(
                self.app,
                self.level,
                breakdown(self.sim),
                int(self.sim.status[0]),
                breakdown(self.ghost) if self.ghost is not None else None,
                int(self.ghost.status[0]) if self.ghost is not None else -1,
                self.duel,
                self.tier,
            )
        )

    # ------------------------------------------------------------------ Zeichnen
    def draw(self, screen: pygame.Surface) -> None:
        screen.fill((12, 12, 22))
        s, a = self.sim, self.app.assets
        world = self.renderer.render(s.t, int(s.cp[0]), s.caps[0])
        screen.blit(world, (0, TOP))
        off = (0, TOP)
        if self.ghost is not None:
            g = self.ghost
            if g.status[0] != CRASHED and g.status[0] != TIMEOUT:
                draw_rocket(
                    screen,
                    a,
                    float(g.x[0]),
                    float(g.y[0]),
                    float(g.ang[0]),
                    bool(g.last_thrust[0] > 0),
                    g.tick,
                    ghost=True,
                    offset=off,
                )
        if s.status[0] != CRASHED and s.status[0] != TIMEOUT:
            draw_rocket(
                screen,
                a,
                float(s.x[0]),
                float(s.y[0]),
                float(s.ang[0]),
                bool(s.last_thrust[0] > 0 and s.alive[0]),
                s.tick,
                offset=off,
            )
        self.particles.draw(screen, off)
        draw_hud(screen, self.app.fonts, s, "Mensch", self.level.name)
        if self.ghost is not None:
            prog_h = float(s.nav.progress(s.cp, s.x, s.y)[0]) if s.alive[0] else float(s.best_progress[0])
            prog_g = (
                float(self.ghost.nav.progress(self.ghost.cp, self.ghost.x, self.ghost.y)[0])
                if self.ghost.alive[0]
                else float(self.ghost.best_progress[0])
            )
            if self.ghost.status[0] == LANDED:
                prog_g = s.nav.total
            draw_duel_gap(screen, self.app.fonts, prog_h - prog_g, self.ghost.status[0] == LANDED)
            draw_minimap(screen, self.level, s, self.ghost)
        self._side_panel(screen)
        if self.countdown > 0:
            n = math.ceil(self.countdown)
            text(screen, self.app.fonts["huge"], str(n), (WORLD_W / 2, TOP + WORLD_H / 2), (255, 255, 255), center=True)
        elif self.countdown > -0.8:
            text(screen, self.app.fonts["huge"], "LOS!", (WORLD_W / 2, TOP + WORLD_H / 2), (120, 255, 160), center=True)
        if not s.alive[0] and s.status[0] != LANDED:
            text(
                screen,
                self.app.fonts["big"],
                "ABGESTÜRZT" if s.status[0] == CRASHED else "ZEIT ABGELAUFEN",
                (WORLD_W / 2, TOP + 100),
                (255, 90, 70),
                center=True,
            )
        elif s.status[0] == LANDED:
            text(screen, self.app.fonts["big"], "GELANDET!", (WORLD_W / 2, TOP + 100), (120, 255, 160), center=True)

    def _side_panel(self, screen: pygame.Surface) -> None:
        f, m = self.app.fonts["small"], self.app.fonts["mid"]
        x = WORLD_W + 16
        pygame.draw.rect(screen, (22, 24, 40), (WORLD_W, 0, 280, 720))
        text(screen, m, "Duell" if self.duel else "Solo", (x, 14), (255, 215, 90))
        text(screen, f, self.level.name, (x, 48))
        text(
            screen,
            f,
            f"Par-Zeit {self.level.par_time:.0f}s  Limit {self.level.time_limit:.0f}s",
            (x, 70),
            (170, 170, 190),
        )
        text(
            screen,
            f,
            f"Checkpoints {len(self.level.checkpoints)}  Kapseln {len(self.level.capsules)}",
            (x, 90),
            (170, 170, 190),
        )
        if self.duel and self.ghost is not None:
            text(screen, f, "Gegner: " + TIER_LABELS[self.tier], (x, 126), (110, 170, 255))
            text(
                screen,
                f,
                f"Computer: {'gelandet' if self.ghost.status[0] == LANDED else ('abgestürzt' if self.ghost.status[0] in (CRASHED, TIMEOUT) else 'fliegt')}",
                (x, 148),
                (110, 170, 255),
            )
        for i, line in enumerate(
            [
                "Steuerung",
                "↑ / W / Leertaste  Schub",
                "← →  /  A D  Drehen",
                "R  Neustart",
                "ESC  Menü",
                "M  Ton an/aus",
                "",
                "Landen: langsam, aufrecht,",
                "auf der Plattform, nach",
                "allen Checkpoints.",
            ]
        ):
            text(
                screen,
                f,
                line.replace("↑", "Hoch").replace("←", "Links").replace("→", "Rechts"),
                (x, 520 + i * 18 - 80),
                (190, 190, 210) if i else (255, 215, 90),
            )
