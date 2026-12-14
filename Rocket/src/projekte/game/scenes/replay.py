"""Replay: deterministisch aus Level, Eingaben (Mensch) und Genom (Computer), nebeneinander im selben Level."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pygame

from projekte.agents.autopilot_agent import AutopilotAgent
from projekte.agents.flightplan_agent import FlightPlanAgent
from projekte.game.render import TOP, WORLD_H, WORLD_W, LevelRenderer, draw_rocket, text
from projekte.game.scenes.base import Scene
from projekte.sim.level import Level
from projekte.sim.physics import CRASHED, LANDED, TIMEOUT, Swarm

if TYPE_CHECKING:
    from projekte.game.app import App

SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


class _HumanReplay:
    """Spielt aufgezeichnete Tasteneingaben ab."""

    def __init__(self, inputs: list[int]) -> None:
        self.inputs = inputs

    def reset(self, sim: Swarm) -> None:
        """Nichts zu tun."""

    def act(self, sim: Swarm) -> tuple[np.ndarray, np.ndarray]:
        """Eingabe des aktuellen Ticks (0 danach)."""
        k = self.inputs[sim.tick] if sim.tick < len(self.inputs) else 0
        return np.full(sim.n, float(k & 1)), np.full(sim.n, float((k >> 2) & 1) - float((k >> 1) & 1))


class ReplayScene(Scene):
    """Mensch (gold) und Computer (blau) im selben Level; Tempo und Pause einstellbar."""

    def __init__(
        self,
        app: App,
        level: Level,
        human_inputs: list[int] | None,
        genome: np.ndarray | None,
        genome_type: str = "autopilot",
        horizon: int | None = None,
    ) -> None:
        super().__init__(app)
        self.level, self.inputs, self.genome, self.gtype, self.horizon = (
            level,
            human_inputs,
            genome,
            genome_type,
            horizon,
        )
        self.renderer = LevelRenderer(level, app.assets)
        self.speed_idx = 2
        self.paused = False
        self.msg = ""
        if genome is None and human_inputs is None:
            self._load_champion()
        self._restart()

    def _load_champion(self) -> None:
        from projekte.mlops.registry import load_champion

        champ = load_champion(self.gtype)
        if champ is None:
            self.msg = "Kein freigegebener Champion vorhanden."
            return
        self.genome = champ.genome
        if self.gtype == "flightplan" and champ.extra:
            self.horizon = champ.extra.get("horizon")  # type: ignore[assignment]

    def _restart(self) -> None:
        self.acc = 0.0
        self.human_sim = Swarm(self.level, 1) if self.inputs is not None else None
        self.human_agent = _HumanReplay(self.inputs) if self.inputs is not None else None
        self.cpu_sim = Swarm(self.level, 1) if self.genome is not None else None
        self.cpu_agent: AutopilotAgent | FlightPlanAgent | None = None
        if self.genome is not None:
            self.cpu_agent = (
                AutopilotAgent(self.genome[None, :])
                if self.gtype == "autopilot"
                else FlightPlanAgent(self.genome[None, :], self.horizon)
            )
            self.cpu_agent.reset(self.cpu_sim)  # type: ignore[arg-type]

    def handle(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            from projekte.game.scenes.menu import MenuScene

            self.app.change(MenuScene(self.app))
        elif event.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif event.key == pygame.K_r:
            self._restart()
        elif event.key == pygame.K_RIGHT:
            self.speed_idx = min(self.speed_idx + 1, len(SPEEDS) - 1)
        elif event.key == pygame.K_LEFT:
            self.speed_idx = max(self.speed_idx - 1, 0)

    def update(self, dt: float) -> None:
        if self.paused:
            return
        self.acc += dt * SPEEDS[self.speed_idx]
        step = 1 / 60
        while self.acc >= step:
            self.acc -= step
            for sim, agent in ((self.human_sim, self.human_agent), (self.cpu_sim, self.cpu_agent)):
                if sim is not None and agent is not None and sim.alive.any():
                    th, tq = agent.act(sim)
                    sim.step(th, tq)

    def draw(self, screen: pygame.Surface) -> None:
        screen.fill((12, 12, 22))
        ref = self.human_sim or self.cpu_sim
        if ref is None:
            text(screen, self.app.fonts["mid"], self.msg or "Nichts zum Abspielen.", (640, 360), center=True)
            return
        world = self.renderer.render(ref.t, int(ref.cp[0]), ref.caps[0])
        screen.blit(world, (0, TOP))
        pygame.draw.rect(screen, (18, 20, 34), (0, 0, 1280, TOP))
        for sim, ghost, name, col in (
            (self.human_sim, False, "Mensch", (255, 215, 90)),
            (self.cpu_sim, True, "Computer", (110, 170, 255)),
        ):
            if sim is None:
                continue
            if sim.status[0] not in (CRASHED, TIMEOUT):
                draw_rocket(
                    screen,
                    self.app.assets,
                    float(sim.x[0]),
                    float(sim.y[0]),
                    float(sim.ang[0]),
                    bool(sim.last_thrust[0] > 0),
                    sim.tick,
                    ghost=ghost,
                    offset=(0, TOP),
                )
            state = (
                "gelandet"
                if sim.status[0] == LANDED
                else ("abgestürzt" if sim.status[0] in (CRASHED, TIMEOUT) else "fliegt")
            )
            text(
                screen,
                self.app.fonts["small"],
                f"{name}: {state}  CP {int(sim.cp[0])}  Kapseln {int(sim.caps[0].sum())}",
                (10 + (0 if not ghost else 330), 13),
                col,
            )
        text(
            screen,
            self.app.fonts["small"],
            f"Tempo x{SPEEDS[self.speed_idx]}   Leertaste Pause   Links/Rechts Tempo   R Neustart   ESC Menü",
            (10, 700),
            (180, 190, 210),
        )
        text(screen, self.app.fonts["mid"], self.level.name, (WORLD_W + 20, 20), (255, 215, 90))
        text(screen, self.app.fonts["small"], "deterministischer Replay", (WORLD_W + 20, 50), (180, 190, 210))
        _ = WORLD_H
