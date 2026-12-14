"""Training live ansehen: Schwarm, Speedup, Rückspulen, Genom-Streifen, Inseln, MAP-Elites, Radar."""

from __future__ import annotations

import multiprocessing as mp
import queue
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pygame

from projekte.game.panels import (
    draw_curve,
    draw_genome_strip,
    draw_heatmap,
    draw_islands,
    draw_legend,
    draw_radar,
)
from projekte.game.render import MODE_COLORS, ORIGIN_COLORS, TOP, LevelRenderer, draw_swarm, text
from projekte.game.scenes.base import Scene
from projekte.game.snapshot import RECORD_EVERY, Snapshot, ViewData
from projekte.game.train_worker import worker_main
from projekte.mlops.config import RunConfig
from projekte.sim.level import Level

if TYPE_CHECKING:
    from projekte.game.app import App

SPEEDS = [1, 2, 5, 10, 50, 0]  # 0 = Turbo
SPEED_LABEL = ["x1", "x2", "x5", "x10", "x50", "Turbo"]
TURBO_EVERY = 5
GREY_C, LANDED_C = (105, 105, 118), (90, 240, 130)
GRID_POS = [(0, TOP), (500, TOP), (0, TOP + 320), (500, TOP + 320)]
PX, PW = 1008, 264


class TrainViewScene(Scene):
    """Der GA läuft in einem eigenen Prozess; hier wird jede Generation als Schwarm abgespielt."""

    def __init__(self, app: App, cfg: RunConfig, run_dir: Path, resume: bool = False) -> None:
        super().__init__(app)
        self.cfg, self.run_dir, self.resume = cfg, run_dir, resume
        ctx = mp.get_context("spawn")
        self.queue: Any = ctx.Queue(3)
        self.stop: Any = ctx.Event()
        self.record_every: Any = ctx.Value("i", 1)
        self.proc: Any = ctx.Process(
            target=worker_main, args=(cfg, run_dir, resume, self.queue, self.stop, self.record_every)
        )
        self.pending: deque[Snapshot] = deque()
        self.history: list[Snapshot] = []
        self.rows: list[dict[str, float]] = []
        self.cur: Snapshot | None = None
        self.cur_hist = -1
        self.frame = 0.0
        self.speed_idx = 0
        self.paused = False
        self.child_idx = 0
        self.grid = cfg.genome_type == "autopilot"
        self.finished = False
        self.error = False
        self.renderers: dict[str, LevelRenderer] = {}
        self.max_hist = 25

    # ------------------------------------------------------------------ Lebenszyklus
    def on_enter(self) -> None:
        self.proc.start()
        self.app.assets.start_music()

    def on_exit(self) -> None:
        self.stop.set()
        for _ in range(100):  # Queue leeren, damit der Prozess seine Puffer loswird und sich beenden kann
            try:
                while True:
                    self.queue.get_nowait()
            except (queue.Empty, OSError):
                pass
            self.proc.join(timeout=0.2)
            if not self.proc.is_alive():
                return
        self.proc.terminate()

    # ------------------------------------------------------------------ Eingabe
    def handle(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        k = event.key
        if k == pygame.K_ESCAPE:
            from projekte.game.scenes.menu import MenuScene

            self.app.change(MenuScene(self.app))
        elif k == pygame.K_SPACE:
            self.paused = not self.paused
        elif pygame.K_1 <= k <= pygame.K_6:
            self.speed_idx = k - pygame.K_1
            self.record_every.value = TURBO_EVERY if SPEEDS[self.speed_idx] == 0 else 1
        elif k == pygame.K_TAB:
            self.child_idx += 1
        elif k == pygame.K_g:
            self.grid = not self.grid
        elif k == pygame.K_LEFT:
            self._goto_history(self.cur_hist - 1 if self.cur_hist >= 0 else len(self.history) - 2)
        elif k == pygame.K_RIGHT:
            self._next(force=True)

    def _goto_history(self, idx: int) -> None:
        if 0 <= idx < len(self.history):
            self.cur_hist, self.cur, self.frame = idx, self.history[idx], 0.0
            self.paused = True

    # ------------------------------------------------------------------ Logik
    def _poll(self) -> None:
        try:
            while True:
                snap = self.queue.get_nowait()
                if snap.done:
                    self.finished, self.error = True, bool(snap.stats.get("error"))
                else:
                    self.pending.append(snap)
        except (queue.Empty, OSError):
            pass

    def _next(self, force: bool = False) -> None:
        if self.cur_hist >= 0 and self.cur_hist < len(self.history) - 1:
            self.cur_hist += 1
            self.cur, self.frame = self.history[self.cur_hist], 0.0
            return
        if self.pending:
            snap = self.pending.popleft()
            self.history.append(snap)
            if len(self.history) > self.max_hist:
                self.history.pop(0)
            self.rows.append(snap.stats)
            self.cur, self.cur_hist, self.frame = snap, -1, 0.0
            if self.paused and not force:
                self.paused = False

    def _playback_done(self) -> bool:
        if self.cur is None or not self.cur.views:
            return True
        return all(self.frame >= len(v.trace) - 1 for v in self.cur.views)

    def update(self, dt: float) -> None:
        self._poll()
        turbo = SPEEDS[self.speed_idx] == 0
        if self.cur is None or (self._playback_done() and not self.paused) or (turbo and self.pending):
            self._next()
        if self.cur is not None and not self.paused:
            self.frame += 0.25 * (200.0 if turbo else SPEEDS[self.speed_idx])

    # ------------------------------------------------------------------ Zeichnen
    def _renderer(self, view: ViewData) -> LevelRenderer:
        level = Level.from_dict(view.level)
        r = self.renderers.get(level.key)
        if r is None:
            if len(self.renderers) > 12:
                self.renderers.clear()
            r = self.renderers[level.key] = LevelRenderer(level, self.app.assets)
        return r

    def _colors(self, view: ViewData, snap: Snapshot, fi: int) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        fr = view.trace[fi]
        status, mode = fr[:, 3], fr[:, 4]
        origin = snap.eval_origin[view.members]
        use_mode = self.cfg.genome_type == "autopilot"
        cols: list[tuple[int, int, int]] = []
        for i in range(len(fr)):
            if status[i] == 2:
                cols.append(LANDED_C)
            elif status[i] != 0:
                cols.append(GREY_C)
            elif use_mode:
                cols.append(MODE_COLORS[int(mode[i])])
            else:
                cols.append(ORIGIN_COLORS[int(origin[i])])
        order = np.argsort(status != 0)[::-1]  # Abgestürzte zuerst zeichnen, Aktive obenauf
        return order, cols

    def draw(self, screen: pygame.Surface) -> None:
        f, m = self.app.fonts["small"], self.app.fonts["mid"]
        screen.fill((12, 12, 22))
        snap = self.cur
        pygame.draw.rect(screen, (18, 20, 34), (0, 0, 1280, TOP))
        title = "Typ B: Autopilot" if self.cfg.genome_type == "autopilot" else "Typ A: Flugplan"
        text(screen, m, f"Training ansehen: {title}", (10, 10), (255, 215, 90))
        info = (
            "Warte auf erste Generation ..."
            if snap is None
            else f"Generation {snap.gen}/{self.cfg.generations}   Evaluationen {int(snap.stats['evaluations'])}   Tempo {SPEED_LABEL[self.speed_idx]}{'   PAUSE' if self.paused else ''}"
        )
        if self.finished and not self.pending:
            info = (
                "Training beendet"
                + (" (Fehler, siehe Konsole)" if self.error else "")
                + f"  Artefakte in {self.run_dir}"
            )
        text(screen, f, info, (380, 14))
        if snap is not None:
            self._draw_world(screen, snap)
            self._draw_panels(screen, snap)
        text(
            screen,
            f,
            "SPACE Pause   1-6 Tempo (x1 x2 x5 x10 x50 Turbo)   Links/Rechts Generation   TAB Kind   G Raster/Einzel   ESC Menü",
            (10, 700),
            (170, 180, 205),
        )

    def _draw_world(self, screen: pygame.Surface, snap: Snapshot) -> None:
        if not snap.views:
            text(
                screen,
                self.app.fonts["mid"],
                "(Turbo: Generation ohne Aufzeichnung)",
                (500, 340),
                (150, 150, 170),
                center=True,
            )
            return
        views = snap.views[:4] if self.grid and len(snap.views) > 1 else snap.views[:1]
        scale = 0.5 if len(views) > 1 else 1.0
        for k, view in enumerate(views):
            fi = int(min(self.frame, len(view.trace) - 1))
            r = self._renderer(view)
            world = r.render(fi * RECORD_EVERY / 60.0)
            ox, oy = GRID_POS[k] if scale < 1 else (0, TOP)
            if scale < 1:
                screen.blit(pygame.transform.smoothscale(world, (500, 320)), (ox, oy))
                pygame.draw.rect(screen, (60, 64, 96), (ox, oy, 500, 320), 1)
                text(screen, self.app.fonts["small"], r.level.name, (ox + 6, oy + 4), (255, 255, 255))
            else:
                screen.blit(world, (ox, oy))
            order, cols = self._colors(view, snap, fi)
            fr = view.trace[fi]
            draw_swarm(
                screen,
                fr[order, 0],
                fr[order, 1],
                fr[order, 2],
                [cols[i] for i in order],
                scale,
                (ox, oy),
                size=6.0 if scale == 1 else 5.0,
            )
        if self.cfg.genome_type == "autopilot":
            draw_legend(
                screen,
                (10, TOP + 646 - 8),
                [
                    ("Wegpunkt", MODE_COLORS[0]),
                    ("Kapsel", MODE_COLORS[1]),
                    ("Landung", MODE_COLORS[2]),
                    ("Ausweichen", MODE_COLORS[3]),
                    ("gelandet", LANDED_C),
                    ("abgestürzt", GREY_C),
                ],
                self.app.fonts["small"],
            )
        else:
            draw_legend(
                screen,
                (10, TOP + 646 - 8),
                [
                    ("Elite", ORIGIN_COLORS[1]),
                    ("Crossover", ORIGIN_COLORS[2]),
                    ("mutiert", ORIGIN_COLORS[3]),
                    ("Migrant", ORIGIN_COLORS[4]),
                    ("Zufall", ORIGIN_COLORS[0]),
                    ("abgestürzt", GREY_C),
                ],
                self.app.fonts["small"],
            )

    def _draw_panels(self, screen: pygame.Surface, snap: Snapshot) -> None:
        f = self.app.fonts["small"]
        pygame.draw.rect(screen, (16, 18, 30), (1000, 0, 280, 720))
        rows = self.rows[: self.rows.index(snap.stats) + 1] if snap.stats in self.rows else self.rows
        draw_curve(screen, pygame.Rect(PX, 44, PW, 128), rows, f)
        self.child_idx = draw_genome_strip(screen, pygame.Rect(PX, 178, PW, 168), snap, self.child_idx, f)
        draw_islands(screen, pygame.Rect(PX, 352, PW, 118), snap, f)
        draw_heatmap(screen, pygame.Rect(PX, 476, 128, 140), snap.heat, f)
        draw_radar(screen, pygame.Rect(PX + 136, 476, 128, 140), snap.radar, f)
        s = snap.stats
        lines = [
            f"Beste {s['best']:.0f}   Mittel {s['mean']:.0f}",
            f"Diversität {s['diversity']:.3f}   Landung(best) {s['landed_best']:.2f}",
        ]
        if "difficulty" in s:
            lines.append(f"Curriculum-Schwierigkeit {s['difficulty']:.2f}")
        if "horizon" in s:
            lines.append(f"Horizont {int(s['horizon'])} Segmente")
        for i, ln in enumerate(lines):
            text(screen, f, ln, (PX, 622 + i * 16), (190, 190, 210))
