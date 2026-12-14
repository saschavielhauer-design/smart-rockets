"""Trainings-Prozess für den Viewer: läuft getrennt vom Fenster und schickt Momentaufnahmen."""

from __future__ import annotations

import queue
import time
import traceback
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path
from typing import Any

from projekte.game.snapshot import Snapshot, build_snapshot
from projekte.mlops.config import RunConfig
from projekte.mlops.training import run_training


def worker_main(cfg: RunConfig, run_dir: Path, resume: bool, out: Any, stop: MpEvent, record_every: Any) -> None:
    """Führt den Lauf aus; ``record_every`` (geteilter Wert) steuert, wie oft Spuren aufgezeichnet werden."""

    def put(item: object) -> bool:
        while not stop.is_set():
            try:
                out.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def on_generation(engine: Any, stats: Any) -> bool:
        if stop.is_set():
            return True
        every = max(int(record_every.value), 1)
        snap = build_snapshot(engine, stats, cfg, record=stats.generation % every == 0)
        return not put(snap)

    out.cancel_join_thread()  # nicht auf ungelesene Snapshots warten, wenn der Viewer schon weg ist
    try:
        run_training(cfg, run_dir, resume=resume, on_generation=on_generation, log=lambda _m: None)
    except Exception:
        put(Snapshot(gen=-1, stats={"error": 1.0}, done=True))
        traceback.print_exc()
        time.sleep(0.1)
        return
    put(Snapshot(gen=-1, stats={}, done=True))
