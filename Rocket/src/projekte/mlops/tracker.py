"""Eigener, dateibasierter Tracker: JSON-Lines während des Laufs, Parquet über polars am Ende."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl


class Tracker:
    """Schreibt Metriken je Generation nach ``runs/<run_id>/``."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = run_dir / "metrics.jsonl"

    def log(self, row: dict[str, Any]) -> None:
        """Hängt eine Metrikzeile an."""
        with open(self.jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def frame(self) -> pl.DataFrame:
        """Alle bisherigen Metriken als DataFrame."""
        if not self.jsonl.exists():
            return pl.DataFrame()
        return pl.read_ndjson(self.jsonl)

    def write_parquet(self) -> Path:
        """Speichert die Metriken als Parquet-Datei."""
        out = self.run_dir / "metrics.parquet"
        self.frame().write_parquet(out)
        return out

    def truncate_after(self, generation: int) -> None:
        """Beim Fortsetzen: Zeilen jenseits des Checkpoints verwerfen."""
        if not self.jsonl.exists():
            return
        keep = [
            ln
            for ln in self.jsonl.read_text(encoding="utf-8").splitlines()
            if json.loads(ln)["generation"] < generation
        ]
        self.jsonl.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
