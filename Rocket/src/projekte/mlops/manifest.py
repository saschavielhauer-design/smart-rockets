"""Lauf-Manifest: alles, was zum Reproduzieren und Prüfen eines Laufs nötig ist."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from projekte.ga.schema import F64
from projekte.sim.generator import LEVEL_SETS

GENERATOR_VERSION = 1


def git_commit() -> str:
    """Aktueller Git-Commit (oder ``unknown``)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def level_set_hash() -> str:
    """Hash über Seed-Bereiche und Generator-Version (Level entstehen deterministisch aus dem Seed)."""
    payload = json.dumps({k: [r.start, r.stop] for k, r in LEVEL_SETS.items()}) + f"v{GENERATOR_VERSION}"
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def result_hash(genomes: list[F64], fitness: list[float]) -> str:
    """Hash der Lauf-Ergebnisse für den Determinismus-Test (bitgleich bei gleichem Seed)."""
    h = hashlib.sha256()
    for g in genomes:
        h.update(np.ascontiguousarray(g, dtype=np.float64).tobytes())
    h.update(np.asarray(fitness, dtype=np.float64).tobytes())
    return h.hexdigest()


def build_manifest(run_id: str, config_digest: str, seed: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stellt das Manifest eines Laufs zusammen."""
    m: dict[str, Any] = {
        "run_id": run_id,
        "config_digest": config_digest,
        "seed": seed,
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "level_sets": {k: [r.start, r.stop] for k, r in LEVEL_SETS.items()},
        "level_set_hash": level_set_hash(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    m.update(extra or {})
    return m


def write_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    """Schreibt ``manifest.json``."""
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def read_manifest(run_dir: Path) -> dict[str, Any]:
    """Liest ``manifest.json``."""
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
