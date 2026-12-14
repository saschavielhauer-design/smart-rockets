"""Modell-Registry: ``models/<genome_type>/vN/`` mit Champion, Schwierigkeitsstufen und Model Card."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from projekte.ga.schema import AUTOPILOT_SCHEMA, F64, FLIGHTPLAN_SCHEMA

MODELS_DIR = Path("models")
TIER_GENERATIONS = {"beginner": 10, "medium": 50}
TIER_NAMES = ("beginner", "medium", "pro")


@dataclass
class Champion:
    """Ein freigegebener Champion samt Stufen (frühere Generationen = leichtere Gegner)."""

    genome_type: str
    version: int
    path: Path
    tiers: dict[str, F64]
    tier_generations: dict[str, int]
    level: str | None = None
    extra: dict[str, object] | None = None

    @property
    def genome(self) -> F64:
        """Bester Champion (Profi)."""
        return self.tiers["pro"]


def _versions(genome_type: str, root: Path) -> list[int]:
    base = root / genome_type
    if not base.exists():
        return []
    return sorted(int(m.group(1)) for p in base.iterdir() if (m := re.fullmatch(r"v(\d+)", p.name)))


def latest_version(genome_type: str, root: Path = MODELS_DIR) -> int | None:
    """Höchste freigegebene Version oder None."""
    v = _versions(genome_type, root)
    return v[-1] if v else None


def load_champion(genome_type: str, version: int | None = None, root: Path = MODELS_DIR) -> Champion | None:
    """Lädt einen freigegebenen Champion; None, wenn keiner existiert."""
    version = latest_version(genome_type, root) if version is None else version
    if version is None:
        return None
    path = root / genome_type / f"v{version}"
    data = json.loads((path / "champion.json").read_text(encoding="utf-8"))
    tiers = {k: np.array(v["genome"], dtype=np.float64) for k, v in data["tiers"].items()}
    gens = {k: int(v["generation"]) for k, v in data["tiers"].items()}
    return Champion(genome_type, version, path, tiers, gens, data.get("level"), data.get("extra"))


def save_champion(
    genome_type: str,
    best_genomes: F64,
    champion: F64,
    best_generation: int,
    level: str | None = None,
    root: Path = MODELS_DIR,
    extra: dict[str, object] | None = None,
) -> Path:
    """Legt die nächste Version an und schreibt ``champion.json`` mit Stufen."""
    version = (latest_version(genome_type, root) or 0) + 1
    path = root / genome_type / f"v{version}"
    path.mkdir(parents=True, exist_ok=True)
    tiers: dict[str, dict[str, object]] = {}
    for name, gen in TIER_GENERATIONS.items():
        g = min(gen, len(best_genomes) - 1)
        tiers[name] = {"generation": g, "genome": best_genomes[g].tolist()}
    tiers["pro"] = {"generation": best_generation, "genome": champion.tolist()}
    schema = AUTOPILOT_SCHEMA if genome_type == "autopilot" else FLIGHTPLAN_SCHEMA
    payload = {
        "genome_type": genome_type,
        "version": version,
        "genes": list(schema.names),
        "tiers": tiers,
        "level": level,
        "extra": extra,
    }
    (path / "champion.json").write_text(json.dumps(payload), encoding="utf-8")
    return path
