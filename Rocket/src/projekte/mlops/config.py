"""Konfiguration eines Trainingslaufs (frozen dataclass, aus TOML ladbar)."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from projekte.ga.engine import GAConfig


@dataclass(frozen=True)
class RunConfig:
    """Alles, was einen Lauf bestimmt: Genom-Typ, Seeds, GA-Bausteine, Curriculum."""

    genome_type: str = "autopilot"  # "flightplan" | "autopilot"
    seed: int = 0
    generations: int = 100
    level: str = "levels/campaign/01_erster_flug.toml"  # nur Typ A
    levels_per_gen: int = 6
    lam: float = 0.3
    curriculum_start: float = 0.25
    curriculum_step: float = 0.1
    curriculum_threshold: float = 0.5
    workers: int = 1
    checkpoint_every: int = 10
    algorithm: str = "ga"  # "ga" | "simple_ga" | "random" | "cmaes"
    ga: GAConfig = field(default_factory=GAConfig)

    def digest(self) -> str:
        """Kurzer Hash der Konfiguration (für Manifest und Bericht)."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:12]


def _coerce(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    names = {f.name for f in fields(cls)}
    for k, v in data.items():
        if k not in names:
            raise KeyError(f"Unbekannter Config-Schlüssel: {k}")
        out[k] = tuple(v) if isinstance(v, list) else v
    return out


def load_config(path: str | Path, **overrides: Any) -> RunConfig:
    """Lädt eine TOML-Config; ``[run]`` für RunConfig, ``[ga]`` für GAConfig; Overrides gewinnen."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    run = _coerce(RunConfig, {k: v for k, v in raw.get("run", {}).items()})
    ga = GAConfig(**_coerce(GAConfig, raw.get("ga", {})))
    cfg = RunConfig(**{**run, "ga": ga})
    ga_over = {k[3:]: v for k, v in overrides.items() if k.startswith("ga_") and v is not None}
    run_over = {k: v for k, v in overrides.items() if not k.startswith("ga_") and v is not None}
    if ga_over:
        cfg = replace(cfg, ga=replace(cfg.ga, **ga_over))
    return replace(cfg, **run_over) if run_over else cfg
