"""Level-Zugriff für das Spiel: Kampagne (TOML) und Seeds (Generator)."""

from __future__ import annotations

from pathlib import Path

from projekte.sim.generator import generate_level
from projekte.sim.level import Level, load_level

CAMPAIGN_DIR = Path("levels/campaign")


def campaign_files() -> list[Path]:
    """Sortierte Liste der Kampagnen-Levels."""
    return sorted(CAMPAIGN_DIR.glob("*.toml"))


def campaign_level(index: int) -> Level:
    """Kampagnen-Level (0-basiert, wird auf den gültigen Bereich geklemmt)."""
    files = campaign_files()
    return load_level(files[max(0, min(index, len(files) - 1))])


def level_from_seed(seed: int) -> Level:
    """Prozedurales Level zu einem Seed."""
    return generate_level(seed)
