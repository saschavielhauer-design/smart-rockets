"""Level: Generator, Validator, TOML-Roundtrip, Kampagne."""

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from projekte.sim.generator import LEVEL_SETS, generate_level, level_set
from projekte.sim.level import load_level, save_level
from projekte.sim.validator import validate_level

CAMPAIGN = sorted(Path("levels/campaign").glob("*.toml"))


def test_level_sets_are_disjoint() -> None:
    ranges = [set(level_set(n)) for n in LEVEL_SETS]
    for i, a in enumerate(ranges):
        for b in ranges[i + 1 :]:
            assert not a & b


@given(st.integers(min_value=0, max_value=3000))
@settings(max_examples=25, deadline=None)
def test_generated_levels_are_valid_and_deterministic(seed: int) -> None:
    a, b = generate_level(seed), generate_level(seed)
    assert a.key == b.key
    assert validate_level(a).ok


@pytest.mark.parametrize("path", CAMPAIGN, ids=lambda p: p.stem)
def test_campaign_levels_valid(path: Path) -> None:
    assert validate_level(load_level(path)).ok


def test_campaign_has_levels() -> None:
    assert len(CAMPAIGN) >= 8


def test_toml_roundtrip(tmp_path: Path) -> None:
    level = generate_level(42)
    save_level(level, tmp_path / "l.toml")
    assert load_level(tmp_path / "l.toml").key == level.key
