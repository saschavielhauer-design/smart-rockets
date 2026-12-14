"""Rauchtests: kurzer Trainingslauf je Genom-Typ, Determinismus, Registry, Highscores."""

from pathlib import Path

import numpy as np

from projekte.mlops.config import load_config
from projekte.mlops.manifest import read_manifest
from projekte.mlops.registry import load_champion, save_champion
from projekte.mlops.training import run_training


def _run(tmp: Path, name: str, **kw: object) -> Path:
    cfg = load_config(
        "configs/train_autopilot.toml", generations=2, workers=1, levels_per_gen=2, ga_island_size=6, **kw
    )
    return run_training(cfg, tmp / name, log=lambda _m: None)


def test_autopilot_smoke_artifacts(tmp_path: Path) -> None:
    run = _run(tmp_path, "a", seed=3)
    for f in ("config.toml", "manifest.json", "champion.npy", "metrics.parquet"):
        assert (run / f).exists(), f
    assert np.load(run / "champion.npy").shape == (42,)


def test_same_seed_same_result_hash(tmp_path: Path) -> None:
    a, b = _run(tmp_path, "a", seed=11), _run(tmp_path, "b", seed=11)
    assert read_manifest(a)["result_hash"] == read_manifest(b)["result_hash"]
    c = _run(tmp_path, "c", seed=12)
    assert read_manifest(c)["result_hash"] != read_manifest(a)["result_hash"]


def test_flightplan_smoke(tmp_path: Path) -> None:
    cfg = load_config("configs/train_flightplan.toml", generations=2, workers=1, ga_island_size=6)
    run = run_training(cfg, tmp_path / "f", log=lambda _m: None)
    assert np.load(run / "champion.npy").shape == (240,)


def test_registry_roundtrip(tmp_path: Path) -> None:
    best = np.tile(np.linspace(0, 1, 42), (60, 1))
    path = save_champion("autopilot", best, best[-1], 59, root=tmp_path, extra={"note": "test"})
    assert path.exists()
    assert load_champion("autopilot", root=tmp_path) is not None
