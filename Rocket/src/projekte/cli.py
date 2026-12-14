"""Kommandozeile: ``setup · play · duel · train · train-view · evaluate · benchmark · promote ·
replay · level-gen · test · lint · ci``."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
CAMPAIGN = sorted(Path("levels/campaign").glob("*.toml"))


def _run(cmd: list[str]) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    """Baut den Argument-Parser."""
    p = argparse.ArgumentParser(
        prog="projekte", description="Smart Rockets: Computergegner aus genetischen Algorithmen"
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="Abhängigkeiten installieren (uv sync)")
    sp = sub.add_parser("play", help="Solo-Spiel (Kampagne)")
    sp.add_argument("--level", type=int, default=1)
    sd = sub.add_parser("duel", help="Mensch gegen Champion")
    sd.add_argument("--level", type=int, default=None)
    sd.add_argument("--seed", type=int, default=None)
    sd.add_argument("--tier", choices=["beginner", "medium", "pro"], default="pro")
    for name in ("train", "train-view"):
        st = sub.add_parser(name, help="Training (headless)" if name == "train" else "Training live ansehen")
        st.add_argument("--config", default="configs/train_autopilot.toml")
        st.add_argument("--genome", choices=["flightplan", "autopilot"], default=None)
        st.add_argument("--seed", type=int, default=None)
        st.add_argument("--generations", type=int, default=None)
        st.add_argument("--workers", type=int, default=None)
        st.add_argument("--algorithm", choices=["ga", "simple_ga", "random", "cmaes"], default=None)
        st.add_argument("--run-id", default=None)
        st.add_argument("--level", default=None, help="Level-Datei (Typ A)")
        st.add_argument("--resume", action="store_true")
    se = sub.add_parser("evaluate", help="Champion auf einem Level-Set auswerten")
    se.add_argument("--run", required=True)
    se.add_argument("--set", default="test", choices=["train", "validation", "test"])
    se.add_argument("--n", type=int, default=None)
    se.add_argument("--workers", type=int, default=2)
    sb = sub.add_parser("benchmark", help="GA gegen Zufallssuche und einfachen GA (mehrere Seeds)")
    sb.add_argument("--config", default="configs/train_autopilot.toml")
    sb.add_argument("--seeds", type=int, default=5)
    sb.add_argument("--generations", type=int, default=30)
    sb.add_argument("--eval-n", type=int, default=60)
    sb.add_argument("--workers", type=int, default=2)
    sb.add_argument("--out", default=None)
    spr = sub.add_parser("promote", help="Gates prüfen und Champion in die Registry übernehmen")
    spr.add_argument("--run", required=True)
    spr.add_argument("--benchmark", default=None)
    spr.add_argument("--workers", type=int, default=2)
    sr = sub.add_parser("replay", help="Deterministischer Replay (Champion oder Lauf)")
    sr.add_argument("--genome-type", choices=["autopilot", "flightplan"], default="autopilot")
    sr.add_argument("--level", type=int, default=None)
    sr.add_argument("--seed", type=int, default=None)
    sg = sub.add_parser("level-gen", help="Prozedurales Level erzeugen und als TOML speichern")
    sg.add_argument("--seed", type=int, required=True)
    sg.add_argument("--difficulty", type=float, default=None)
    sg.add_argument("--out", default=None)
    sub.add_parser("test", help="Unit-, Property- und Smoke-Tests")
    sub.add_parser("lint", help="ruff und mypy")
    sub.add_parser("ci", help="Alle Prüfungen wie in der CI-Pipeline")
    return p


def _cfg_from_args(a: argparse.Namespace):  # type: ignore[no-untyped-def]
    from projekte.mlops.config import load_config

    return load_config(
        a.config,
        genome_type=a.genome,
        seed=a.seed,
        generations=a.generations,
        workers=a.workers,
        algorithm=a.algorithm,
        level=a.level,
    )


def _run_dir(a: argparse.Namespace, cfg) -> Path:  # type: ignore[no-untyped-def]
    rid = a.run_id or f"{cfg.genome_type}-{cfg.algorithm}-s{cfg.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    return Path("runs") / rid


def main(argv: list[str] | None = None) -> int:
    """Einstiegspunkt der CLI."""
    a = build_parser().parse_args(argv)
    cmd = a.command
    if cmd == "setup":
        if shutil.which("uv") is None:
            print("uv fehlt: https://docs.astral.sh/uv/ installieren.")
            return 1
        return _run(["uv", "sync", "--all-groups"])
    if cmd == "test":
        return _run([sys.executable, "-m", "pytest"])
    if cmd == "lint":
        return _lint()
    if cmd == "ci":
        return _ci()
    if cmd == "level-gen":
        from projekte.sim.generator import generate_level
        from projekte.sim.level import save_level

        level = generate_level(a.seed, a.difficulty)
        out = Path(a.out or f"levels/generated_{a.seed}.toml")
        save_level(level, out)
        print(f"Level {level.name} gespeichert: {out}")
        return 0
    if cmd == "train":
        from projekte.mlops.training import run_training

        cfg = _cfg_from_args(a)
        run_training(cfg, _run_dir(a, cfg), resume=a.resume)
        return 0
    if cmd == "evaluate":
        return _evaluate(a)
    if cmd == "benchmark":
        return _benchmark(a)
    if cmd == "promote":
        from projekte.mlops.pipeline import promote

        ok = promote(Path(a.run), Path(a.benchmark) if a.benchmark else None, workers=a.workers)
        return 0 if ok else 1
    # Alles Weitere öffnet ein Fenster
    from projekte.game.app import run_app

    return run_app(a)


def _evaluate(a: argparse.Namespace) -> int:
    import numpy as np

    from projekte.mlops.evaluation import evaluate_autopilot
    from projekte.mlops.pipeline import evaluate_flightplan, last_horizon, load_run_config
    from projekte.mlops.stats import bootstrap_ci

    run_dir = Path(a.run)
    cfg = load_run_config(run_dir)
    champion = np.load(run_dir / "champion.npy")
    if cfg.genome_type == "flightplan":
        solved, progress = evaluate_flightplan(champion, cfg.level, last_horizon(run_dir))
        print(f"Level {cfg.level}: gelandet={solved}, Fortschritt={progress:.2f}")
        return 0
    s = evaluate_autopilot(champion, a.set, a.n, a.workers)
    print(f"Set {a.set} ({len(s.seeds)} Level): Landequote {s.landing_rate:.1%}, Median-Score {bootstrap_ci(s.score)}")
    return 0


def _benchmark(a: argparse.Namespace) -> int:
    from projekte.mlops.config import load_config
    from projekte.mlops.pipeline import run_benchmark

    cfg = load_config(a.config, workers=a.workers)
    out = Path(a.out or f"runs/benchmark-{time.strftime('%Y%m%d-%H%M%S')}")
    res = run_benchmark(cfg, out, a.seeds, a.generations, a.eval_n)
    for name, r in res["algorithms"].items():
        print(f"{name:10s} Median-Score {r['median_score_ci']}  Landequote {r['landing_rate_ci']}")
    print(f"Gespeichert: {out / 'benchmark.json'}")
    return 0


def _lint() -> int:
    rc = _run([sys.executable, "-m", "ruff", "check", "src", "tests", "ci"])
    return rc or _run([sys.executable, "-m", "mypy"])


def _ci() -> int:
    steps = [
        [sys.executable, "-m", "ruff", "check", "src", "tests", "ci"],
        [sys.executable, "-m", "mypy"],
        [sys.executable, "ci/check_deps.py"],
        [sys.executable, "-m", "pytest"],
    ]
    for step in steps:
        if _run(step) != 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
