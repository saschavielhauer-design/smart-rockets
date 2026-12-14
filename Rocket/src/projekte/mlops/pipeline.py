"""Pipeline-Stufen: evaluate, benchmark, promote (Statistik, Gates, Registry, Bericht)."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import tomli_w

from projekte.agents.flightplan_agent import FlightPlanAgent
from projekte.ga.schema import F64
from projekte.mlops.config import RunConfig, load_config
from projekte.mlops.evaluation import EvalSummary, evaluate_autopilot
from projekte.mlops.gates import check_autopilot, check_flightplan, gates_to_json, load_gates
from projekte.mlops.manifest import read_manifest
from projekte.mlops.registry import MODELS_DIR, load_champion, save_champion
from projekte.mlops.report import build_report, model_card
from projekte.mlops.stats import bootstrap_ci, diff_ci
from projekte.mlops.training import run_training
from projekte.sim.level import load_level
from projekte.sim.physics import LANDED, Swarm, run

LIMITS = [
    "Dynamische Hindernisse (Mover, Laser, Wind, Gravitation) sind dem Pfadplaner unbekannt; der Pilot reagiert nur über Sensoren.",
    "Gelernt wurde nur auf prozeduralen Leveln dieses Generators; fremde Level-Formen können scheitern.",
    "Die Fitness ist zufallsabhängig (Level-Stichprobe je Generation); einzelne Läufe streuen.",
]


def load_run_config(run_dir: Path) -> RunConfig:
    """Lädt die gespeicherte ``config.toml`` eines Laufs."""
    return load_config(run_dir / "config.toml")


def evaluate_flightplan(genome: F64, level_path: str, horizon: int | None = None) -> tuple[bool, float]:
    """Spielt einen Flugplan im Level ab; gibt (gelandet, Fortschritt) zurück."""
    level = load_level(level_path)
    sim = Swarm(level, 1)
    out, _ = run(sim, FlightPlanAgent(genome[None, :], horizon))
    return bool(out.status[0] == LANDED), float(out.progress[0])


def last_horizon(run_dir: Path) -> int | None:
    """Horizont am Ende eines Typ-A-Laufs (aus den Metriken)."""
    path = run_dir / "metrics.parquet"
    if not path.exists():
        return None
    frame = pl.read_parquet(path)
    return int(frame["horizon"][-1]) if "horizon" in frame.columns else None


def run_benchmark(
    base: RunConfig, out_dir: Path, seeds: int, generations: int, eval_n: int = 60, log: Any = print
) -> dict[str, Any]:
    """Vergleicht GA, einfachen GA und Zufallssuche über mehrere Seeds (Median + Bootstrap-CI)."""
    result: dict[str, Any] = {
        "generations": generations,
        "seeds": seeds,
        "eval_set": "validation",
        "eval_n": eval_n,
        "algorithms": {},
    }
    for algo in ("random", "simple_ga", "ga"):
        rates: list[float] = []
        medians: list[float] = []
        for s in range(seeds):
            cfg = replace(base, algorithm=algo, seed=s, generations=generations, checkpoint_every=0)
            rd = out_dir / f"{algo}_s{s}"
            run_training(cfg, rd, log=lambda _m: None)
            champ = np.load(rd / "champion.npy")
            ev = evaluate_autopilot(champ, "validation", eval_n, workers=base.workers)
            rates.append(ev.landing_rate)
            medians.append(ev.median_score)
            log(f"[{algo} seed {s}] Landequote {ev.landing_rate:.2f}  Median-Score {ev.median_score:.0f}")
        result["algorithms"][algo] = {
            "landing_rates": rates,
            "median_scores": medians,
            "median_score_ci": str(bootstrap_ci(np.array(medians))),
            "landing_rate_ci": str(bootstrap_ci(np.array(rates), "mean")),
        }
    ga = np.array(result["algorithms"]["ga"]["median_scores"])
    for base_name in ("random", "simple_ga"):
        other = np.array(result["algorithms"][base_name]["median_scores"])
        result["algorithms"][base_name]["ga_minus_this"] = str(diff_ci(ga, other))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def promote(
    run_dir: Path,
    bench_path: Path | None,
    gates_path: Path = Path("configs/gates.toml"),
    models_root: Path = MODELS_DIR,
    workers: int = 2,
    log: Any = print,
) -> bool:
    """Wertet einen Lauf aus, prüft die Gates und gibt den Champion bei Erfolg in die Registry."""
    cfg = load_run_config(run_dir)
    manifest = read_manifest(run_dir)
    gates = load_gates(gates_path)
    champion: F64 = np.load(run_dir / "champion.npy")
    best_gen = int(pl.read_parquet(run_dir / "metrics.parquet")["best"].arg_max() or 0)
    best_genomes = np.load(run_dir / "best_genomes.npy")
    test_info: dict[str, Any] = {}
    extra: dict[str, object] | None = None
    summary: EvalSummary | None = None
    if cfg.genome_type == "autopilot":
        log("Bewerte Champion auf dem Test-Set (200 Level) ...")
        summary = evaluate_autopilot(champion, "test", workers=workers)
        prev = load_champion("autopilot", root=models_root)
        previous = evaluate_autopilot(prev.genome, "test", workers=workers) if prev else None
        bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path else None
        report = check_autopilot(summary, gates, previous, bench)
        test_info = {"landing_rate": summary.landing_rate, "median_score": summary.median_score}
    else:
        horizon = last_horizon(run_dir)
        solved, progress = evaluate_flightplan(champion, cfg.level, horizon)
        report = check_flightplan(solved, gates)
        test_info = {"landing_rate": float(solved), "median_score": progress}
        extra = {"horizon": horizon}
    cfg_text = (run_dir / "config.toml").read_text(encoding="utf-8")
    card = model_card(manifest, report, test_info, cfg_text, LIMITS)
    html = build_report(run_dir, manifest, report, test_info, card)
    (run_dir / "gates.json").write_text(
        json.dumps(gates_to_json(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for r in report.results:
        log(f"  {'✔' if r.passed else '✘'} {r.name}: {r.detail}")
    log(f"Bericht: {html}")
    if not report.passed:
        log("Promotion abgelehnt: mindestens ein Gate nicht bestanden.")
        return False
    target = save_champion(
        cfg.genome_type,
        best_genomes,
        champion,
        best_gen,
        cfg.level if cfg.genome_type == "flightplan" else None,
        models_root,
        extra,
    )
    for name in ("model_card.md", "report.html", "gates.json", "config.toml", "manifest.json"):
        shutil.copy(run_dir / name, target / name)
    if summary is not None:
        np.savez(
            target / "eval_test.npz",
            seeds=summary.seeds,
            landed=summary.landed,
            score=summary.score,
            time_s=summary.time_s,
        )
    log(f"Promotion erfolgreich: {target}")
    return True


def config_to_toml(cfg: RunConfig) -> str:
    """Hilfsfunktion für Berichte."""
    from projekte.mlops.training import _config_dict

    return tomli_w.dumps(_config_dict(cfg))
