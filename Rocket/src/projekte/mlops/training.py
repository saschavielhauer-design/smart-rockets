"""Trainingslauf: baut Evaluator + Engine, loggt Metriken, schreibt Checkpoints und Artefakte."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import tomli_w

from projekte.ga.baselines import CMAESEngine, RandomSearchEngine
from projekte.ga.engine import GAConfig, GAEngine, GenStats, simple_ga_config
from projekte.ga.evaluators import AutopilotEvaluator, Curriculum, Evaluator, FlightPlanEvaluator
from projekte.ga.schema import AUTOPILOT_SCHEMA, FLIGHTPLAN_SCHEMA, GenomeSchema
from projekte.mlops.config import RunConfig
from projekte.mlops.evaluation import select_champion
from projekte.mlops.manifest import build_manifest, result_hash, write_manifest
from projekte.mlops.tracker import Tracker
from projekte.sim.level import load_level

Engine = GAEngine | RandomSearchEngine | CMAESEngine


def make_evaluator(cfg: RunConfig) -> tuple[GenomeSchema, Evaluator]:
    """Wählt Schema und Evaluator zum Genom-Typ."""
    if cfg.genome_type == "flightplan":
        level = load_level(cfg.level)
        ev = FlightPlanEvaluator(level)
        ev.horizon = min(cfg.ga.horizon_start, ev.max_segments)
        return FLIGHTPLAN_SCHEMA, ev
    cur = Curriculum(cfg.curriculum_start, cfg.curriculum_step, cfg.curriculum_threshold)
    return AUTOPILOT_SCHEMA, AutopilotEvaluator(cfg.seed, cfg.levels_per_gen, cfg.lam, cur, cfg.workers)


def make_engine(cfg: RunConfig) -> tuple[Engine, Evaluator]:
    """Baut die Engine für ``cfg.algorithm`` (GA, einfacher GA, Zufallssuche oder CMA-ES)."""
    schema, ev = make_evaluator(cfg)
    total = cfg.ga.population_size
    if cfg.algorithm == "simple_ga":
        return GAEngine(schema, ev, simple_ga_config(total), cfg.seed), ev
    if cfg.algorithm == "random":
        return RandomSearchEngine(schema, ev, total, cfg.seed), ev
    if cfg.algorithm == "cmaes":
        return CMAESEngine(schema, ev, total, cfg.seed), ev
    return GAEngine(schema, ev, cfg.ga, cfg.seed), ev


def run_training(
    cfg: RunConfig,
    run_dir: Path,
    resume: bool = False,
    on_generation: Callable[[Engine, GenStats], bool | None] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Führt einen kompletten Trainingslauf aus; gibt das Laufverzeichnis zurück."""
    run_dir.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(run_dir)
    engine, ev = make_engine(cfg)
    ckpt = run_dir / "checkpoint.pkl"
    if resume and ckpt.exists() and isinstance(engine, GAEngine):
        engine.load(ckpt)
        tracker.truncate_after(engine.gen)
        log(f"Fortgesetzt bei Generation {engine.gen}")
    else:
        for f in (tracker.jsonl, ckpt):
            f.unlink(missing_ok=True)
    (run_dir / "config.toml").write_bytes(tomli_w.dumps(_config_dict(cfg)).encode())
    manifest = build_manifest(
        run_dir.name, cfg.digest(), cfg.seed, {"genome_type": cfg.genome_type, "algorithm": cfg.algorithm}
    )
    write_manifest(run_dir, manifest)
    t0 = time.time()
    try:
        while engine.gen < cfg.generations:
            stats = engine.step()
            tracker.log(stats.row())
            if on_generation and on_generation(engine, stats):
                log("Training auf Wunsch beendet.")
                break
            if stats.generation % 5 == 0 or stats.generation == cfg.generations - 1:
                log(
                    f"gen {stats.generation:4d}  best {stats.best:8.1f}  mean {stats.mean:8.1f}  "
                    f"div {stats.diversity:.3f}  landed(best) {stats.landed_best:.2f}  {time.time() - t0:6.1f}s"
                )
            if (
                isinstance(engine, GAEngine)
                and cfg.checkpoint_every
                and (stats.generation + 1) % cfg.checkpoint_every == 0
            ):
                engine.save(ckpt)
    finally:
        ev.close()
    tracker.write_parquet()
    best = np.stack(engine.best_genomes)
    np.save(run_dir / "best_genomes.npy", best)
    champion = engine.best_genome
    selection: dict[str, object] = {}
    if cfg.genome_type == "autopilot" and engine.best_genomes:
        # Kandidaten: Bestes der letzten Generationen (dedupliziert) + bestes der Trainingsfitness
        cands: list[np.ndarray] = [engine.best_genome]
        for g in reversed(engine.best_genomes[-16:]):
            if not any(np.array_equal(g, c) for c in cands):
                cands.append(g)
        champion, rows = select_champion(cands, workers=max(1, cfg.workers))
        pick = next(i for i, c in enumerate(cands) if c is champion)
        selection = {"champion_candidates": len(cands), "champion_pick": pick, "champion_selection": rows[pick]}
        log(f"Champion gewählt: Kandidat {pick}/{len(cands)} ({rows[pick]['landing_rate']:.0%} Landungen)")
    np.save(run_dir / "champion.npy", champion)
    digest = result_hash(engine.best_genomes, [h.best for h in engine.history])
    manifest.update(
        {
            "result_hash": digest,
            "generations": engine.gen,
            "best_fitness": engine.best_fitness,
            **selection,
            "evaluations": engine.evaluations,
            "seconds": round(time.time() - t0, 1),
        }
    )
    write_manifest(run_dir, manifest)
    log(f"Fertig: {run_dir}  (Hash {digest[:12]})")
    return run_dir


def _config_dict(cfg: RunConfig) -> dict[str, object]:
    d = asdict(cfg)
    ga = d.pop("ga")
    ga["island_mutation_scales"] = list(ga["island_mutation_scales"])
    return {"run": d, "ga": ga}


__all__ = ["GAConfig", "load_level", "make_engine", "make_evaluator", "run_training"]
