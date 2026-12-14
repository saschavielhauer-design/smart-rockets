"""GA-Engine: Inselmodell, Novelty, MAP-Elites, memetischer Schritt, Restarts, Checkpoints."""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from projekte.ga.evaluators import EvalResult, Evaluator, FlightPlanEvaluator
from projekte.ga.genome import (
    ORIGIN_CROSSOVER,
    ORIGIN_ELITE,
    ORIGIN_MIGRANT,
    ORIGIN_MUTANT,
    ORIGIN_RANDOM,
    Population,
    mean_pairwise_distance,
)
from projekte.ga.islands import Island, migrate_ring
from projekte.ga.map_elites import MapElitesArchive
from projekte.ga.memetic import hill_climb_candidates
from projekte.ga.novelty import NoveltyArchive
from projekte.ga.operators import CROSSOVERS, MUTATIONS
from projekte.ga.schema import F64, GenomeSchema
from projekte.ga.selection import SELECTIONS
from projekte.rng import STREAM_INIT, STREAM_ISLAND, STREAM_MEMETIC, STREAM_RESTART, make_rng


@dataclass(frozen=True)
class GAConfig:
    """Alle wählbaren Bausteine des GA (per TOML konfigurierbar)."""

    n_islands: int = 4
    island_size: int = 40
    selection: str = "tournament"
    tournament_k: int = 3
    crossover: str = "sbx"
    crossover_prob: float = 0.9
    sbx_eta: float = 15.0
    mutation: str = "polynomial"
    mutation_rate: float = 0.08
    mutation_eta: float = 20.0
    self_adaptive: bool = True
    elite: int = 2
    migration_interval: int = 10
    migration_count: int = 2
    island_mutation_scales: tuple[float, ...] = (0.6, 1.0, 1.4, 2.0)
    fitness_sharing: bool = False
    share_radius: float = 0.15
    novelty_weight: float = 0.0
    novelty_k: int = 8
    novelty_archive_add: int = 3
    map_elites: bool = False
    map_bins: int = 10
    map_inject: int = 2
    map_inject_interval: int = 5
    memetic_top: int = 0
    memetic_steps: int = 2
    stagnation_window: int = 15
    restart_fraction: float = 0.7
    restart_mutation_scale: float = 3.0
    init: str = "uniform"
    horizon_start: int = 20
    horizon_grow_every: int = 20
    horizon_step: int = 10

    @property
    def population_size(self) -> int:
        """Gesamtgröße aller Inseln."""
        return self.n_islands * self.island_size


def simple_ga_config(total: int) -> GAConfig:
    """Lehrbuch-GA als Baseline: eine Insel, Ein-Punkt-Crossover, Gauß, kein Elitismus-Extra."""
    return GAConfig(
        n_islands=1,
        island_size=total,
        tournament_k=2,
        crossover="one_point",
        mutation="gaussian",
        mutation_rate=0.05,
        self_adaptive=False,
        elite=1,
        stagnation_window=10**9,
        migration_interval=10**9,
        island_mutation_scales=(1.0,),
    )


@dataclass
class GenStats:
    """Statistik einer Generation (auch Zeile der Metrik-Tabelle)."""

    generation: int
    best: float
    mean: float
    median: float
    diversity: float
    landed_best: float
    score_best: float
    evaluations: int
    extra: dict[str, float] = field(default_factory=dict)

    def row(self) -> dict[str, float]:
        """Flaches Dictionary für polars/JSON."""
        d = {k: v for k, v in asdict(self).items() if k != "extra"}
        d.update(self.extra)
        return d


@dataclass
class GenEvents:
    """Für die Visualisierung: wer wurde wie erzeugt (je Insel)."""

    genomes: list[F64]
    fitness: list[F64]
    origin: list[np.ndarray]
    parents: list[np.ndarray]
    from_b: list[np.ndarray]  # (S, G) bool: Gen stammt (näher) von Elternteil B
    mutated: list[np.ndarray]  # (S, G) bool
    parent_genomes: list[tuple[F64, F64]]  # (A, B) je Kind
    migrations: list[tuple[int, int, int]]
    restarted: list[int]
    eval_origin: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    eval_island: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


class GAEngine:
    """Führt den GA Generation für Generation aus (headless oder aus dem Viewer heraus)."""

    def __init__(self, schema: GenomeSchema, evaluator: Evaluator, cfg: GAConfig, seed: int) -> None:
        self.schema, self.evaluator, self.cfg, self.seed = schema, evaluator, cfg, seed
        self.gen = 0
        self.evaluations = 0
        init_rng = make_rng(seed, STREAM_INIT)
        self.islands: list[Island] = []
        for i in range(cfg.n_islands):
            pop = Population.new(self._initial(init_rng, cfg.island_size))
            scale = cfg.island_mutation_scales[i % len(cfg.island_mutation_scales)]
            self.islands.append(Island(pop, make_rng(seed, STREAM_ISLAND, i), mutation_scale=scale))
        self.novelty = NoveltyArchive(cfg.novelty_k)
        self.map = MapElitesArchive(cfg.map_bins, len(schema))
        self.history: list[GenStats] = []
        self.best_genomes: list[F64] = []
        self.best_fitness = -np.inf
        self.best_genome: F64 = self.islands[0].pop.genomes[0].copy()
        self.last_events: GenEvents | None = None
        self.last_result: EvalResult | None = None

    def _initial(self, rng: np.random.Generator, n: int) -> F64:
        genomes = self.schema.random(rng, n)
        if self.cfg.init == "around_default":
            from projekte.ga.schema import AUTOPILOT_SCHEMA, default_autopilot_genome

            if self.schema is AUTOPILOT_SCHEMA:
                base = default_autopilot_genome()
                genomes = self.schema.clip(base + rng.normal(size=genomes.shape) * 0.15 * self.schema.span)
        elif self.cfg.init == "flightplan_hover":
            genomes[:, 0::3] = np.clip(rng.normal(0.45, 0.2, size=genomes[:, 0::3].shape), 0, 1)
        return genomes

    # ------------------------------------------------------------------ Bewertung
    def _all_genomes(self) -> F64:
        return np.concatenate([isl.pop.genomes for isl in self.islands])

    def _selection_fitness(self, isl: Island, fit: F64, nov: F64 | None) -> F64:
        cfg = self.cfg
        sel = fit.copy()
        if cfg.fitness_sharing:
            unit = self.schema.normalize(isl.pop.genomes)
            d = np.sqrt(((unit[:, None, :] - unit[None, :, :]) ** 2).mean(axis=2))
            niche = np.maximum(1.0 - d / cfg.share_radius, 0.0).sum(axis=1)
            sel = (sel - sel.min() + 1e-9) / niche
        if nov is not None and cfg.novelty_weight > 0:

            def norm(a: F64) -> F64:
                return (a - a.min()) / (np.ptp(a) + 1e-12)

            sel = (1 - cfg.novelty_weight) * norm(sel) + cfg.novelty_weight * norm(nov)
        return sel

    def step(self) -> GenStats:
        """Bewertet die aktuelle Population und erzeugt die nächste."""
        cfg = self.cfg
        genomes = self._all_genomes()
        res = self.evaluator.evaluate(genomes, self.gen)
        self.evaluations += len(genomes)
        fitness = res.fitness.copy()
        if cfg.memetic_top > 0:
            self._memetic(genomes, fitness, res)
        self.last_result = res

        nov_all: F64 | None = None
        if cfg.novelty_weight > 0:
            nov_all = self.novelty.novelty(res.desc)
            self.novelty.add(res.desc, nov_all, cfg.novelty_archive_add)
        if cfg.map_elites:
            self.map.update(res.features, fitness, genomes)

        offs = 0
        for isl in self.islands:
            n = len(isl.pop)
            isl.pop.fitness = fitness[offs : offs + n]
            isl.pop.genomes = genomes[offs : offs + n]
            offs += n
        stats = self._stats(res, fitness, genomes)
        best_i = int(np.argmax(fitness))
        self.best_genomes.append(genomes[best_i].copy())
        if fitness[best_i] > self.best_fitness:
            self.best_fitness, self.best_genome = float(fitness[best_i]), genomes[best_i].copy()

        eval_origin = np.concatenate([isl.pop.origin for isl in self.islands])
        eval_island = np.concatenate([np.full(len(isl.pop), i) for i, isl in enumerate(self.islands)])
        offs = 0
        new_pops: list[Population] = []
        events: dict[str, list[Any]] = {k: [] for k in ("from_b", "mutated", "pa", "pb")}
        restarted: list[int] = []
        for i, isl in enumerate(self.islands):
            n = len(isl.pop)
            nov = None if nov_all is None else nov_all[offs : offs + n]
            offs += n
            self._update_stagnation(isl)
            if isl.stagnant >= cfg.stagnation_window:
                restarted.append(i)
            sel_fit = self._selection_fitness(isl, isl.pop.fitness, nov)
            new_pop, fb, mut, pa, pb = self._breed(isl, sel_fit, restart=i in restarted)
            new_pops.append(new_pop)
            events["from_b"].append(fb)
            events["mutated"].append(mut)
            events["pa"].append(pa)
            events["pb"].append(pb)
        moves: list[tuple[int, int, int]] = []
        if cfg.migration_interval and (self.gen + 1) % cfg.migration_interval == 0:
            moves = migrate_ring(
                [(isl.pop.genomes, isl.pop.fitness) for isl in self.islands], new_pops, cfg.migration_count
            )
        if cfg.map_elites and cfg.map_inject and (self.gen + 1) % cfg.map_inject_interval == 0:
            rng = make_rng(self.seed, STREAM_RESTART, self.gen, 99)
            for pop in new_pops:
                elites = self.map.sample(rng, cfg.map_inject)
                for k, g in enumerate(elites):
                    pop.genomes[len(pop) - 1 - k] = g
                    pop.origin[len(pop) - 1 - k] = ORIGIN_MIGRANT

        self.last_events = GenEvents(
            genomes=[isl.pop.genomes.copy() for isl in self.islands],
            fitness=[isl.pop.fitness.copy() for isl in self.islands],
            origin=[p.origin.copy() for p in new_pops],
            parents=[p.parents.copy() for p in new_pops],
            from_b=events["from_b"],
            mutated=events["mutated"],
            parent_genomes=list(zip(events["pa"], events["pb"], strict=True)),
            migrations=moves,
            restarted=restarted,
            eval_origin=eval_origin,
            eval_island=eval_island,
        )
        for isl, pop in zip(self.islands, new_pops, strict=True):
            isl.pop = pop
        self.evaluator.after_generation(res)
        self._curriculum_horizon()
        self.history.append(stats)
        self.gen += 1
        return stats

    # ------------------------------------------------------------------ Teilschritte
    def _stats(self, res: EvalResult, fitness: F64, genomes: F64) -> GenStats:
        b = int(np.argmax(fitness))
        unit = self.schema.normalize(genomes)
        extra: dict[str, float] = {"landed_mean": float(res.landed.mean())}
        if self.cfg.map_elites:
            extra["map_coverage"] = self.map.coverage
        cur = getattr(self.evaluator, "curriculum", None)
        if cur is not None:
            extra["difficulty"] = float(cur.d_max)
        if hasattr(self.evaluator, "horizon"):
            extra["horizon"] = float(self.evaluator.horizon)
        return GenStats(
            self.gen,
            float(fitness.max()),
            float(fitness.mean()),
            float(np.median(fitness)),
            mean_pairwise_distance(unit),
            float(res.landed[b]),
            float(res.score[b]),
            self.evaluations,
            extra,
        )

    def _update_stagnation(self, isl: Island) -> None:
        best = float(np.max(isl.pop.fitness))
        if best > isl.best_seen + 1e-6 * (abs(isl.best_seen) + 1.0):
            isl.best_seen, isl.stagnant = best, 0
        else:
            isl.stagnant += 1

    def _breed(self, isl: Island, sel_fit: F64, restart: bool) -> tuple[Population, np.ndarray, np.ndarray, F64, F64]:
        cfg, schema, rng = self.cfg, self.schema, isl.rng
        pop = isl.pop
        n, g = pop.genomes.shape
        order = np.argsort(-pop.fitness)
        n_elite = min(cfg.elite, n)
        n_child = n - n_elite
        select = SELECTIONS[cfg.selection]
        pairs = (n_child + 1) // 2
        ia = select(sel_fit, pairs, rng, cfg.tournament_k)
        ib = select(sel_fit, pairs, rng, cfg.tournament_k)
        pa_g, pb_g = pop.genomes[ia], pop.genomes[ib]
        c1, c2 = CROSSOVERS[cfg.crossover](pa_g, pb_g, rng, eta=cfg.sbx_eta)
        do_x = (rng.random(pairs) < cfg.crossover_prob)[:, None]
        c1, c2 = np.where(do_x, c1, pa_g), np.where(do_x, c2, pb_g)
        children = np.concatenate([c1, c2])[:n_child]
        pa_all = np.concatenate([pa_g, pb_g])[:n_child]
        pb_all = np.concatenate([pb_g, pa_g])[:n_child]
        pi_a = np.concatenate([ia, ib])[:n_child]
        pi_b = np.concatenate([ib, ia])[:n_child]
        from_b = np.abs(children - pb_all) < np.abs(children - pa_all)
        # selbstadaptive Schrittweite: σ erben, log-normal verändern
        sigma_par = 0.5 * (pop.sigma[pi_a] + pop.sigma[pi_b])
        sigma = sigma_par
        if cfg.self_adaptive:
            tau = 0.3
            sigma = np.clip(sigma_par * np.exp(tau * rng.normal(size=n_child)), 0.25, 4.0)
        boost = cfg.restart_mutation_scale if isl.boost_left > 0 else 1.0
        rate = np.clip(cfg.mutation_rate * isl.mutation_scale * boost * (sigma if cfg.self_adaptive else 1.0), 0.0, 0.5)
        mutated, mask = MUTATIONS[cfg.mutation](
            children, schema.low, schema.high, rng, rate=rate, scale=sigma, eta=cfg.mutation_eta
        )
        mutated = schema.clip(mutated)
        elites = pop.genomes[order[:n_elite]]
        new_genomes = np.concatenate([elites, mutated])
        new = Population.new(new_genomes)
        new.sigma = np.concatenate([pop.sigma[order[:n_elite]], sigma])
        new.origin[:n_elite] = ORIGIN_ELITE
        any_mut = mask.any(axis=1)
        new.origin[n_elite:] = np.where(any_mut, ORIGIN_MUTANT, ORIGIN_CROSSOVER)
        new.parents[:n_elite] = np.stack([order[:n_elite], order[:n_elite]], axis=1)
        new.parents[n_elite:] = np.stack([pi_a, pi_b], axis=1)
        if isl.boost_left > 0:
            isl.boost_left -= 1
        if restart:
            self._restart(isl, new, n_elite)
        full_from_b = np.concatenate([np.zeros((n_elite, g), bool), from_b])
        full_mut = np.concatenate([np.zeros((n_elite, g), bool), mask])
        pa_full = np.concatenate([elites, pa_all])
        pb_full = np.concatenate([elites, pb_all])
        return new, full_from_b, full_mut, pa_full, pb_full

    def _restart(self, isl: Island, new: Population, n_elite: int) -> None:
        """Stagnation: Insel neu starten, Elite bleibt; Mutation vorübergehend verstärkt."""
        rng = make_rng(self.seed, STREAM_RESTART, self.gen, id(isl) % 1000)
        n = len(new)
        k = int(self.cfg.restart_fraction * (n - n_elite))
        if k > 0:
            new.genomes[n - k :] = self.schema.random(rng, k)
            new.origin[n - k :] = ORIGIN_RANDOM
            new.parents[n - k :] = (-1, -1)
        isl.stagnant = 0
        isl.boost_left = 5

    def _memetic(self, genomes: F64, fitness: F64, res: EvalResult) -> None:
        """Hill Climbing auf den Top-k jeder Insel; Verbesserungen ersetzen das Original."""
        cfg = self.cfg
        rng = make_rng(self.seed, STREAM_MEMETIC, self.gen)
        offs = 0
        tops: list[int] = []
        for isl in self.islands:
            n = len(isl.pop)
            tops += list(offs + np.argsort(-fitness[offs : offs + n])[: cfg.memetic_top])
            offs += n
        idx = np.array(tops)
        for _ in range(cfg.memetic_steps):
            cand = hill_climb_candidates(genomes[idx], self.schema, rng)
            cres = self.evaluator.evaluate(cand, self.gen)
            self.evaluations += len(cand)
            better = cres.fitness > fitness[idx]
            genomes[idx[better]] = cand[better]
            fitness[idx[better]] = cres.fitness[better]
            for fld in ("desc", "features", "landed", "score"):
                getattr(res, fld)[idx[better]] = getattr(cres, fld)[better]

    def _curriculum_horizon(self) -> None:
        """Typ A: Horizont wächst; neu freigeschaltete Gene werden auf einen neutralen Plan gesetzt."""
        ev = self.evaluator
        if not isinstance(ev, FlightPlanEvaluator):
            return
        every = self.cfg.horizon_grow_every
        stagnating = any(isl.stagnant >= 8 for isl in self.islands)
        if (self.gen + 1) % every == 0 or stagnating:
            old = ev.horizon
            if ev.grow_horizon(self.cfg.horizon_step):
                rng = make_rng(self.seed, STREAM_RESTART, self.gen, 7)
                for isl in self.islands:
                    g = isl.pop.genomes
                    seg = g.reshape(len(g), -1, 3)
                    seg[:, old : ev.horizon, 0] = np.clip(
                        rng.normal(0.45, 0.15, seg[:, old : ev.horizon, 0].shape), 0, 1
                    )
                    seg[:, old : ev.horizon, 1] = rng.normal(0, 0.3, seg[:, old : ev.horizon, 1].shape)
                    seg[:, old : ev.horizon, 2] = rng.integers(8, 20, seg[:, old : ev.horizon, 2].shape)
                    isl.pop.genomes = self.schema.clip(seg.reshape(len(g), -1))
                    isl.stagnant = 0
                    isl.best_seen = -np.inf

    # ------------------------------------------------------------------ Checkpoints
    def state(self) -> dict[str, Any]:
        """Vollständiger Zustand für Fortsetzung und Determinismus-Hash."""
        cur = getattr(self.evaluator, "curriculum", None)
        return {
            "gen": self.gen,
            "evaluations": self.evaluations,
            "history": self.history,
            "best_fitness": self.best_fitness,
            "best_genome": self.best_genome,
            "best_genomes": self.best_genomes,
            "islands": [
                {
                    "pop": isl.pop,
                    "rng": isl.rng.bit_generator.state,
                    "best_seen": isl.best_seen,
                    "stagnant": isl.stagnant,
                    "boost": isl.boost_left,
                    "scale": isl.mutation_scale,
                }
                for isl in self.islands
            ],
            "novelty": self.novelty.items,
            "map": (self.map.fitness, self.map.genomes) if self.cfg.map_elites else None,
            "curriculum": cur,
            "horizon": getattr(self.evaluator, "horizon", None),
        }

    def save(self, path: Path) -> None:
        """Schreibt einen Checkpoint."""
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(self.state(), fh)
        tmp.replace(path)

    def load(self, path: Path) -> None:
        """Setzt das Training aus einem Checkpoint fort."""
        with open(path, "rb") as fh:
            st = pickle.load(fh)
        self.gen, self.evaluations, self.history = st["gen"], st["evaluations"], st["history"]
        self.best_fitness, self.best_genome, self.best_genomes = (
            st["best_fitness"],
            st["best_genome"],
            st["best_genomes"],
        )
        for isl, s in zip(self.islands, st["islands"], strict=True):
            isl.pop, isl.best_seen, isl.stagnant = s["pop"], s["best_seen"], s["stagnant"]
            isl.boost_left, isl.mutation_scale = s["boost"], s["scale"]
            isl.rng.bit_generator.state = s["rng"]
        self.novelty.items = st["novelty"]
        if st["map"] is not None:
            self.map.fitness, self.map.genomes = st["map"]
        if st["curriculum"] is not None:
            self.evaluator.curriculum = st["curriculum"]  # type: ignore[attr-defined]
        if st["horizon"] is not None:
            self.evaluator.horizon = st["horizon"]  # type: ignore[attr-defined]
