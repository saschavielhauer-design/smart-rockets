"""Vergleichsbasis: Zufallssuche und CMA-ES (eine Evolutionsstrategie, kein GA)."""

from __future__ import annotations

import numpy as np

from projekte.ga.engine import GenStats
from projekte.ga.evaluators import Evaluator
from projekte.ga.genome import mean_pairwise_distance
from projekte.ga.schema import F64, GenomeSchema
from projekte.rng import STREAM_BASELINE, make_rng


class _BaseEngine:
    """Gemeinsame Hülle: gleiche Schnittstelle wie :class:`GAEngine` (soweit nötig)."""

    def __init__(self, schema: GenomeSchema, evaluator: Evaluator, size: int, seed: int) -> None:
        self.schema, self.evaluator, self.size, self.seed = schema, evaluator, size, seed
        self.rng = make_rng(seed, STREAM_BASELINE)
        self.gen = 0
        self.evaluations = 0
        self.history: list[GenStats] = []
        self.best_genomes: list[F64] = []
        self.best_fitness = -np.inf
        self.best_genome: F64 = np.zeros(len(schema))

    def _record(self, genomes: F64, fitness: F64, landed: F64, score: F64) -> GenStats:
        b = int(np.argmax(fitness))
        self.evaluations += len(genomes)
        self.best_genomes.append(genomes[b].copy())
        if fitness[b] > self.best_fitness:
            self.best_fitness, self.best_genome = float(fitness[b]), genomes[b].copy()
        st = GenStats(
            self.gen,
            float(fitness.max()),
            float(fitness.mean()),
            float(np.median(fitness)),
            mean_pairwise_distance(self.schema.normalize(genomes)),
            float(landed[b]),
            float(score[b]),
            self.evaluations,
            {"landed_mean": float(landed.mean())},
        )
        self.history.append(st)
        self.gen += 1
        return st


class RandomSearchEngine(_BaseEngine):
    """Jede Generation ``size`` frische Zufallsgenome; behält das Beste."""

    def step(self) -> GenStats:
        """Eine Generation Zufallssuche."""
        genomes = self.schema.random(self.rng, self.size)
        res = self.evaluator.evaluate(genomes, self.gen)
        stats = self._record(genomes, res.fitness, res.landed, res.score)
        self.evaluator.after_generation(res)
        return stats


class CMAESEngine(_BaseEngine):
    """(μ/μ_w, λ)-CMA-ES im normierten Raum [0,1]^G (Hansen), mit voller Kovarianz."""

    def __init__(self, schema: GenomeSchema, evaluator: Evaluator, size: int, seed: int) -> None:
        super().__init__(schema, evaluator, size, seed)
        n = len(schema)
        self.n = n
        self.lam = size
        self.mu = size // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / float((self.w**2).sum())
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.mean = np.full(n, 0.5)
        self.sigma = 0.3
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.cov = np.eye(n)
        self.bmat, self.dvec = np.eye(n), np.ones(n)

    def step(self) -> GenStats:
        """Eine CMA-ES-Generation."""
        z = self.rng.normal(size=(self.lam, self.n))
        y = z * self.dvec @ self.bmat.T
        unit = np.clip(self.mean + self.sigma * y, 0.0, 1.0)
        genomes = self.schema.clip(self.schema.denormalize(unit))
        res = self.evaluator.evaluate(genomes, self.gen)
        order = np.argsort(-res.fitness)[: self.mu]
        ysel = (self.schema.normalize(genomes)[order] - self.mean) / self.sigma
        yw = self.w @ ysel
        self.mean = self.mean + self.sigma * yw
        inv_sqrt = self.bmat @ np.diag(1.0 / self.dvec) @ self.bmat.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (inv_sqrt @ yw)
        hsig = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chi_n < 1.4 + 2 / (
            self.n + 1
        )
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (ysel.T * self.w) @ ysel
        self.cov = (1 - self.c1 - self.cmu) * self.cov + self.c1 * np.outer(self.pc, self.pc) + self.cmu * rank_mu
        self.sigma *= float(np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chi_n - 1)))
        self.sigma = float(np.clip(self.sigma, 1e-4, 1.0))
        self.cov = (self.cov + self.cov.T) / 2
        vals, self.bmat = np.linalg.eigh(self.cov)
        self.dvec = np.sqrt(np.maximum(vals, 1e-20))
        stats = self._record(genomes, res.fitness, res.landed, res.score)
        self.evaluator.after_generation(res)
        return stats
