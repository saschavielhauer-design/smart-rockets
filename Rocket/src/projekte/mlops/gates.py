"""Quality Gates: prüfen einen Champion gegen ``configs/gates.toml``."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from projekte.ga.schema import F64
from projekte.mlops.evaluation import EvalSummary
from projekte.mlops.stats import diff_ci


@dataclass
class GateResult:
    """Ein einzelnes Gate mit Begründung."""

    name: str
    passed: bool
    detail: str


@dataclass
class GateReport:
    """Alle Gates eines Promotionsversuchs."""

    results: list[GateResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True, wenn jedes Gate bestanden ist."""
        return all(r.passed for r in self.results)

    def add(self, name: str, passed: bool, detail: str) -> None:
        """Fügt ein Gate hinzu."""
        self.results.append(GateResult(name, bool(passed), detail))


def load_gates(path: str | Path = "configs/gates.toml") -> dict[str, Any]:
    """Liest die Gate-Schwellwerte."""
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def check_autopilot(
    test: EvalSummary, gates: dict[str, Any], previous: EvalSummary | None, bench: dict[str, Any] | None
) -> GateReport:
    """Gates für Typ B: Test-Set, Rückschritt, Baselines."""
    g = gates["autopilot"]
    rep = GateReport()
    rep.add(
        "Landequote Test-Set",
        test.landing_rate >= g["min_landing_rate_test"],
        f"{test.landing_rate:.1%} (Schwelle ≥ {g['min_landing_rate_test']:.0%})",
    )
    rep.add(
        "Median-Score Test-Set",
        test.median_score >= g["min_median_score_test"],
        f"{test.median_score:.0f} (Schwelle ≥ {g['min_median_score_test']})",
    )
    if previous is None:
        rep.add("Kein Rückschritt", True, "kein früherer Champion vorhanden")
    else:
        ci = diff_ci(test.score, previous.score, paired=True, stat="mean")
        rep.add("Kein signifikanter Rückschritt", ci.high >= 0.0, f"Δ Mittelwert Score {ci} (gepaart, 95 %)")
    if bench is None:
        rep.add("Besser als Baselines", not g.get("require_benchmark", True), "kein Benchmark vorgelegt")
    else:
        ga = np.array(bench["algorithms"]["ga"]["median_scores"])
        for base in ("random", "simple_ga"):
            other = np.array(bench["algorithms"][base]["median_scores"])
            ci = diff_ci(ga, other, stat="median")
            # Bei wenigen Seeds ist ein reiner Punktvergleich Rauschen: der GA darf nicht *signifikant schlechter* sein.
            verdict = (
                "signifikant besser"
                if ci.low > 0
                else "nicht unterscheidbar"
                if ci.high >= 0
                else "signifikant schlechter"
            )
            rep.add(
                f"Nicht schlechter als {base}",
                ci.high >= 0.0,
                f"Δ Median GA−{base} {ci} über {len(ga)} Seeds: {verdict}",
            )
    return rep


def check_flightplan(solved: bool, gates: dict[str, Any]) -> GateReport:
    """Gate für Typ A: das Kampagnen-Level muss gelöst werden."""
    rep = GateReport()
    rep.add(
        "Kampagnen-Level gelöst",
        solved or not gates["flightplan"]["require_level_solved"],
        "gelandet" if solved else "nicht gelandet",
    )
    return rep


def gates_to_json(rep: GateReport) -> list[dict[str, Any]]:
    """Serialisierbare Form."""
    return [{"name": r.name, "passed": r.passed, "detail": r.detail} for r in rep.results]


__all__ = ["F64", "GateReport", "GateResult", "check_autopilot", "check_flightplan", "gates_to_json", "load_gates"]
