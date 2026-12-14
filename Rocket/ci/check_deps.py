"""CI-Prüfung: verbietet ML-/Neuroevolutions-Bibliotheken in den Abhängigkeiten.

Das Projekt ist bewusst ohne fertige ML-Frameworks umgesetzt (Plan v2). Dieses Skript
liest pyproject.toml und die Importe unter src/ und schlägt fehl, sobald eine Bibliothek
aus der Sperrliste auftaucht.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

BLOCKLIST = {
    "torch",
    "tensorflow",
    "keras",
    "jax",
    "sklearn",
    "scikit-learn",
    "neat",
    "neat-python",
    "deap",
    "pygad",
    "cma",
    "evotorch",
    "stable-baselines3",
    "gymnasium",
    "gym",
    "scipy",
    "pandas",
    "optuna",
    "ray",
    "lightgbm",
    "xgboost",
}


def declared_dependencies(pyproject: Path) -> set[str]:
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    specs = list(data.get("project", {}).get("dependencies", []))
    for group in data.get("dependency-groups", {}).values():
        specs += [s for s in group if isinstance(s, str)]
    return {re.split(r"[<>=!~\[; ]", s.strip(), maxsplit=1)[0].lower().replace("_", "-") for s in specs}


def imported_modules(src: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in src.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                found.setdefault(name.split(".")[0].lower(), str(path))
    return found


def check(root: Path) -> list[str]:
    problems = []
    for dep in sorted(declared_dependencies(root / "pyproject.toml") & BLOCKLIST):
        problems.append(f"Verbotene Abhängigkeit in pyproject.toml: {dep}")
    for mod, where in sorted(imported_modules(root / "src").items()):
        if mod in BLOCKLIST:
            problems.append(f"Verbotener Import '{mod}' in {where}")
    return problems


def main() -> int:
    problems = check(Path(__file__).resolve().parent.parent)
    for p in problems:
        print(p, file=sys.stderr)
    print("Abhängigkeitsprüfung:", "FEHLER" if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
