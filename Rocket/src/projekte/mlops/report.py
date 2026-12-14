"""Bericht (HTML + Markdown) mit Kurven, Gate-Ergebnissen und Model Card."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import polars as pl

from projekte.mlops.gates import GateReport


def _svg_lines(series: dict[str, list[float]], w: int = 560, h: int = 220, title: str = "") -> str:
    colors = ["#e0a800", "#2a7fd4", "#7a7a7a", "#c04040"]
    allv = [v for s in series.values() for v in s]
    if not allv:
        return ""
    lo, hi = min(allv), max(allv)
    span = (hi - lo) or 1.0
    n = max(len(s) for s in series.values())
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{html.escape(title)}">',
        f'<rect width="{w}" height="{h}" fill="#fafafa" stroke="#ccc"/>',
        f'<text x="8" y="16" font-size="12">{html.escape(title)}  (min {lo:.1f}, max {hi:.1f})</text>',
    ]
    for (name, s), c in zip(series.items(), colors, strict=False):
        pts = " ".join(
            f"{30 + (w - 40) * i / max(n - 1, 1):.1f},{h - 20 - (h - 50) * (v - lo) / span:.1f}"
            for i, v in enumerate(s)
        )
        parts.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.6" points="{pts}"/>')
        parts.append(
            f'<text x="{w - 110}" y="{30 + 14 * list(series).index(name)}" font-size="11" fill="{c}">{html.escape(name)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def model_card(
    manifest: dict[str, Any], gates: GateReport, test: dict[str, Any], cfg_text: str, limits: list[str]
) -> str:
    """Erzeugt die Model Card als Markdown."""
    lines = [
        f"# Model Card: {manifest.get('genome_type', '?')} (Lauf {manifest.get('run_id', '?')})",
        "",
        "## Herkunft",
        f"- Seed: {manifest.get('seed')}",
        f"- Code-Stand (Git): {manifest.get('git_commit')}",
        f"- Level-Sets: {manifest.get('level_sets')} (Hash {manifest.get('level_set_hash')})",
        f"- Ergebnis-Hash: {manifest.get('result_hash', '-')}",
        f"- Python {manifest.get('python')}, numpy {manifest.get('numpy')}",
        "",
        "## Test-Set (nie im Training gesehen)",
        f"- Landequote: {test.get('landing_rate', float('nan')):.1%}",
        f"- Median-Score: {test.get('median_score', float('nan')):.0f}",
        "",
        "## Gates",
        *[f"- {'✔' if r.passed else '✘'} {r.name}: {r.detail}" for r in gates.results],
        "",
        "## Konfiguration",
        "```toml",
        cfg_text.strip(),
        "```",
        "",
        "## Grenzen des Champions",
        *[f"- {x}" for x in limits],
        "",
    ]
    return "\n".join(lines)


def build_report(run_dir: Path, manifest: dict[str, Any], gates: GateReport, test: dict[str, Any], card: str) -> Path:
    """Schreibt ``report.html`` und ``model_card.md`` ins Laufverzeichnis."""
    frame = pl.read_parquet(run_dir / "metrics.parquet") if (run_dir / "metrics.parquet").exists() else pl.DataFrame()
    charts = ""
    if not frame.is_empty():
        charts += _svg_lines(
            {"best": frame["best"].to_list(), "mean": frame["mean"].to_list(), "median": frame["median"].to_list()},
            title="Fitness",
        )
        charts += _svg_lines(
            {"Diversität": frame["diversity"].to_list()}, title="Diversität (mittlere paarweise Genomdistanz)"
        )
    gate_rows = "".join(
        f"<tr><td>{'✔' if r.passed else '✘'}</td><td>{html.escape(r.name)}</td><td>{html.escape(r.detail)}</td></tr>"
        for r in gates.results
    )
    doc = f"""<!doctype html><html lang="de"><meta charset="utf-8"><title>Bericht {html.escape(run_dir.name)}</title>
<style>body{{font-family:system-ui;max-width:900px;margin:2rem auto;padding:0 1rem}}td,th{{border:1px solid #ccc;padding:4px 8px}}table{{border-collapse:collapse}}pre{{background:#f4f4f4;padding:8px;overflow:auto}}</style>
<h1>Bericht: {html.escape(run_dir.name)}</h1>
<p>Gesamtergebnis der Gates: <b>{"bestanden" if gates.passed else "NICHT bestanden"}</b></p>
<table><tr><th></th><th>Gate</th><th>Ergebnis</th></tr>{gate_rows}</table>
<h2>Kurven</h2>{charts}
<h2>Model Card</h2><pre>{html.escape(card)}</pre>
<h2>Manifest</h2><pre>{html.escape(json.dumps(manifest, indent=2, default=str))}</pre></html>"""
    (run_dir / "model_card.md").write_text(card, encoding="utf-8")
    out = run_dir / "report.html"
    out.write_text(doc, encoding="utf-8")
    return out
