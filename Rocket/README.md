# Projekte – Smart Rockets

Ein Raketen-Geschicklichkeitsspiel, in dem du gegen einen **Computergegner antrittst, der durch genetische
Algorithmen trainiert wurde** – ohne Machine-Learning-Bibliotheken. Alles (Physik, Planung, GA-Engine,
Statistik, MLOps-Pipeline) ist selbst geschrieben; Abhängigkeiten: `pygame-ce`, `numpy`, `polars`, `tomli-w`.

## Schnellstart

```bash
./run.sh            # Linux/macOS: Menü (legt die uv-Umgebung beim ersten Start an)
.\run.ps1           # Windows PowerShell
./run.sh train-view # Training live ansehen
./run.sh test       # Tests
```

Voraussetzung: [uv](https://docs.astral.sh/uv/) und Python 3.13. Ohne uv: `pip install -e ".[dev]"`
und `python -m projekte`.

## Spielmodi

| Modus | Beschreibung |
|---|---|
| **Solo** | 8 handgebaute Kampagnen-Level plus Zufallslevel (Seed wählbar). Medaillen nach Punkten. |
| **Duell** | Du und der Computer fliegen gleichzeitig dasselbe Level. Schwierigkeit = Champion aus Generation 10 (Anfänger), 50 (Mittel) oder der beste (Profi). |
| **Training ansehen** | Der GA läuft in einem eigenen Prozess; du siehst Population, Fitness-Kurve, Genom-Streifen, Inseln, MAP-Elites-Karte und Parameter-Radar. |
| **Replay** | Deterministische Wiederholung von Champion und eigenen Läufen. |

Steuerung: Pfeiltasten oder `WASD` (hoch / Leertaste = Schub, links/rechts = drehen), `R` Neustart, `ESC` Menü.
Im Trainings-Viewer: `Leertaste` Pause, `1`–`6` Tempo (x1 … Turbo), `←/→` Generation, `Tab` Kind wechseln,
`G` Raster/Einzelansicht.

Landung gelingt bei |v| < 45, |vx| < 25, |Winkel| < 0,30 rad, |Drehrate| < 1,5, auf der Plattform und
nach allen Checkpoints. Treibstoffkapseln geben Punkte und +25 Treibstoff.

## Die zwei Genom-Typen

* **Typ A – Flugplan** (`FlightPlanGenome`, 80 Segmente × 3 Gene): offene Steuerung ohne Sensoren, gilt für ein
  Level. Lehrreich: Der Horizont wächst mit dem Training, bis die Rakete landet.
* **Typ B – Autopilot** (`AutopilotGenome`, 42 Gene): ein handgeschriebener, regelbasierter Pilot (A\*-Pfad,
  PD-Lageregelung, 10 Raycasts, Subsumption: folgen / Kapsel / Landung / Ausweichen). Der GA lernt seine
  Konstanten über viele prozedurale Level. Dieser Typ ist der Duell-Gegner.

## Genetischer Algorithmus

Selbst implementiert in `src/projekte/ga/`: SBX-Crossover und Polynomial-Mutation, Turnierselektion, Elitismus,
selbstadaptive Mutationsschrittweite, **Inselmodell** mit Ringmigration, **Novelty Search**, **MAP-Elites**,
memetisches Hill-Climbing, Neustart bei Stagnation und ein **Curriculum** über die Level-Schwierigkeit.
Baselines: Zufallssuche, einfacher Lehrbuch-GA und CMA-ES. Alle Läufe sind per Seed deterministisch
(`make_rng(seed, *keys)`).

Fitness: gestufter Fortschritt über ein Distanzfeld (kein „Alles-oder-nichts“), Kapseln, Landebonus und ein
sanfter Gradient für weiche Landungen; Typ B optimiert robust (Mittel − λ·Streuung über Level).
Die Punkte für Menschen (`human_score`) sind davon getrennt.

## Level

* Trainingslevel `0–999`, Validierung `1000–1199`, Test `2000–2199` (prozedural, A\*-validiert).
* Kampagne: `levels/campaign/*.toml`. Eigene Level: `./run.sh level-gen --seed 7 --out levels/mein.toml`.

## MLOps-Pipeline

```bash
./run.sh train --config configs/train_autopilot.toml --run-id main      # Training, schreibt runs/main
./run.sh evaluate --run runs/main --set test --n 100                    # Landequote + Bootstrap-Konfidenzintervall
./run.sh benchmark --seeds 5 --generations 30 --out runs/benchmark      # GA vs. Zufall vs. einfacher GA vs. CMA-ES
./run.sh promote --run runs/main --benchmark runs/benchmark             # Gates prüfen, Champion nach models/
```

Jeder Lauf schreibt `config.toml`, `manifest.json` (Git-Commit, Config-Digest, Level-Set-Hash, Ergebnis-Hash),
`metrics.parquet`, `best_genomes.npy`, `champion.npy` und `checkpoint.pkl` (`--resume`). Die Freigabe-Schwellen
stehen in `configs/gates.toml`. Beim Promoten entstehen ein HTML-Report und eine Model Card in `models/`.

## Qualitätssicherung

`./run.sh ci` führt alles wie die Pipeline aus (`.github/workflows/ci.yml`): Dependency-Blocklist
(`ci/check_deps.py` verbietet torch, sklearn, NEAT u. a.), `ruff`, `mypy --strict`, `pytest` (Unit-,
Hypothesis-Property-Tests, Operator-Benchmarks auf Sphere/Rastrigin, Determinismus-Hash) und ein Smoke-Training.

## Projektstruktur

```
src/projekte/
  sim/       Physik (numpy-vektorisiert), Level, Generator, Validator, Punktewertung
  planning/  Belegungsraster, A*, Distanzfeld, Fortschritt
  agents/    Flugplan-, Autopilot- und Mensch-Agent
  ga/        Schema, Operatoren, Selektion, Inseln, Novelty, MAP-Elites, Engine, Baselines
  mlops/     Config, Tracker, Manifest, Statistik, Gates, Registry, Report, Pipeline
  game/      pygame-Anwendung, Szenen, Render, HUD, Assets, Trainings-Viewer
configs/  levels/  assets/  models/  ci/  tests/
```

## Assets

Alle Bilder und Töne sind selbst erzeugt und CC0 – siehe [ASSETS.md](ASSETS.md).
