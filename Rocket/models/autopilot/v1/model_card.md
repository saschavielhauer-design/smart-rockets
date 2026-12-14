# Model Card: autopilot (Lauf autopilot-main)

## Herkunft
- Seed: 0
- Code-Stand (Git): unknown
- Level-Sets: {'train': [0, 1000], 'validation': [1000, 1200], 'test': [2000, 2200]} (Hash 37c283e659a2)
- Ergebnis-Hash: 0e94ec95a3a68f21209aae261a114246ac1f88bf575db31d2e1ee66234bd3607
- Python 3.13.18, numpy 2.5.3

## Test-Set (nie im Training gesehen)
- Landequote: 93.5%
- Median-Score: 1345

## Gates
- ✔ Landequote Test-Set: 93.5% (Schwelle ≥ 55%)
- ✔ Median-Score Test-Set: 1345 (Schwelle ≥ 900)
- ✔ Kein Rückschritt: kein früherer Champion vorhanden
- ✔ Nicht schlechter als random: Δ Median GA−random 19.000 [-47.500, 37.500] über 3 Seeds: nicht unterscheidbar
- ✔ Nicht schlechter als simple_ga: Δ Median GA−simple_ga -18.500 [-88.000, 52.000] über 3 Seeds: nicht unterscheidbar

## Konfiguration
```toml
[run]
genome_type = "autopilot"
seed = 0
generations = 120
level = "levels/campaign/01_erster_flug.toml"
levels_per_gen = 8
lam = 0.3
curriculum_start = 0.25
curriculum_step = 0.1
curriculum_threshold = 0.5
workers = 2
checkpoint_every = 10
algorithm = "ga"

[ga]
n_islands = 4
island_size = 40
selection = "tournament"
tournament_k = 3
crossover = "sbx"
crossover_prob = 0.9
sbx_eta = 15.0
mutation = "polynomial"
mutation_rate = 0.08
mutation_eta = 20.0
self_adaptive = true
elite = 2
migration_interval = 10
migration_count = 2
island_mutation_scales = [
    0.6,
    1.0,
    1.4,
    2.0,
]
fitness_sharing = false
share_radius = 0.15
novelty_weight = 0.1
novelty_k = 8
novelty_archive_add = 3
map_elites = true
map_bins = 10
map_inject = 2
map_inject_interval = 5
memetic_top = 0
memetic_steps = 2
stagnation_window = 20
restart_fraction = 0.7
restart_mutation_scale = 3.0
init = "uniform"
horizon_start = 20
horizon_grow_every = 20
horizon_step = 10
```

## Grenzen des Champions
- Dynamische Hindernisse (Mover, Laser, Wind, Gravitation) sind dem Pfadplaner unbekannt; der Pilot reagiert nur über Sensoren.
- Gelernt wurde nur auf prozeduralen Leveln dieses Generators; fremde Level-Formen können scheitern.
- Die Fitness ist zufallsabhängig (Level-Stichprobe je Generation); einzelne Läufe streuen.
