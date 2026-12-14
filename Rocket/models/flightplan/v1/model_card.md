# Model Card: flightplan (Lauf flightplan-l1)

## Herkunft
- Seed: 0
- Code-Stand (Git): unknown
- Level-Sets: {'train': [0, 1000], 'validation': [1000, 1200], 'test': [2000, 2200]} (Hash 37c283e659a2)
- Ergebnis-Hash: 06d42de155c1bed6d4dd7ec7f4448c041a46ca7210f4e5395a1b1c24756c6638
- Python 3.13.18, numpy 2.5.3

## Test-Set (nie im Training gesehen)
- Landequote: 100.0%
- Median-Score: 1

## Gates
- ✔ Kampagnen-Level gelöst: gelandet

## Konfiguration
```toml
[run]
genome_type = "flightplan"
seed = 0
generations = 250
level = "levels/campaign/01_erster_flug.toml"
levels_per_gen = 6
lam = 0.3
curriculum_start = 0.25
curriculum_step = 0.1
curriculum_threshold = 0.5
workers = 2
checkpoint_every = 20
algorithm = "ga"

[ga]
n_islands = 4
island_size = 40
selection = "tournament"
tournament_k = 3
crossover = "segment"
crossover_prob = 0.9
sbx_eta = 15.0
mutation = "polynomial"
mutation_rate = 0.06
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
novelty_weight = 0.0
novelty_k = 8
novelty_archive_add = 3
map_elites = true
map_bins = 10
map_inject = 2
map_inject_interval = 5
memetic_top = 0
memetic_steps = 2
stagnation_window = 25
restart_fraction = 0.7
restart_mutation_scale = 3.0
init = "flightplan_hover"
horizon_start = 20
horizon_grow_every = 20
horizon_step = 10
```

## Grenzen des Champions
- Dynamische Hindernisse (Mover, Laser, Wind, Gravitation) sind dem Pfadplaner unbekannt; der Pilot reagiert nur über Sensoren.
- Gelernt wurde nur auf prozeduralen Leveln dieses Generators; fremde Level-Formen können scheitern.
- Die Fitness ist zufallsabhängig (Level-Stichprobe je Generation); einzelne Läufe streuen.
