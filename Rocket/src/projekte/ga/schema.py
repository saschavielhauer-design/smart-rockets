"""Genom-Schema: Gene mit fester Position (Locus), Wertebereich und Typ."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class GeneSpec:
    """Beschreibt ein Gen: Name, Grenzen und Art (``float`` oder ``int``)."""

    name: str
    low: float
    high: float
    kind: str = "float"


class GenomeSchema:
    """Geordnete Folge von Gen-Spezifikationen; beschreibt alle Genome eines Typs."""

    def __init__(self, specs: list[GeneSpec]) -> None:
        self.specs = tuple(specs)
        self.names = tuple(s.name for s in specs)
        self.low: F64 = np.array([s.low for s in specs], dtype=np.float64)
        self.high: F64 = np.array([s.high for s in specs], dtype=np.float64)
        self.is_int = np.array([s.kind == "int" for s in specs])
        self.index = {n: i for i, n in enumerate(self.names)}

    def __len__(self) -> int:
        return len(self.specs)

    @property
    def span(self) -> F64:
        """Breite des Wertebereichs je Gen."""
        return self.high - self.low

    def clip(self, genomes: F64) -> F64:
        """Klemmt auf die Grenzen und rundet ganzzahlige Gene."""
        out = np.clip(genomes, self.low, self.high)
        if self.is_int.any():
            out[..., self.is_int] = np.round(out[..., self.is_int])
        return out

    def random(self, rng: np.random.Generator, n: int) -> F64:
        """n zufällige Genome, gleichverteilt im erlaubten Bereich."""
        return self.clip(rng.uniform(self.low, self.high, size=(n, len(self))))

    def normalize(self, genomes: F64) -> F64:
        """Skaliert Allele auf [0, 1] (für Distanzen und Visualisierung)."""
        return (genomes - self.low) / np.maximum(self.span, 1e-12)

    def denormalize(self, unit: F64) -> F64:
        """Umkehrung von :meth:`normalize`."""
        return self.low + unit * self.span


def flightplan_schema(n_segments: int = 80) -> GenomeSchema:
    """Typ A: n Segmente aus (thrust, turn, duration)."""
    specs: list[GeneSpec] = []
    for i in range(n_segments):
        specs += [
            GeneSpec(f"seg{i}_thrust", 0.0, 1.0),
            GeneSpec(f"seg{i}_turn", -1.0, 1.0),
            GeneSpec(f"seg{i}_duration", 3.0, 30.0, "int"),
        ]
    return GenomeSchema(specs)


N_RAYS = 10
_AUTOPILOT_SCALARS = [
    GeneSpec("lookahead_px", 20, 120),
    GeneSpec("cruise_speed", 40, 200),
    GeneSpec("brake_factor", 4, 16),
    GeneSpec("corner_slow", 0, 1.5),
    GeneSpec("velocity_gain", 0.5, 6),
    GeneSpec("attitude_kp", 0.5, 8),
    GeneSpec("attitude_kd", 0.1, 2),
    GeneSpec("max_tilt_deg", 10, 60),
    GeneSpec("thrust_on", 0.03, 0.4),
    GeneSpec("thrust_hysteresis", 0.1, 0.9),
]
_AUTOPILOT_TAIL = [
    GeneSpec("obstacle_predict_s", 0, 1.5),
    GeneSpec("emergency_dist", 10, 50),
    GeneSpec("emergency_boost", 1, 4),
    GeneSpec("capsule_detour_px", 0, 200),
    GeneSpec("capsule_min_fuel", 0, 80),
    GeneSpec("landing_start_alt", 90, 300),
    GeneSpec("landing_vy_target", 10, 45),
    GeneSpec("landing_k", 0.3, 2.0),
    GeneSpec("flare_alt", 20, 100),
    GeneSpec("flare_tilt_deg", 2, 20),
    GeneSpec("fuel_reserve", 0, 40),
    GeneSpec("landing_vx_gain", 0.3, 2.0),
]


def autopilot_schema() -> GenomeSchema:
    """Typ B: 42 Konstanten des regelbasierten Autopiloten."""
    specs = list(_AUTOPILOT_SCALARS)
    specs += [GeneSpec(f"ray_k_threshold_{j}", 20, 100) for j in range(N_RAYS)]
    specs += [GeneSpec(f"ray_k_gain_{j}", 0, 300) for j in range(N_RAYS)]
    specs += _AUTOPILOT_TAIL
    return GenomeSchema(specs)


AUTOPILOT_SCHEMA = autopilot_schema()
FLIGHTPLAN_SCHEMA = flightplan_schema(80)

DEFAULT_AUTOPILOT: dict[str, float] = {
    "lookahead_px": 60,
    "cruise_speed": 110,
    "brake_factor": 9,
    "corner_slow": 0.8,
    "velocity_gain": 2.5,
    "attitude_kp": 3.0,
    "attitude_kd": 0.6,
    "max_tilt_deg": 35,
    "thrust_on": 0.12,
    "thrust_hysteresis": 0.5,
    "obstacle_predict_s": 0.6,
    "emergency_dist": 28,
    "emergency_boost": 2.0,
    "capsule_detour_px": 90,
    "capsule_min_fuel": 30,
    "landing_start_alt": 160,
    "landing_vy_target": 25,
    "landing_k": 0.9,
    "flare_alt": 45,
    "flare_tilt_deg": 8,
    "fuel_reserve": 10,
    "landing_vx_gain": 1.0,
}


def default_autopilot_genome() -> F64:
    """Von Hand gesetztes Referenzgenom (nur für Tests und Vergleiche, nicht fürs Training)."""
    g = np.zeros(len(AUTOPILOT_SCHEMA))
    for i, name in enumerate(AUTOPILOT_SCHEMA.names):
        if name in DEFAULT_AUTOPILOT:
            g[i] = DEFAULT_AUTOPILOT[name]
        elif name.startswith("ray_k_threshold"):
            g[i] = 60
        elif name.startswith("ray_k_gain"):
            g[i] = 120
    return g
