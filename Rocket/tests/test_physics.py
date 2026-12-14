"""Physik: Grundverhalten, Invarianten, Determinismus."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from projekte.agents.autopilot_agent import AutopilotAgent
from projekte.ga.schema import default_autopilot_genome
from projekte.sim.generator import generate_level
from projekte.sim.physics import CRASHED, FLYING, Swarm, run


def test_free_fall_crashes_on_ground() -> None:
    sim = Swarm(generate_level(1), 3)
    for _ in range(60 * 30):
        sim.step(np.zeros(3), np.zeros(3))
        if not sim.alive.any():
            break
    assert (sim.status == CRASHED).all()


def test_fuel_never_negative_and_bounded() -> None:
    sim = Swarm(generate_level(2), 4)
    for _ in range(300):
        sim.step(np.ones(4), np.zeros(4))
    assert (sim.fuel >= 0).all() and (sim.fuel <= sim.cfg.fuel_capacity).all()


def test_no_thrust_without_fuel() -> None:
    sim = Swarm(generate_level(3), 1)
    sim.fuel[:] = 0.0
    sim.step(np.ones(1), np.zeros(1))
    assert sim.fuel[0] == 0.0


@given(st.integers(min_value=0, max_value=200))
@settings(max_examples=15, deadline=None)
def test_run_is_deterministic(seed: int) -> None:
    level = generate_level(seed)
    genome = default_autopilot_genome()
    outs = []
    for _ in range(2):
        out, _ = run(Swarm(level, 1), AutopilotAgent(genome[None, :]), max_ticks=400)
        outs.append((out.x if hasattr(out, "x") else out.end_x, out.end_y, out.status.copy()))
    assert np.array_equal(outs[0][0], outs[1][0]) and np.array_equal(outs[0][2], outs[1][2])


def test_state_stays_finite_under_random_controls() -> None:
    rng = np.random.default_rng(0)
    sim = Swarm(generate_level(5), 16)
    for _ in range(600):
        sim.step(rng.random(16), rng.uniform(-1, 1, 16))
    for arr in (sim.x, sim.y, sim.vx, sim.vy, sim.ang, sim.angv):
        assert np.isfinite(arr).all()
    assert FLYING == 0
