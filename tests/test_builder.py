"""Focused tests for the definition-resolution layer."""
import numpy as np
import pytest

from satellitic.builder import build_simulation
from satellitic.constants import systems_5Cs142dE


def test_standard_solar_system_and_independent_overrides():
    built = build_simulation(
        universe_constants={"G": 6.67430e-11},
        celestial_constants={"Earth": {"J2": 1.08262668e-3}},
        initial_conditions={
            "Earth": {
                "position_m": [1.5e11, 0, 0],
                "velocity_m_s": [0, 29780, 0],
            }
        },
    )
    r, v, m, _, names = built.run_system.phase_state()
    earth = list(names).index("Earth")
    np.testing.assert_allclose(r[earth], [1.5e11, 0, 0])
    np.testing.assert_allclose(v[earth], [0, 29780, 0])
    assert built.celestial_constants["Earth"]["J2"] == pytest.approx(1.08262668e-3)
    assert built.celestial_constants["Earth"]["mu_m3_s2"] == pytest.approx(
        built.universe_constants["G"] * built.celestial_constants["Earth"]["mass_kg"]
    )
    assert len(m) == 10


def test_existing_abd_constellation_input_is_preserved():
    systems = {key: systems_5Cs142dE[key] for key in ("A", "B", "D")}
    built = build_simulation(satellite_topology={"Earth": systems})
    _, _, masses, _, _ = built.run_system.phase_state()
    assert len(masses) == 11082
    assert len(built.run_system.satellites_object) == 1
    assert built.legacy_system_constants["Earth-J2"] == pytest.approx(1.08262668e-3)


def test_custom_parent_graph_generates_missing_velocities():
    built = build_simulation(
        system_topology={
            "Primary": {"type": "Star"},
            "World": {"type": "Planet", "parent": "Primary"},
            "Moonlet": {"type": "Moon", "parent": "World"},
        },
        celestial_constants={
            "Primary": {"mass_kg": 1e30, "radius_m": 7e8},
            "World": {"mass_kg": 6e24, "radius_m": 6.4e6},
            "Moonlet": {"mass_kg": 7e22, "radius_m": 1.7e6},
        },
        initial_conditions={
            "Primary": {"position_m": [0, 0, 0], "velocity_m_s": [0, 0, 0]},
            "World": {"position_m": [1e11, 0, 0]},
            "Moonlet": {"position_m": [1.004e11, 0, 0]},
        },
    )
    _, velocities, _, _, _ = built.run_system.phase_state()
    assert np.all(np.isfinite(velocities))
    assert np.linalg.norm(velocities[1]) > 0
    assert np.linalg.norm(velocities[2]) > 0


def test_dictionary_satellites_use_parent_specific_constants():
    built = build_simulation(
        system_topology={"Earth": [0, [0, 0, 0], 5.972e24, 6.378e6, 1]},
        satellite_topology={"Earth": {"test": [(500, 1, 2, 53, 0)]}},
    )
    positions, _, masses, _, _ = built.run_system.phase_state()
    assert len(masses) == 3
    expected = built.celestial_constants["Earth"]["radius_m"] + 500e3
    assert np.linalg.norm(positions[1] - positions[0]) == pytest.approx(expected)


def test_unknown_body_and_parent_cycle_are_rejected():
    with pytest.raises(ValueError, match="absent from topology"):
        build_simulation(celestial_constants={"Pluto": {"mass_kg": 1, "radius_m": 1}})

    with pytest.raises(ValueError, match="Cycle"):
        build_simulation(
            system_topology={
                "A": {"type": "Planet", "parent": "B"},
                "B": {"type": "Planet", "parent": "A"},
            },
            celestial_constants={
                "A": {"mass_kg": 1, "radius_m": 1},
                "B": {"mass_kg": 1, "radius_m": 1},
            },
            initial_conditions={
                "A": {"position_m": [1, 0, 0]},
                "B": {"position_m": [2, 0, 0]},
            },
        )
