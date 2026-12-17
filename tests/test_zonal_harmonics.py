"""Regression and analytical checks for arbitrary-axis zonal gravity."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from satellitic.builder import build_simulation
from satellitic.constants import build_params
from satellitic.gravity import accel_zonal_harmonics
from satellitic.main_simulator import _build_ledger

MU = 3.986004418e14
R_EARTH = 6_378_137.0
J2_EARTH = 1.08262668e-3


def _gravity_case(coefficients, axis=(0.0, 0.0, 1.0)):
    r = jnp.asarray([[0.0, 0.0, 0.0], [7.0e6, 1.0e6, 2.0e6]], dtype=jnp.float64)
    axis = jnp.asarray(axis, dtype=jnp.float64)
    axis = axis / jnp.linalg.norm(axis)
    params = {
        "satellite_indices": jnp.asarray([1], dtype=jnp.int32),
        "satellite_parent": jnp.asarray([0], dtype=jnp.int32),
        "planet_indices": jnp.asarray([0], dtype=jnp.int32),
        "planet_R": jnp.asarray([R_EARTH]),
        "planet_MU": jnp.asarray([MU]),
        "planet_Jn": jnp.asarray([coefficients], dtype=jnp.float64),
        "planet_Jn_axis": axis[None, :],
    }
    return r, params


def _legendre_values(u, max_degree):
    values = [1.0, u]
    for degree in range(2, max_degree + 1):
        values.append(
            ((2 * degree - 1) * u * values[-1] - (degree - 1) * values[-2]) / degree
        )
    return values


def test_j2_matches_legacy_z_axis_formula():
    r, params = _gravity_case([J2_EARTH])
    actual = np.asarray(accel_zonal_harmonics(r, params)[1])
    rel = np.asarray(r[1])
    radius = np.linalg.norm(rel)
    factor = 1.5 * J2_EARTH * MU * R_EARTH**2 / radius**5
    z2_r2 = rel[2] ** 2 / radius**2
    expected = factor * np.asarray([
        rel[0] * (5 * z2_r2 - 1),
        rel[1] * (5 * z2_r2 - 1),
        rel[2] * (5 * z2_r2 - 3),
    ])
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-17)


def test_j2_j3_j4_match_gradient_of_declared_potential():
    coefficients = [J2_EARTH, -2.5e-6, 1.6e-6]
    axis = jnp.asarray([0.2, 0.3, 0.9327379053], dtype=jnp.float64)
    axis = axis / jnp.linalg.norm(axis)
    r, params = _gravity_case(coefficients, axis)
    actual = accel_zonal_harmonics(r, params)[1]

    def perturbing_potential(position):
        radius = jnp.linalg.norm(position)
        u = jnp.dot(position, axis) / radius
        polynomials = _legendre_values(u, 4)
        return MU / radius * sum(
            coefficients[degree - 2]
            * (R_EARTH / radius) ** degree
            * polynomials[degree]
            for degree in range(2, 5)
        )

    expected = -jax.grad(perturbing_potential)(r[1])
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=2e-12, atol=1e-16)


def test_zonal_force_is_rotationally_covariant():
    r, params = _gravity_case([J2_EARTH, -2.5e-6, 1.6e-6], axis=(0.2, 0.3, 0.9327379053))
    original = accel_zonal_harmonics(r, params)[1]
    angle = 0.73
    rotation = jnp.asarray([
        [jnp.cos(angle), 0.0, jnp.sin(angle)],
        [0.0, 1.0, 0.0],
        [-jnp.sin(angle), 0.0, jnp.cos(angle)],
    ])
    rotated_r = r.at[1].set(rotation @ r[1])
    rotated_axis = params["planet_Jn_axis"] @ rotation.T
    rotated_params = {**params, "planet_Jn_axis": rotated_axis}
    rotated = accel_zonal_harmonics(rotated_r, rotated_params)[1]
    np.testing.assert_allclose(np.asarray(rotated), np.asarray(rotation @ original), rtol=2e-13, atol=1e-16)


def test_builder_and_build_params_carry_zonal_map_and_axis():
    axis = [0.2, 0.3, 0.9327379053]
    built = build_simulation(
        system_topology={"Earth": [0, [0, 0, 0], 5.972e24, R_EARTH, 1]},
        celestial_constants={
            "Earth": {
                "zonal_harmonics": {2: J2_EARTH, 3: -2.5e-6, 4: 1.6e-6},
                "spin_axis": axis,
            }
        },
        satellite_topology={"Earth": {"test": [(500, 1, 2, 53, 0)]}},
    )
    ledger = _build_ledger(
        built.run_system,
        {"mass_rule": "max", "mass_epsilon": 1e-12},
        jnp,
    )
    params = build_params(built.run_system)
    np.testing.assert_allclose(np.asarray(params["planet_Jn"]), [[J2_EARTH, -2.5e-6, 1.6e-6]])
    np.testing.assert_allclose(np.asarray(params["planet_Jn_axis"])[0], np.asarray(axis) / np.linalg.norm(axis))
    np.testing.assert_allclose(np.asarray(params["planet_J2"]), [J2_EARTH])
    assert ledger.constants("Earth-zonal_harmonics")[4] == pytest.approx(1.6e-6)


def test_numpy_legacy_kernel_matches_jax_zonal_kernel():
    from satellitic.external.simulation import accel_zonal_harmonics_np

    coefficients = [J2_EARTH, -2.5e-6, 1.6e-6]
    r, params = _gravity_case(coefficients, axis=(0.2, 0.3, 0.9327379053))
    expected = np.asarray(accel_zonal_harmonics(r, params))
    actual = accel_zonal_harmonics_np(
        np.asarray(r), {key: np.asarray(value) for key, value in params.items()}
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-16)


def test_gravity_axis_defaults_to_spin_axis_and_can_be_overridden_independently():
    spin = np.asarray([0.2, 0.3, 0.9327379053], dtype=float)
    gravity = np.asarray([-0.4, 0.1, 0.9110433579], dtype=float)
    built_default = build_simulation(
        system_topology={"Earth": [0, [0, 0, 0], 5.972e24, R_EARTH, 1]},
        celestial_constants={"Earth": {"J2": J2_EARTH, "spin_axis": spin.tolist()}},
        satellite_topology={"Earth": {"test": [(500, 1, 2, 53, 0)]}},
    )
    from satellitic.main_simulator import _build_ledger
    _build_ledger(built_default.run_system, {"mass_rule": "max", "mass_epsilon": 1e-12}, jnp)
    default_params = build_params(built_default.run_system)
    np.testing.assert_allclose(
        np.asarray(default_params["planet_Jn_axis"])[0], spin / np.linalg.norm(spin)
    )
    assert built_default.celestial_constants["Earth"]["gravity_axis_source"] == "spin_axis"

    built_override = build_simulation(
        system_topology={"Earth": [0, [0, 0, 0], 5.972e24, R_EARTH, 1]},
        celestial_constants={
            "Earth": {
                "J2": J2_EARTH,
                "spin_axis": spin.tolist(),
                "gravity_axis": gravity.tolist(),
            }
        },
        satellite_topology={"Earth": {"test": [(500, 1, 2, 53, 0)]}},
    )
    _build_ledger(built_override.run_system, {"mass_rule": "max", "mass_epsilon": 1e-12}, jnp)
    override_params = build_params(built_override.run_system)
    np.testing.assert_allclose(
        np.asarray(override_params["planet_Jn_axis"])[0], gravity / np.linalg.norm(gravity)
    )
    assert built_override.celestial_constants["Earth"]["gravity_axis_source"] == "explicit_vector"
    np.testing.assert_allclose(
        built_override.celestial_constants["Earth"]["spin_axis"], spin / np.linalg.norm(spin)
    )


def test_spin_axis_can_be_derived_from_pole_ra_dec_when_vector_is_absent():
    built = build_simulation(
        system_topology={"Earth": [0, [0, 0, 0], 5.972e24, R_EARTH, 1]},
        celestial_constants={
            "Earth": {
                "J2": J2_EARTH,
                "pole_ra_deg_j2000": 90.0,
                "pole_dec_deg_j2000": 0.0,
            }
        },
        satellite_topology={"Earth": {"test": [(500, 1, 2, 53, 0)]}},
    )
    np.testing.assert_allclose(
        built.celestial_constants["Earth"]["spin_axis"], [0.0, 1.0, 0.0], atol=1e-15
    )
    np.testing.assert_allclose(
        built.celestial_constants["Earth"]["gravity_axis"], [0.0, 1.0, 0.0], atol=1e-15
    )


def test_main_simulator_entry_point_records_independent_gravity_axis(tmp_path):
    from satellitic.main_simulator import main_simulator

    spin = [0.0, 0.0, 1.0]
    gravity = [0.0, 1.0, 0.0]
    result = main_simulator(
        system_topology={"Earth": [0, [0.0, 0.0, 0.0], 5.972e24, R_EARTH, 1]},
        celestial_constants={
            "Earth": {
                "J2": J2_EARTH,
                "spin_axis": spin,
                "gravity_axis": gravity,
            }
        },
        satellite_topology={"Earth": {"test": [(500, 1, 2, 53, 0)]}},
        run_parameters={"Nframes": 0, "steps_per_frame": 1},
        ledger_filename=str(tmp_path / "override.ledger.json"),
        return_details=True,
    )
    resolved = result["built_simulation"].celestial_constants["Earth"]
    np.testing.assert_allclose(resolved["spin_axis"], spin)
    np.testing.assert_allclose(resolved["gravity_axis"], gravity)
    assert resolved["gravity_axis_source"] == "explicit_vector"
