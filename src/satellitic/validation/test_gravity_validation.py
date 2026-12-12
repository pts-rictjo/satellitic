import numpy as np
import pytest

from satellitic.gravity_validation import (
    MU_EARTH, R_EARTH, J2_EARTH,
    zonal_acceleration_numpy, j2_acceleration_closed_form,
    propagate_two_body_zonal, validate_j2_orbit, compare_jax_kernel,
)


def test_numpy_j2_general_formula_matches_closed_form():
    r = np.array([7.1e6, -1.2e6, 2.4e6])
    general = zonal_acceleration_numpy(r, MU_EARTH, R_EARTH, {2: J2_EARTH})
    closed = j2_acceleration_closed_form(r)
    np.testing.assert_allclose(general, closed, rtol=2e-14, atol=1e-14)


def test_numpy_zonal_kernel_handles_axis_and_equator():
    for r in (np.array([0.0, 0.0, 7.0e6]), np.array([7.0e6, 0.0, 0.0])):
        a = zonal_acceleration_numpy(r, MU_EARTH, R_EARTH,
                                     {2: J2_EARTH, 3: -2.5e-6, 4: 1.6e-6})
        assert np.all(np.isfinite(a))


def test_two_body_energy_is_stable_at_small_step():
    r0 = np.array([7.0e6, 0.0, 0.0])
    v0 = np.array([0.0, np.sqrt(MU_EARTH/7.0e6), 0.0])
    result = propagate_two_body_zonal(r0, v0, coefficients={}, dt=2.0,
                                      duration=6000.0, sample_interval=60.0)
    energy = (np.sum(result["velocity_m_s"]**2, axis=1)/2
              - MU_EARTH/np.linalg.norm(result["position_m"], axis=1))
    assert np.ptp(energy)/abs(np.mean(energy)) < 2e-8


def test_j2_orbit_has_expected_direction_of_raan_drift():
    result = validate_j2_orbit(duration_s=2*86400.0, dt_s=10.0,
                               sample_interval_s=180.0)
    measured = result["measured_j2_raan_rate"]["raan_rate_rad_s"]
    theory = result["theoretical_j2_raan_rate_rad_s"]
    assert measured < 0.0  # prograde orbit, inclination < 90 degrees
    assert abs(measured/theory - 1.0) < 0.12
    assert abs(result["measured_two_body_raan_rate"]["raan_rate_deg_day"]) < 1e-7


def test_jax_kernel_matches_independent_numpy_reference():
    pytest.importorskip("jax")
    result = compare_jax_kernel(
        [7.0e6, 1.0e6, 2.0e6],
        coefficients={2: J2_EARTH, 3: -2.5e-6, 4: 1.6e-6},
        spin_axis=[0.2, 0.3, 0.9327379053],
    )
    assert result["relative_error"] < 1e-12
