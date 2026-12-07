import numpy as np
import pytest
from satellitic.analysis import resolve_pointing, PointingError


def test_fixed_enu_boresight_is_unit_vector():
    p = resolve_pointing({"type": "fixed", "frame": "local_enu", "azimuth_deg": 90, "elevation_deg": 0})
    np.testing.assert_allclose(p.direction, [[1.0, 0.0, 0.0]], atol=1e-12)


def test_uniform_random_is_reproducible_and_unit_length():
    cfg = {"type": "random", "frame": "local_enu", "sampling": "per_frame", "distribution": {"type": "uniform"}}
    a = resolve_pointing(cfg, seed=7, n_samples=100)
    b = resolve_pointing(cfg, seed=7, n_samples=100)
    np.testing.assert_array_equal(a.direction, b.direction)
    np.testing.assert_allclose(np.linalg.norm(a.direction, axis=1), 1.0)


def test_uniform_distribution_has_solid_angle_sampling():
    cfg = {"type": "random", "frame": "local_enu", "distribution": {"type": "uniform", "elevation_range_deg": [0, 90]}}
    p = resolve_pointing(cfg, seed=11, n_samples=20000)
    # sin(elevation) is uniform for a uniform solid-angle sample.
    sin_el = p.direction[:, 2]
    assert abs(float(np.mean(sin_el)) - 0.5) < 0.015


def test_gaussian_requires_means():
    with pytest.raises(PointingError):
        resolve_pointing({"type": "random", "frame": "local_enu", "distribution": {"type": "gaussian"}})
