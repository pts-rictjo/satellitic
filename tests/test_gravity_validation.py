import math
import numpy as np
import pytest

from satellitic.validation.validate_earth_j2 import (
    analytical_raan_rate_rad_s,
    orbital_plane_elements,
)


def test_analytical_j2_raan_rate_signs():
    args = (3.98600435507e14, 6_378_136.6, 1.08262617385222e-3,
            7_078_136.6, 0.0)
    prograde = analytical_raan_rate_rad_s(*args, math.radians(30))
    polar = analytical_raan_rate_rad_s(*args, math.radians(90))
    retrograde = analytical_raan_rate_rad_s(*args, math.radians(120))
    assert prograde < 0 < retrograde
    assert abs(polar) < 1e-18


def test_orbital_plane_elements_recovers_circular_inclination():
    mu = 3.98600435507e14
    radius = 7_078_136.6
    inclination = math.radians(53.0)
    r = np.array([radius, 0.0, 0.0])
    speed = math.sqrt(mu / radius)
    v = np.array([0.0, speed * math.cos(inclination), speed * math.sin(inclination)])
    inc, raan, eccentricity = orbital_plane_elements(r, v, np.array([0., 0., 1.]), mu)
    assert inc == pytest.approx(inclination)
    assert raan == pytest.approx(0.0)
    assert eccentricity == pytest.approx(0.0, abs=1e-12)
