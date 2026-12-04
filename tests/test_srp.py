"""Tests for the JAX cannonball solar-radiation-pressure kernel."""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from satellitic.gravity import accel_solar_radiation_pressure, accel_light_massive, accel_total


AU = 149597870700.0
EARTH_RADIUS = 6371000.0


class SRPParams(NamedTuple):
    satellite_indices: jnp.ndarray
    satellite_parent: jnp.ndarray
    planet_indices: jnp.ndarray
    planet_R: jnp.ndarray
    srp_sun_index: jnp.ndarray
    srp_area_to_mass: jnp.ndarray
    srp_Cr: jnp.ndarray
    srp_shadow_model: jnp.ndarray


def _params(shadow_model):
    return SRPParams(
        satellite_indices=jnp.asarray([2], dtype=jnp.int32),
        satellite_parent=jnp.asarray([0], dtype=jnp.int32),
        planet_indices=jnp.asarray([0], dtype=jnp.int32),
        planet_R=jnp.asarray([EARTH_RADIUS]),
        srp_sun_index=jnp.asarray(1, dtype=jnp.int32),
        srp_area_to_mass=jnp.asarray([0.01]),
        srp_Cr=jnp.asarray([1.3]),
        srp_shadow_model=jnp.asarray(shadow_model, dtype=jnp.int32),
    )

def test_srp_magnitude_and_direction_without_shadow():
    # Earth at origin, Sun at +X, satellite on the sun-facing side.
    r = jnp.asarray([[0.0, 0.0, 0.0], [AU, 0.0, 0.0], [7.0e6, 0.0, 0.0]])
    a = np.asarray(accel_solar_radiation_pressure(r, _params(0)))
    d = AU - 7.0e6
    expected = 4.560e-6 * 1.3 * 0.01 * (AU / d) ** 2
    assert np.allclose(a[2], [-expected, 0.0, 0.0], rtol=1e-12, atol=1e-18)
    assert np.allclose(a[:2], 0.0)

def test_cylindrical_shadow_suppresses_srp_in_earth_umbra():
    # Satellite is directly behind Earth relative to the Sun.
    r = jnp.asarray([[0.0, 0.0, 0.0], [AU, 0.0, 0.0], [-7.0e6, 0.0, 0.0]])
    a = np.asarray(accel_solar_radiation_pressure(r, _params(1)))
    assert np.allclose(a, 0.0, atol=1e-18)

def test_no_shadow_model_keeps_satellite_illuminated():
    r = jnp.asarray([[0.0, 0.0, 0.0], [AU, 0.0, 0.0], [-7.0e6, 0.0, 0.0]])
    a = np.asarray(accel_solar_radiation_pressure(r, _params(0)))
    assert np.linalg.norm(a[2]) > 0.0


class GravityParams(NamedTuple):
    G: jnp.ndarray
    idx_light: jnp.ndarray
    idx_massive: jnp.ndarray

def test_light_satellite_receives_summed_sun_and_moon_point_mass_gravity():
    # The existing N-body light<-massive kernel sums every massive source.
    # Index 0 is Earth, 1 Sun, 2 Moon, and 3 is a light satellite.
    G = 6.67430e-11
    r = jnp.asarray([[0.0, 0.0, 0.0], [AU, 0.0, 0.0],
                     [0.0, 3.844e8, 0.0], [7.0e6, 0.0, 0.0]])
    m = jnp.asarray([5.972e24, 1.989e30, 7.346e22, 0.0])
    params = GravityParams(
        G=jnp.asarray(G),
        idx_light=jnp.asarray([3], dtype=jnp.int32),
        idx_massive=jnp.asarray([0, 1, 2], dtype=jnp.int32),
    )
    a = np.asarray(accel_light_massive(r, m, params))[3]
    expected = np.zeros(3)
    for source in (0, 1, 2):
        dr = np.asarray(r[source]) - np.asarray(r[3])
        expected += G * float(m[source]) * dr / np.linalg.norm(dr) ** 3
    assert np.allclose(a, expected, rtol=1e-12, atol=1e-18)


class TotalParams(NamedTuple):
    G: jnp.ndarray
    idx_massive: jnp.ndarray
    idx_light: jnp.ndarray
    satellite_indices: jnp.ndarray
    satellite_parent: jnp.ndarray
    planet_indices: jnp.ndarray
    planet_R: jnp.ndarray
    planet_MU: jnp.ndarray
    planet_Jn: jnp.ndarray
    planet_Jn_axis: jnp.ndarray
    planet_J2: jnp.ndarray
    srp_sun_index: jnp.ndarray
    srp_area_to_mass: jnp.ndarray
    srp_Cr: jnp.ndarray
    srp_shadow_model: jnp.ndarray

class NoCollisionConfig(NamedTuple):
    has_satellites: bool
    use_collisions: bool

def test_srp_is_composed_inside_jitted_total_acceleration():
    r = jnp.asarray([[0.0, 0.0, 0.0], [AU, 0.0, 0.0], [7.0e6, 0.0, 0.0]])
    m = jnp.asarray([0.0, 0.0, 0.0])
    common = dict(
        G=jnp.asarray(0.0),
        idx_massive=jnp.asarray([0, 1], dtype=jnp.int32),
        idx_light=jnp.asarray([2], dtype=jnp.int32),
        satellite_indices=jnp.asarray([2], dtype=jnp.int32),
        satellite_parent=jnp.asarray([0], dtype=jnp.int32),
        planet_indices=jnp.asarray([0], dtype=jnp.int32),
        planet_R=jnp.asarray([EARTH_RADIUS]),
        planet_MU=jnp.asarray([3.986004418e14]),
        planet_Jn=jnp.zeros((1, 1)),
        planet_Jn_axis=jnp.asarray([[0.0, 0.0, 1.0]]),
        planet_J2=jnp.zeros((1,)),
        srp_sun_index=jnp.asarray(1, dtype=jnp.int32),
        srp_area_to_mass=jnp.asarray([0.01]),
        srp_Cr=jnp.asarray([1.3]),
        srp_shadow_model=jnp.asarray(0, dtype=jnp.int32),
    )
    cfg = NoCollisionConfig(has_satellites=True, use_collisions=False)
    with_srp = np.asarray(accel_total(r, m, TotalParams(**common), cfg))
    no_srp = dict(common)
    no_srp["srp_area_to_mass"] = jnp.asarray([0.0])
    without_srp = np.asarray(accel_total(r, m, TotalParams(**no_srp), cfg))
    srp_only = np.asarray(accel_solar_radiation_pressure(r, TotalParams(**common)))
    assert np.allclose(with_srp - without_srp, srp_only, rtol=1e-12, atol=1e-18)
