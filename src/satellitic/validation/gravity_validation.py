"""Independent numerical and orbital validation for zonal gravity models.

The routines in this module deliberately use NumPy and a small, independent
Velocity-Verlet integrator.  They do not call the production JAX force kernel
for the reference solution.  This makes them useful as regression checks for
``gravity.accel_zonal_harmonics`` and for the conventions used by topology.

Units are SI: metres, seconds, kilograms, and m**3/s**2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


MU_EARTH = 3.986004418e14
R_EARTH = 6_378_137.0
J2_EARTH = 1.08262668e-3


def legendre_with_derivative(u: np.ndarray | float, max_degree: int):
    """Return ``P_n(u)`` and ``dP_n/du`` for n=0..max_degree.

    Uses the three-term Legendre recurrence and remains well behaved at u=±1.
    """
    if max_degree < 0:
        raise ValueError("max_degree must be non-negative")
    u = np.asarray(u, dtype=float)
    p = [np.ones_like(u)]
    dp = [np.zeros_like(u)]
    if max_degree == 0:
        return p, dp
    p.append(u.copy())
    dp.append(np.ones_like(u))
    for n in range(2, max_degree + 1):
        pn = ((2*n - 1)*u*p[-1] - (n - 1)*p[-2]) / n
        dpn = ((2*n - 1)*(p[-1] + u*dp[-1]) - (n - 1)*dp[-2]) / n
        p.append(pn)
        dp.append(dpn)
    return p, dp


def zonal_acceleration_numpy(position, mu, reference_radius, coefficients: Mapping[int, float],
                             spin_axis=(0.0, 0.0, 1.0)):
    """Independent central + zonal acceleration for one parent-centred position.

    ``coefficients`` maps degree n to *unnormalised* J_n. The convention is
    Phi = -mu/r * (1 - sum(J_n (R/r)^n P_n(u))). The returned acceleration
    includes central point-mass gravity as well as all supplied zonal terms.
    """
    r = np.asarray(position, dtype=float)
    if r.shape != (3,):
        raise ValueError("position must have shape (3,)")
    if not np.all(np.isfinite(r)) or not np.isfinite(mu) or mu <= 0:
        raise ValueError("position and mu must be finite, and mu must be positive")
    if not np.isfinite(reference_radius) or reference_radius <= 0:
        raise ValueError("reference_radius must be finite and positive")
    radius = np.linalg.norm(r)
    if radius == 0:
        raise ValueError("position cannot be the parent centre")
    axis = np.asarray(spin_axis, dtype=float)
    if axis.shape != (3,) or not np.all(np.isfinite(axis)):
        raise ValueError("spin_axis must be a finite 3-vector")
    axis_norm = np.linalg.norm(axis)
    if axis_norm == 0:
        raise ValueError("spin_axis cannot be zero")
    axis = axis / axis_norm
    if not coefficients:
        return -mu * r / radius**3
    degrees = [int(n) for n in coefficients]
    if any(n < 2 for n in degrees):
        raise ValueError("zonal coefficient degrees must be >= 2")
    max_degree = max(degrees)
    rhat = r / radius
    u = float(np.clip(np.dot(rhat, axis), -1.0, 1.0))
    p, dp = legendre_with_derivative(u, max_degree)
    a = -mu * r / radius**3
    for n, jn in coefficients.items():
        n = int(n)
        if not np.isfinite(jn):
            raise ValueError(f"J{n} must be finite")
        factor = mu * float(jn) * reference_radius**n / radius**(n + 2)
        a = a + factor * ((n + 1)*p[n]*rhat - dp[n]*(axis - u*rhat))
    return a


def j2_acceleration_closed_form(position, mu=MU_EARTH, reference_radius=R_EARTH,
                                j2=J2_EARTH, spin_axis=(0.0, 0.0, 1.0)):
    """Closed-form vector J2 acceleration, including central point-mass term."""
    r = np.asarray(position, dtype=float)
    axis = np.asarray(spin_axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    radius = np.linalg.norm(r)
    zhat_projection = np.dot(r, axis) / radius
    central = -mu * r / radius**3
    factor = 1.5 * j2 * mu * reference_radius**2 / radius**5
    perturbation = factor * (
        (5.0*zhat_projection**2 - 1.0)*r - 2.0*zhat_projection*radius*axis
    )
    return central + perturbation


def state_to_classical_elements(position, velocity, mu=MU_EARTH):
    """Return a,e,i,RAAN,arg_periapsis,true_anomaly in SI/radians.

    For circular/equatorial degeneracies, the undefined angular elements are
    returned as NaN.  RAAN is the angle needed by the secular J2 test.
    """
    r = np.asarray(position, dtype=float)
    v = np.asarray(velocity, dtype=float)
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    if rn == 0 or hn == 0:
        raise ValueError("state has zero radius or angular momentum")
    k = np.array([0.0, 0.0, 1.0])
    nvec = np.cross(k, h)
    nn = np.linalg.norm(nvec)
    evec = np.cross(v, h)/mu - r/rn
    e = np.linalg.norm(evec)
    energy = 0.5*vn**2 - mu/rn
    a = np.inf if abs(energy) < 1e-15 else -mu/(2*energy)
    inc = np.arccos(np.clip(h[2]/hn, -1.0, 1.0))
    raan = np.arctan2(nvec[1], nvec[0]) if nn > 1e-14*hn else np.nan
    if nn > 1e-14*hn and e > 1e-12:
        argp = np.arctan2(np.dot(np.cross(nvec, evec), h)/(nn*e*hn), np.dot(nvec, evec)/(nn*e))
    else:
        argp = np.nan
    if e > 1e-12:
        if nn > 1e-14*hn:
            nu = np.arctan2(np.dot(np.cross(evec, r), h)/(e*rn*hn), np.dot(evec, r)/(e*rn))
        else:
            nu = np.arctan2(r[1], r[0])
    else:
        nu = np.nan
    return {"a_m": a, "e": e, "inclination_rad": inc,
            "raan_rad": raan, "arg_periapsis_rad": argp,
            "true_anomaly_rad": nu}


def propagate_two_body_zonal(initial_position, initial_velocity, *, mu=MU_EARTH,
                              reference_radius=R_EARTH, coefficients=None,
                              spin_axis=(0.0, 0.0, 1.0), dt=5.0,
                              duration=86_400.0, sample_interval=60.0):
    """Propagate one test particle with independent NumPy Velocity-Verlet.

    Returns sample times, positions, velocities, and classical elements. This
    is a validation integrator, not intended to replace the production JAX
    simulator. ``sample_interval`` is rounded to an integer number of steps.
    """
    if dt <= 0 or duration <= 0 or sample_interval <= 0:
        raise ValueError("dt, duration and sample_interval must be positive")
    n_steps = int(round(duration/dt))
    if not np.isclose(n_steps*dt, duration, rtol=0, atol=1e-9):
        raise ValueError("duration must be an integer multiple of dt")
    stride = max(1, int(round(sample_interval/dt)))
    coeffs = {} if coefficients is None else dict(coefficients)
    r = np.asarray(initial_position, dtype=float).copy()
    v = np.asarray(initial_velocity, dtype=float).copy()
    def acceleration(x):
        return zonal_acceleration_numpy(x, mu, reference_radius, coeffs, spin_axis)
    a = acceleration(r)
    times, positions, velocities = [0.0], [r.copy()], [v.copy()]
    for step in range(1, n_steps + 1):
        r_new = r + v*dt + 0.5*a*dt*dt
        a_new = acceleration(r_new)
        v_new = v + 0.5*(a + a_new)*dt
        r, v, a = r_new, v_new, a_new
        if step % stride == 0 or step == n_steps:
            times.append(step*dt)
            positions.append(r.copy())
            velocities.append(v.copy())
    pos = np.asarray(positions)
    vel = np.asarray(velocities)
    elements = [state_to_classical_elements(x, y, mu) for x, y in zip(pos, vel)]
    return {"time_s": np.asarray(times), "position_m": pos, "velocity_m_s": vel,
            "elements": elements}


def theoretical_j2_raan_rate(a, eccentricity, inclination, *, mu=MU_EARTH,
                             reference_radius=R_EARTH, j2=J2_EARTH):
    """First-order secular J2 nodal rate in rad/s (mean-element approximation)."""
    if a <= 0 or not 0 <= eccentricity < 1:
        raise ValueError("a must be positive and eccentricity in [0,1)")
    mean_motion = np.sqrt(mu/a**3)
    return (-1.5 * mean_motion * j2 * (reference_radius/a)**2
            * np.cos(inclination)/(1.0 - eccentricity**2)**2)


def fit_raan_drift(result):
    """Least-squares RAAN drift from a propagation result, in rad/s and deg/day."""
    times = np.asarray(result["time_s"])
    raan = np.asarray([item["raan_rad"] for item in result["elements"]])
    good = np.isfinite(raan)
    if np.count_nonzero(good) < 3:
        raise ValueError("at least three non-equatorial RAAN samples are required")
    unwrapped = np.unwrap(raan[good])
    rate, intercept = np.polyfit(times[good], unwrapped, 1)
    return {"raan_rate_rad_s": float(rate),
            "raan_rate_deg_day": float(np.rad2deg(rate)*86400.0),
            "intercept_rad": float(intercept)}


def validate_j2_orbit(*, altitude_m=600_000.0, inclination_deg=53.0,
                      eccentricity=0.001, duration_s=3*86400.0, dt_s=5.0,
                      sample_interval_s=120.0, mu=MU_EARTH,
                      reference_radius=R_EARTH, j2=J2_EARTH):
    """Run a reproducible J2 orbit experiment and compare measured RAAN drift.

    The initial orbit is placed at periapsis on the +X axis, with its orbital
    plane tilted about +X. The two-body and J2 runs use identical initial state
    and integrator settings. The returned secular-rate comparison is a
    diagnostic: short-period terms and osculating-vs-mean elements cause some
    finite-window difference from first-order secular theory.
    """
    inc = np.deg2rad(inclination_deg)
    a = reference_radius + altitude_m
    rp = a*(1.0 - eccentricity)
    vp = np.sqrt(mu*(1.0 + eccentricity)/(a*(1.0 - eccentricity)))
    r0 = np.array([rp, 0.0, 0.0])
    v_circ_plane = np.array([0.0, vp*np.cos(inc), vp*np.sin(inc)])
    common = dict(mu=mu, reference_radius=reference_radius, dt=dt_s,
                  duration=duration_s, sample_interval=sample_interval_s)
    two_body = propagate_two_body_zonal(r0, v_circ_plane, coefficients={}, **common)
    j2_run = propagate_two_body_zonal(r0, v_circ_plane,
                                      coefficients={2: j2}, **common)
    measured = fit_raan_drift(j2_run)
    theory = theoretical_j2_raan_rate(a, eccentricity, inc, mu=mu,
                                     reference_radius=reference_radius, j2=j2)
    two_body_drift = fit_raan_drift(two_body)
    return {
        "initial_position_m": r0,
        "initial_velocity_m_s": v_circ_plane,
        "semi_major_axis_m": a,
        "eccentricity": eccentricity,
        "inclination_deg": inclination_deg,
        "two_body": two_body,
        "j2": j2_run,
        "measured_j2_raan_rate": measured,
        "measured_two_body_raan_rate": two_body_drift,
        "theoretical_j2_raan_rate_rad_s": float(theory),
        "theoretical_j2_raan_rate_deg_day": float(np.rad2deg(theory)*86400.0),
        "relative_rate_error": float((measured["raan_rate_rad_s"] - theory)/theory),
    }


def compare_jax_kernel(position, *, mu=MU_EARTH, reference_radius=R_EARTH,
                       coefficients=None, spin_axis=(0.0, 0.0, 1.0)):
    """Compare production JAX zonal kernel with independent NumPy reference.

    Returns the two accelerations and absolute/relative error. JAX is imported
    lazily so the independent reference functions remain usable without JAX.
    """
    import jax.numpy as jnp
    from .gravity import accel_zonal_harmonics
    coefficients = {} if coefficients is None else dict(coefficients)
    degrees = max(coefficients, default=1)
    coeff_array = np.zeros(max(0, degrees - 1), dtype=float)
    for degree, value in coefficients.items():
        coeff_array[int(degree) - 2] = value
    axis = np.asarray(spin_axis, dtype=float)
    axis /= np.linalg.norm(axis)
    r = np.asarray([[0.0, 0.0, 0.0], np.asarray(position, dtype=float)])
    params = {
        "satellite_indices": jnp.asarray([1], dtype=jnp.int32),
        "satellite_parent": jnp.asarray([0], dtype=jnp.int32),
        "planet_indices": jnp.asarray([0], dtype=jnp.int32),
        "planet_R": jnp.asarray([reference_radius]),
        "planet_MU": jnp.asarray([mu]),
        "planet_Jn": jnp.asarray([coeff_array]),
        "planet_Jn_axis": jnp.asarray([axis]),
    }
    actual = np.asarray(accel_zonal_harmonics(jnp.asarray(r), params)[1])
    expected = zonal_acceleration_numpy(position, mu, reference_radius,
                                        coefficients, axis) + mu*np.asarray(position)/np.linalg.norm(position)**3
    # The JAX function returns only the zonal perturbation; the reference
    # helper above includes central gravity, so remove central gravity here.
    absolute = float(np.linalg.norm(actual - expected))
    scale = max(float(np.linalg.norm(expected)), np.finfo(float).tiny)
    return {"jax_zonal_acceleration_m_s2": actual,
            "numpy_zonal_acceleration_m_s2": expected,
            "absolute_error_m_s2": absolute,
            "relative_error": absolute/scale}
