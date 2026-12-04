lic_ = """
   Copyright 2026 Richard Tjörnhammar

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""
import jax
jax.config.update("jax_enable_x64", True)
from functools import partial
import jax.numpy as jnp
xp=jnp
bUseJax = True


def _gravity_parameter(params, name):
    """Read a gravity parameter from either a dict or a NamedTuple.

    The simulator has historically exposed both parameter containers.  This
    small adapter keeps the public ``accel``/``jaxcel`` entry points compatible.
    """
    if isinstance(params, dict):
        return params[name]
    return getattr(params, name)


@jax.jit
def accel_zonal_harmonics(r, params):
    """Return the parent-centred zonal-harmonic acceleration on satellites.

    Coefficient convention (important): ``planet_Jn[:, n-2]`` contains the
    *unnormalised* J_n in

        Phi = -mu/r * [1 - sum_n J_n (R/r)^n P_n(u)],

    where u = dot(r_hat, k), P_n is the ordinary (not normalised) Legendre
    polynomial, R is the reference/equatorial radius, and mu is the parent's
    gravitational parameter in m^3/s^2.  Do not pass fully-normalised Cbar_n0
    coefficients directly; convert them to this convention first.

    ``planet_Jn_axis`` gives the unit symmetry axis k in the simulation's
    inertial Cartesian frame.  The axis is fixed during a run: body rotation,
    attitude evolution and spin-axis precession are not modelled here.

    This is currently a one-way perturbation applied to the satellite only;
    the parent receives no equal-and-opposite multipole reaction acceleration.
    That is appropriate for lightweight artificial satellites around a massive
    parent, but is not a momentum-conserving extended-body N-body model.

    The Legendre polynomials and their derivatives are evaluated together by
    recurrence.  This avoids spherical-coordinate singularities and avoids the
    derivative formula containing division by (1-u**2), which is ill-conditioned
    on the symmetry axis.  Missing degrees are zero-padded by build_params.
    """
    satellite_indices = _gravity_parameter(params, "satellite_indices")
    if satellite_indices.size == 0:
        return jnp.zeros_like(r)

    satellite_parent = _gravity_parameter(params, "satellite_parent")
    planet_indices = _gravity_parameter(params, "planet_indices")
    planet_R = _gravity_parameter(params, "planet_R")
    planet_MU = _gravity_parameter(params, "planet_MU")

    # Backwards compatibility for callers constructing old parameter objects
    # manually: old planet_J2 means J2 only, with the historical +Z axis.
    try:
        planet_Jn = _gravity_parameter(params, "planet_Jn")
        planet_axis = _gravity_parameter(params, "planet_Jn_axis")
    except (AttributeError, KeyError):
        planet_Jn = None
        planet_axis = None
    if planet_Jn is None or planet_axis is None:
        planet_J2 = _gravity_parameter(params, "planet_J2")
        planet_Jn = planet_J2[:, None]
        planet_axis = jnp.broadcast_to(
            jnp.asarray([0.0, 0.0, 1.0], dtype=r.dtype),
            (planet_J2.shape[0], 3),
        )

    parent_r = r[planet_indices][satellite_parent]
    rel = r[satellite_indices] - parent_r
    r2 = jnp.sum(rel * rel, axis=1)
    valid = r2 > 0.0
    radius = jnp.sqrt(jnp.where(valid, r2, 1.0))
    r_hat = rel / radius[:, None]

    axis = planet_axis[satellite_parent]
    axis_norm = jnp.linalg.norm(axis, axis=1)
    axis = axis / jnp.maximum(axis_norm[:, None], jnp.finfo(r.dtype).tiny)
    u = jnp.sum(r_hat * axis, axis=1)
    u = jnp.clip(u, -1.0, 1.0)

    coeff = planet_Jn[satellite_parent]
    R = planet_R[satellite_parent]
    mu = planet_MU[satellite_parent]
    acceleration = jnp.zeros_like(rel)

    # P_0, P_1 and their derivatives with respect to u.
    p_nm2 = jnp.ones_like(u)
    dp_nm2 = jnp.zeros_like(u)
    p_nm1 = u
    dp_nm1 = jnp.ones_like(u)

    # Shape is static at trace time; unrolling this short loop gives JAX a
    # compact, predictable kernel for the configured maximum harmonic degree.
    max_degree = planet_Jn.shape[1] + 1
    for degree in range(2, max_degree + 1):
        p_n = ((2 * degree - 1) * u * p_nm1 - (degree - 1) * p_nm2) / degree
        dp_n = ((2 * degree - 1) * (p_nm1 + u * dp_nm1) - (degree - 1) * dp_nm2) / degree

        Jn = coeff[:, degree - 2]
        radial_factor = mu * Jn * (R ** degree) / (radius ** (degree + 2))
        contribution = radial_factor[:, None] * (
            (degree + 1) * p_n[:, None] * r_hat
            - dp_n[:, None] * (axis - u[:, None] * r_hat)
        )
        acceleration = acceleration + contribution
        p_nm2, p_nm1 = p_nm1, p_n
        dp_nm2, dp_nm1 = dp_nm1, dp_n

    acceleration = jnp.where(valid[:, None], acceleration, 0.0)
    return jnp.zeros_like(r).at[satellite_indices].add(acceleration)

@jax.jit
def jaxcel(r, m, params):

    G = params.G

    idx_massive = params.idx_massive
    idx_light   = params.idx_light

    a = jnp.zeros_like(r)

    # -------------------------
    # Massive ↔ Massive
    # -------------------------

    rM = r[idx_massive]
    mM = m[idx_massive]

    def body_i(ri):

        dr = ri - rM
        r2 = jnp.sum(dr * dr, axis=1)

        inv_r3 = jnp.where(r2 > 0, r2**(-1.5), 0.0)

        return -G * jnp.sum(mM[:, None] * dr * inv_r3[:, None], axis=0)

    aM = jax.vmap(body_i)(rM)

    a = a.at[idx_massive].set(aM)

    # -------------------------
    # Light due to Massive
    # -------------------------

    rL = r[idx_light]

    dr = rL[:, None, :] - rM[None, :, :]
    r2 = jnp.sum(dr * dr, axis=2)

    inv_r3 = jnp.where(r2 > 0.0, r2**(-1.5), 0.0)

    aL = -G * jnp.sum(
        mM[None, :, None] * dr * inv_r3[:, :, None],
        axis=1
    )

    a = a.at[idx_light].set(aL)

    # General zonal gravity (J2 is degree 2; higher degrees are optional).
    a = a + accel_zonal_harmonics(r, params)
    # Keep the older NN integrator path consistent with accel_total.
    try:
        srp_parameters = params.srp_area_to_mass
    except AttributeError:
        srp_parameters = None
    if srp_parameters is not None:
        a = a + accel_solar_radiation_pressure(r, params)

    return a


@jax.jit
def accel(r, m, params):

    G = params["G"]

    idx_massive = params["idx_massive"]
    idx_light   = params["idx_light"]

    a = jnp.zeros_like(r)

    # -------------------------
    # Massive ↔ Massive
    # -------------------------

    rM = r[idx_massive]
    mM = m[idx_massive]

    def body_i(ri):

        dr = ri - rM
        r2 = jnp.sum(dr * dr, axis=1)

        inv_r3 = jnp.where(r2 > 0, r2**(-1.5), 0.0)

        return -G * jnp.sum(mM[:, None] * dr * inv_r3[:, None], axis=0)

    aM = jax.vmap(body_i)(rM)

    a = a.at[idx_massive].set(aM)

    # -------------------------
    # Light due to Massive
    # -------------------------

    rL = r[idx_light]

    dr = rL[:, None, :] - rM[None, :, :]
    r2 = jnp.sum(dr * dr, axis=2)

    inv_r3 = jnp.where(r2 > 0.0, r2**(-1.5), 0.0)

    aL = -G * jnp.sum(
        mM[None, :, None] * dr * inv_r3[:, :, None],
        axis=1
    )

    a = a.at[idx_light].set(aL)

    # General zonal gravity (J2 is degree 2; higher degrees are optional).
    a = a + accel_zonal_harmonics(r, params)
    if "srp_area_to_mass" in params and params["srp_area_to_mass"] is not None:
        a = a + accel_solar_radiation_pressure(r, params)

    return a



from functools import partial
from .special import CELL_OFFSETS, hash3, build_hash_grid

@partial(jax.jit, static_argnames=["config"])
def accel_hashgrid(r, m, config):

    N = r.shape[0]

    grid, cell = build_hash_grid(r, config) # HERE

    num_cells = grid.shape[0]

    # --------------------------------
    # For each particle: compute neighbor cells
    # --------------------------------
    neighbor_cells = cell[:, None, :] + CELL_OFFSETS[None, :, :]   # (N, 27, 3)

    neighbor_hash = hash3(neighbor_cells.reshape(-1, 3))
    neighbor_hash = jnp.mod(neighbor_hash, num_cells)
    neighbor_hash = neighbor_hash.reshape(N, 27)

    # --------------------------------
    # Gather candidates
    # --------------------------------
    candidates = grid[neighbor_hash]   # (N, 27, capacity)

    # Flatten candidates
    candidates = candidates.reshape(N, -1)  # (N, 27*capacity)

    # Mask invalid
    valid = candidates >= 0

    idx = jnp.where(valid, candidates, 0)

    rj = r[idx]          # (N, K, 3)
    mj = m[idx]          # (N, K)

    ri = r[:, None, :]   # (N, 1, 3)

    # --------------------------------
    # Compute interactions
    # --------------------------------
    dr = ri - rj
    d2 = jnp.sum(dr * dr, axis=-1) + 1e-9

    within_cutoff = d2 < config.cutoff**2
    mask = valid & within_cutoff

    inv_r3 = jnp.where(mask, 1.0 / (d2 * jnp.sqrt(d2)), 0.0)

    acc = -jnp.sum(
        (mj * inv_r3)[..., None] * dr,
        axis=1
    )

    return acc

@jax.jit
def accel_solar_radiation_pressure(r, params):
    """Cannonball SRP on configured satellites, optionally with cylindrical shadow.

    ``srp_area_to_mass`` and ``srp_Cr`` are satellite-order arrays, aligned
    with ``satellite_indices``. The acceleration points away from the Sun.
    Shadowing uses each satellite's configured parent radius and ignores
    penumbra, atmospheric refraction and spacecraft attitude.
    """
    satellite_indices = params.satellite_indices
    if satellite_indices.size == 0:
        return jnp.zeros_like(r)

    sun_index = jnp.maximum(params.srp_sun_index, 0)
    sun_position = r[sun_index]
    sat_position = r[satellite_indices]
    sun_to_sat = sat_position - sun_position[None, :]
    distance2 = jnp.sum(sun_to_sat * sun_to_sat, axis=1)
    tiny = jnp.finfo(r.dtype).tiny
    distance = jnp.sqrt(jnp.maximum(distance2, tiny))
    away_from_sun = sun_to_sat / distance[:, None]

    # Solar radiation pressure at 1 AU, N/m^2. Divide force per unit area
    # by spacecraft mass through the supplied effective A/m ratio.
    p0 = jnp.asarray(4.560e-6, dtype=r.dtype)
    au = jnp.asarray(149597870700.0, dtype=r.dtype)
    magnitude = (p0 * params.srp_Cr * params.srp_area_to_mass
                 * (au / distance) ** 2)

    # 0 = no shadow; 1 = cylindrical umbra. The shadow axis is the
    # parent-to-Sun direction, and the cylinder radius is the parent's R.
    parent_positions = r[params.planet_indices][params.satellite_parent]
    sat_from_parent = sat_position - parent_positions
    parent_to_sun = sun_position[None, :] - parent_positions
    parent_sun_distance = jnp.linalg.norm(parent_to_sun, axis=1)
    parent_to_sun_hat = parent_to_sun / jnp.maximum(parent_sun_distance[:, None], tiny)
    axial = jnp.sum(sat_from_parent * parent_to_sun_hat, axis=1)
    perpendicular = sat_from_parent - axial[:, None] * parent_to_sun_hat
    perpendicular_distance = jnp.linalg.norm(perpendicular, axis=1)
    parent_radius = params.planet_R[params.satellite_parent]
    in_umbra = (axial < 0.0) & (perpendicular_distance < parent_radius)
    shadow_enabled = params.srp_shadow_model == 1
    illumination = jnp.where(shadow_enabled & in_umbra, 0.0, 1.0)

    enabled = (params.srp_sun_index >= 0) & (distance2 > 0.0)
    magnitude = jnp.where(enabled, magnitude * illumination, 0.0)
    sat_acceleration = magnitude[:, None] * away_from_sun
    return jnp.zeros_like(r).at[satellite_indices].add(sat_acceleration)


@partial(jax.jit, static_argnames=["config"])
def accel_total(r, m, params, config):

    a = jnp.zeros_like(r)

    # -------------------------
    # Massive ↔ Massive
    # -------------------------
    a = a + accel_massive(r, m, params)

    # -------------------------
    # Light due to Massive
    # -------------------------
    a = a + accel_light_massive(r, m, params)

    # -------------------------
    # Satellite local interactions (JAX-safe)
    # -------------------------
    def sat_branch(a):
        a_local = accel_hashgrid(
            r[params.satellite_indices],
            m[params.satellite_indices],
            config
        )
        return a.at[params.satellite_indices].add(a_local)

    # ``config`` is static for this jitted function.  A Python guard avoids
    # tracing accel_hashgrid with an empty satellite index array in ordinary
    # planet-only simulations (the old lax.cond traced that invalid branch).
    if config.has_satellites and config.use_collisions:
        a = sat_branch(a)

    # -------------------------
    # General zonal-harmonic perturbation (J2 through configured Jmax).
    a = a + accel_zonal_harmonics(r, params)

    # Optional non-gravitational cannonball solar-radiation pressure.
    # The zero-filled default arrays make the feature inert unless configured.
    if params.srp_area_to_mass is not None:
        a = a + accel_solar_radiation_pressure(r, params)

    return a



@jax.jit
def accel_massive(r, m, params):

    G = params.G
    idx = params.idx_massive

    rM = r[idx]
    mM = m[idx]

    def body_i(ri):
        dr = ri - rM
        r2 = jnp.sum(dr * dr, axis=1)
        inv_r3 = jnp.where(r2 > 0, r2**(-1.5), 0.0)
        return -G * jnp.sum(mM[:, None] * dr * inv_r3[:, None], axis=0)

    aM = jax.vmap(body_i)(rM)

    a = jnp.zeros_like(r)
    return a.at[idx].set(aM)


@jax.jit
def accel_light_massive(r, m, params):

    G = params.G

    idxL = params.idx_light
    idxM = params.idx_massive

    rL = r[idxL]
    rM = r[idxM]
    mM = m[idxM]

    dr = rL[:, None, :] - rM[None, :, :]
    r2 = jnp.sum(dr * dr, axis=2)

    inv_r3 = jnp.where(r2 > 0.0, r2**(-1.5), 0.0)

    aL = -G * jnp.sum(
        mM[None, :, None] * dr * inv_r3[:, :, None],
        axis=1
    )

    a = jnp.zeros_like(r)
    return a.at[idxL].set(aL)


@partial(jax.jit, static_argnames=["config"])
def accel_satellite_local(r_sat, m_sat, config):

    # reuse the hashgrid kernel
    return accel_hashgrid(r_sat, m_sat, config)


@jax.jit
def accel_J2(r, params):
    """Backward-compatible name; now evaluates all configured zonal degrees."""
    return accel_zonal_harmonics(r, params)
