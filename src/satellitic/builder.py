"""Resolve user definitions and construct a Satellitic initial system.

This module is deliberately outside the JAX propagation core.  It resolves
standard definitions plus user overrides, creates the initial phase state,
and attaches existing dictionary- or TLE-based satellite populations.

Units: SI (m, m/s, kg, s), except the legacy constellation tuples, whose
altitudes are interpreted by DictSatellites in km.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping
import math
import re

import numpy as np


@dataclass
class BuiltSimulation:
    """Resolved definitions and the constructed legacy-compatible Starsystem."""
    run_system: Any
    universe_constants: dict[str, Any]
    celestial_constants: dict[str, dict[str, Any]]
    system_topology: dict[str, dict[str, Any]]
    initial_conditions: dict[str, dict[str, Any]]
    satellite_topology: Any
    legacy_system_constants: dict[str, Any]
    override_report: dict[str, list[str]]


def _recursive_merge(base: Mapping, override: Mapping | None) -> dict:
    """Return a deep, non-mutating recursive merge of mappings."""
    out = deepcopy(dict(base))
    if override is None:
        return out
    if not isinstance(override, Mapping):
        raise TypeError("Overrides must be mappings")
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _recursive_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _as_vector(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return arr


def _body_type(value: Any, celestial_types: Mapping[str, int]) -> int:
    if isinstance(value, str):
        aliases = {"satellite": "Satellit", "satellites": "Satellit"}
        wanted = aliases.get(value.lower(), value)
        lookup = {name.lower(): name for name in celestial_types}
        key = lookup.get(str(wanted).lower())
        if key is None:
            raise ValueError(f"Unknown celestial body type: {value!r}")
        return int(celestial_types[key])
    if isinstance(value, (int, np.integer)) and int(value) in set(celestial_types.values()):
        return int(value)
    raise ValueError(f"Invalid celestial body type: {value!r}")


def _normalise_topology(topology: Mapping, celestial_types: Mapping[str, int]) -> tuple[dict, dict]:
    """Accept current five-field legacy records or named topology records."""
    if not isinstance(topology, Mapping) or not topology:
        raise ValueError("system_topology must be a non-empty mapping")

    descriptors: dict[str, dict[str, Any]] = {}
    legacy_state: dict[str, dict[str, Any]] = {}
    for name, record in topology.items():
        name = str(name)
        if isinstance(record, (list, tuple)):
            if len(record) != 5:
                raise ValueError(
                    f"Legacy topology entry {name!r} must contain "
                    "[distance_or_position, velocity_or_None, mass, radius, type]"
                )
            position, velocity, mass, radius, type_id = record
            if np.isscalar(position):
                position = [float(position), 0.0, 0.0]
            else:
                position = _as_vector(position, f"{name}.position")
            if velocity is None:
                velocity_vec = None
            elif np.isscalar(velocity):
                # Preserve the established legacy convention: scalar speed is +Y.
                velocity_vec = np.array([0.0, float(velocity), 0.0])
            else:
                velocity_vec = _as_vector(velocity, f"{name}.velocity")
            descriptors[name] = {
                "type": _body_type(type_id, celestial_types),
                "parent": None,
            }
            legacy_state[name] = {
                "position_m": np.asarray(position, dtype=float).tolist(),
                "velocity_m_s": None if velocity_vec is None else velocity_vec.tolist(),
                "mass_kg": float(mass),
                "radius_m": float(radius),
            }
        elif isinstance(record, Mapping):
            if "type" not in record:
                raise ValueError(f"Topology descriptor for {name!r} requires 'type'")
            descriptors[name] = {
                "type": _body_type(record["type"], celestial_types),
                "parent": record.get("parent"),
                "j2_source": record.get("j2_source"),
            }
        else:
            raise TypeError(f"Unsupported topology record for {name!r}")

    # Infer only the old, conventional hierarchy where no explicit parent exists.
    star_names = [n for n, d in descriptors.items() if d["type"] == celestial_types["Star"]]
    for name, desc in descriptors.items():
        if desc["parent"] is not None or desc["type"] == celestial_types["Star"]:
            continue
        if desc["type"] == celestial_types["Planet"] and len(star_names) == 1:
            desc["parent"] = star_names[0]
        elif desc["type"] == celestial_types["Moon"]:
            # Legacy naming convention, e.g. EarthMoon. Explicit parent is preferred.
            candidates = [p for p, pd in descriptors.items()
                          if pd["type"] == celestial_types["Planet"] and p in name]
            if len(candidates) == 1:
                desc["parent"] = candidates[0]
    return descriptors, legacy_state


def _validate_topology_graph(descriptors: Mapping[str, dict]) -> None:
    """Validate parent and J2-source references, including cycles."""
    for name, desc in descriptors.items():
        for field in ("parent", "j2_source"):
            ref = desc.get(field)
            if ref is not None and ref not in descriptors:
                raise ValueError(f"{field} {ref!r} for {name!r} is absent from system_topology")
            if ref == name:
                raise ValueError(f"{name!r} cannot be its own {field}")

    state: dict[str, int] = {}
    def visit(name: str) -> None:
        mark = state.get(name, 0)
        if mark == 1:
            raise ValueError(f"Cycle detected in parent topology at {name!r}")
        if mark == 2:
            return
        state[name] = 1
        parent = descriptors[name].get("parent")
        if parent is not None:
            visit(parent)
        state[name] = 2
    for name in descriptors:
        visit(name)


def _resolve_body_constants(
    descriptors: Mapping[str, dict], legacy_state: Mapping[str, dict],
    supplied: Mapping[str, Mapping] | None, G: float,
) -> dict[str, dict]:
    supplied = supplied or {}
    unknown = set(supplied) - set(descriptors)
    if unknown:
        raise ValueError(f"celestial_constants contains bodies absent from topology: {sorted(unknown)}")

    resolved: dict[str, dict] = {}
    for name in descriptors:
        props = {}
        if name in legacy_state:
            props.update({k: legacy_state[name][k] for k in ("mass_kg", "radius_m")})
        props.update(deepcopy(dict(supplied.get(name, {}))))

        mass = props.get("mass_kg")
        mu = props.get("mu_m3_s2")
        if mass is None and mu is not None:
            mass = float(mu) / G
            props["mass_kg"] = mass
        if mass is None:
            raise ValueError(f"Body {name!r} requires mass_kg or mu_m3_s2")
        mass = float(mass)
        if not math.isfinite(mass) or mass < 0:
            raise ValueError(f"{name}.mass_kg must be finite and non-negative")
        props["mass_kg"] = mass

        if "radius_m" not in props:
            raise ValueError(f"Body {name!r} requires radius_m")
        radius = float(props["radius_m"])
        if not math.isfinite(radius) or radius < 0:
            raise ValueError(f"{name}.radius_m must be finite and non-negative")
        props["radius_m"] = radius

        if mu is None:
            props["mu_m3_s2"] = G * mass
        else:
            mu = float(mu)
            if not math.isfinite(mu) or mu < 0:
                raise ValueError(f"{name}.mu_m3_s2 must be finite and non-negative")
            expected = G * mass
            if mass > 0 and not math.isclose(mu, expected, rel_tol=5e-3, abs_tol=0.0):
                raise ValueError(
                    f"Inconsistent mass and mu for {name}: mu={mu:g}, G*mass={expected:g}. "
                    "Supply consistent values or omit mu_m3_s2 to derive it."
                )
            props["mu_m3_s2"] = mu

        # Gravity-field convention:
        # ``zonal_harmonics`` maps integer degree n to the *unnormalised*
        # zonal coefficient J_n used in
        #   Phi = -mu/r * (1 - sum_n J_n (R/r)^n P_n(sin(latitude))).
        # These are not fully-normalised Cbar_n0 coefficients.  The reference
        # radius is the body's equatorial/reference radius in ``radius_m``.
        # ``J2`` remains a backwards-compatible alias for coefficient n=2.
        raw_zonal = props.get("zonal_harmonics")
        if raw_zonal is None:
            raw_zonal = {2: props.get("J2", 0.0)}
        if not isinstance(raw_zonal, Mapping):
            raise TypeError(f"{name}.zonal_harmonics must be a mapping of degree to J_n")
        zonal = {}
        for degree_raw, coefficient_raw in raw_zonal.items():
            try:
                degree = int(degree_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid zonal degree {degree_raw!r} for {name}") from exc
            if str(degree) != str(degree_raw) and not isinstance(degree_raw, int):
                raise ValueError(f"Zonal degree keys must be integers (got {degree_raw!r})")
            if degree < 2:
                raise ValueError(f"{name}.zonal_harmonics only accepts degrees n >= 2")
            coefficient = float(coefficient_raw)
            if not math.isfinite(coefficient):
                raise ValueError(f"{name}.J{degree} must be finite")
            zonal[degree] = coefficient
        if "J2" in props and 2 in zonal:
            alias = float(props["J2"])
            if not math.isclose(alias, zonal[2], rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(
                    f"Conflicting {name}.J2 and {name}.zonal_harmonics[2]; "
                    "use one consistent value"
                )
        props["zonal_harmonics"] = dict(sorted(zonal.items()))
        props["J2"] = float(zonal.get(2, 0.0))

        # The body rotation pole and zonal-gravity symmetry axis are separate
        # physical concepts.  The latter defaults to the former, but can be
        # overridden for non-hydrostatic / independently fitted gravity fields.
        # Both are fixed vectors in the simulation inertial Cartesian frame
        # during this integration (attitude evolution is not yet propagated).
        if "spin_axis" in props:
            spin_axis = _as_vector(props["spin_axis"], f"{name}.spin_axis")
            spin_axis_source = props.get("spin_axis_source", "explicit_vector")
        elif "pole_ra_deg_j2000" in props and "pole_dec_deg_j2000" in props:
            ra = math.radians(float(props["pole_ra_deg_j2000"]))
            dec = math.radians(float(props["pole_dec_deg_j2000"]))
            spin_axis = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
            spin_axis_source = "pole_ra_dec_j2000"
        else:
            spin_axis = np.array([0.0, 0.0, 1.0])
            spin_axis_source = "legacy_default_z"
        spin_norm = float(np.linalg.norm(spin_axis))
        if spin_norm <= 0.0:
            raise ValueError(f"{name}.spin_axis must be non-zero")
        props["spin_axis"] = (spin_axis / spin_norm).tolist()
        props["spin_axis_source"] = str(spin_axis_source)

        gravity_axis_is_explicit = "gravity_axis" in props
        gravity_axis = _as_vector(props.get("gravity_axis", props["spin_axis"]), f"{name}.gravity_axis")
        gravity_norm = float(np.linalg.norm(gravity_axis))
        if gravity_norm <= 0.0:
            raise ValueError(f"{name}.gravity_axis must be non-zero")
        props["gravity_axis"] = (gravity_axis / gravity_norm).tolist()
        props["gravity_axis_source"] = str(
            props.get("gravity_axis_source", "explicit_vector" if gravity_axis_is_explicit else "spin_axis")
        )
        resolved[name] = props
    return resolved


def _resolve_initial_conditions(
    descriptors: Mapping[str, dict], legacy_state: Mapping[str, dict],
    constants: Mapping[str, dict], overrides: Mapping[str, Mapping] | None,
    G: float, initial_velocity_mode: str = "legacy",
) -> dict[str, dict]:
    overrides = overrides or {}
    unknown = set(overrides) - set(descriptors)
    if unknown:
        raise ValueError(f"initial_conditions contains bodies absent from topology: {sorted(unknown)}")

    state: dict[str, dict] = {}
    for name in descriptors:
        base = deepcopy(legacy_state.get(name, {}))
        base.update(deepcopy(dict(overrides.get(name, {}))))
        if "position_m" not in base:
            raise ValueError(f"Body {name!r} requires initial position_m")
        base["position_m"] = _as_vector(base["position_m"], f"{name}.position_m").tolist()
        if base.get("velocity_m_s") is not None:
            base["velocity_m_s"] = _as_vector(base["velocity_m_s"], f"{name}.velocity_m_s").tolist()
        state[name] = base

    if initial_velocity_mode not in {"legacy", "parent_tangent"}:
        raise ValueError(
            "initial_velocity_mode must be 'legacy' or 'parent_tangent'"
        )

    # Preserve the historical all-or-nothing fallback for untouched legacy
    # presets. Explicit user velocity overrides are authoritative: do not
    # silently replace them merely because another body's velocity is absent.
    explicit_velocity_override = any(
        isinstance(overrides.get(name), Mapping)
        and overrides[name].get("velocity_m_s") is not None
        for name in descriptors
    )
    regenerate_all = (
        initial_velocity_mode == "legacy"
        and not explicit_velocity_override
        and any(item.get("velocity_m_s") is None for item in state.values())
    )
    visiting: set[str] = set()

    def velocity_for(name: str) -> np.ndarray:
        current = state[name].get("velocity_m_s")
        if current is not None and not regenerate_all:
            return np.asarray(current, dtype=float)
        if name in visiting:
            raise ValueError(f"Cycle in parent topology involving {name!r}")
        visiting.add(name)
        desc = descriptors[name]
        parent = desc.get("parent")
        if parent is None:
            # Root bodies (normally the star) default to zero velocity.
            vel = np.zeros(3)
        else:
            if parent not in descriptors:
                raise ValueError(f"Unknown parent {parent!r} for body {name!r}")
            vp = velocity_for(parent)
            rp = np.asarray(state[parent]["position_m"], dtype=float)
            r = np.asarray(state[name]["position_m"], dtype=float) - rp
            distance = float(np.linalg.norm(r))
            if distance <= 0 or not math.isfinite(distance):
                raise ValueError(f"Cannot generate orbit for {name!r}: zero parent-relative distance")
            parent_mass = constants[parent]["mass_kg"]

            if initial_velocity_mode == "legacy":
                # Exact historical convention: all guessed orbital velocities
                # point along +Y, and use the parent's mass only (not the
                # two-body sum). The original Solar System input represented
                # orbital radii along +X, so this reproduces its default guess.
                speed = math.sqrt(G * parent_mass / distance)
                vel = vp + np.array([0.0, speed, 0.0])
            else:
                # Alternative geometric approximation: local prograde tangent
                # about the supplied orbital pole, using the two-body mu.
                mu = G * (constants[name]["mass_kg"] + parent_mass)
                normal = _as_vector(state[name].get("orbital_pole", [0, 0, 1]), f"{name}.orbital_pole")
                normal_norm = np.linalg.norm(normal)
                if normal_norm == 0:
                    raise ValueError(f"{name}.orbital_pole cannot be zero")
                normal /= normal_norm
                radial = r / distance
                tangent = np.cross(normal, radial)
                tangent_norm = np.linalg.norm(tangent)
                if tangent_norm < 1e-14:
                    raise ValueError(f"{name}.orbital_pole is parallel to its radial vector")
                tangent /= tangent_norm
                vel = vp + math.sqrt(mu / distance) * tangent
        visiting.remove(name)
        state[name]["velocity_m_s"] = vel.tolist()
        return vel

    for body_name in descriptors:
        velocity_for(body_name)

    # The historical Starsystem.guess_initial_velocities() performed a
    # barycentric velocity correction on the celestial bodies at this point,
    # before any satellite populations were attached. Satellites subsequently
    # inherited these corrected parent velocities. The main simulator then
    # performed a second barycentric correction after adding all satellites.
    # These two stages are NOT generally equivalent to one correction on the
    # raw celestial + satellite velocities, because the satellites inherit the
    # first correction. Preserve this sequence only for the legacy all-or-nothing
    # fallback; explicit velocity overrides are left untouched here.
    if regenerate_all:
        masses = np.asarray(
            [constants[name]["mass_kg"] for name in descriptors],
            dtype=np.float64,
        )
        velocities = np.asarray(
            [state[name]["velocity_m_s"] for name in descriptors],
            dtype=np.float64,
        )
        total_mass = float(np.sum(masses))
        if total_mass <= 0.0:
            raise ValueError(
                "Cannot apply legacy celestial barycentric correction: "
                "total celestial mass is zero"
            )
        celestial_v_cm = np.sum(masses[:, None] * velocities, axis=0) / total_mass
        velocities -= celestial_v_cm
        for index, name in enumerate(descriptors):
            state[name]["velocity_m_s"] = velocities[index].tolist()

    return state


def _count_dict_satellites(data_dict: Mapping) -> dict[str, int]:
    """Return the number of generated satellites in each constellation group.

    DictSatellites expects a mapping such as ``{"A": [(h, planes, sats, inc, raan), ...]}``.
    Each shell contributes ``n_planes * sats_per_plane`` particles.
    """
    counts: dict[str, int] = {}
    for constellation_name, shells in data_dict.items():
        count = 0
        for shell_index, shell in enumerate(shells):
            if len(shell) != 5:
                raise ValueError(
                    f"Constellation {constellation_name!r}, shell {shell_index}: "
                    "expected (height_km, n_planes, sats_per_plane, inclination_deg, raan0_deg)"
                )
            n_planes = int(shell[1])
            sats_per_plane = int(shell[2])
            if n_planes < 1 or sats_per_plane < 1:
                raise ValueError(
                    f"Constellation {constellation_name!r}, shell {shell_index}: "
                    "n_planes and sats_per_plane must be positive"
                )
            count += n_planes * sats_per_plane
        counts[str(constellation_name)] = count
    return counts


def _legacy_constants(universe: Mapping, body_constants: Mapping[str, Mapping],
                      old_flat: Mapping | None) -> dict:
    """Create the callable dictionary expected by the existing InteractionLedger."""
    flat = deepcopy(dict(universe))
    if old_flat:
        # Preserve non-G legacy entries; G is governed by universe_constants.
        flat.update({k: deepcopy(v) for k, v in old_flat.items() if k != "G"})
    flat["G"] = float(universe["G"])
    for name, props in body_constants.items():
        # Preserve the historical scalar key while exposing the complete
        # unnormalised J_n set and its fixed inertial-frame symmetry axis.
        flat[f"{name}-J2"] = props.get("J2", 0.0)
        flat[f"{name}-zonal_harmonics"] = deepcopy(props.get("zonal_harmonics", {2: props.get("J2", 0.0)}))
        flat[f"{name}-spin_axis"] = list(props.get("spin_axis", [0.0, 0.0, 1.0]))
        flat[f"{name}-gravity_axis"] = list(props.get("gravity_axis", props.get("spin_axis", [0.0, 0.0, 1.0])))
        flat[f"{name}-R"] = props["radius_m"]
        flat[f"{name}-MU"] = props["mu_m3_s2"]
    return flat


def build_simulation(
    *, system_topology=None, system_constants=None,
    universe_constants=None, celestial_constants=None,
    initial_conditions=None, satellite_topology=None,
    satellite_epoch=None,
    initial_velocity_mode="legacy",
) -> BuiltSimulation:
    """Resolve standard definitions plus overrides and construct a Starsystem.

    ``system_topology`` accepts either the existing five-field body records or
    descriptors such as ``{"Earth": {"type": "Planet", "parent": "Sun"}}``.
    For descriptor topology, each body needs celestial mass/radius and an
    initial position. Missing velocities use ``initial_velocity_mode``:
    ``legacy`` reproduces the original +Y, parent-mass-only guess and its
    all-or-nothing fallback; ``parent_tangent`` uses a geometric tangent and
    the two-body gravitational parameter.

    ``celestial_constants`` may provide ``zonal_harmonics`` (unnormalised
    J_n coefficients keyed by degree) and ``spin_axis`` (a fixed unit vector
    in the simulation inertial frame). The legacy scalar ``J2`` is supported.

    ``satellite_topology`` intentionally retains the current API:
    ``{parent_name: constellation_dict_or_tle_filename}``.
    """
    from . import constants as c
    from .constants import Starsystem, TLESatellites, DictSatellites

    default_universe = deepcopy(c.universal_constants)
    # The legacy flat constants dictionary historically carried G as well.
    # Honour that value unless the new universe_constants explicitly overrides it.
    if system_constants is not None and "G" in system_constants:
        default_universe["G"] = system_constants["G"]
    resolved_universe = _recursive_merge(default_universe, universe_constants)
    if "G" not in resolved_universe or not math.isfinite(float(resolved_universe["G"])) or float(resolved_universe["G"]) <= 0:
        raise ValueError("universe_constants['G'] must be positive and finite")
    resolved_universe["G"] = float(resolved_universe["G"])

    # Legacy constants remain an adapter for existing scripts.  Only explicit
    # nested celestial_constants override body properties in the new interface.
    old_flat = _recursive_merge(c.constants_solar_system, system_constants)
    topology_input = c.solarsystem if system_topology is None else system_topology
    descriptors, legacy_state = _normalise_topology(topology_input, c.celestial_types)
    _validate_topology_graph(descriptors)

    # Adapt standard/legacy body-specific fields into the nested model.  In
    # particular this preserves the standard Earth equatorial radius, MU and J2.
    nested = deepcopy(dict(celestial_constants or {}))
    for name in descriptors:
        legacy_keys = {"radius_m": f"{name}-R", "J2": f"{name}-J2"}
        if system_constants is not None:
            legacy_keys["mu_m3_s2"] = f"{name}-MU"
        for prop, key in legacy_keys.items():
            # An explicitly supplied full zonal map takes precedence over the
            # legacy scalar J2 default; do not inject a conflicting alias.
            if prop == "J2" and "zonal_harmonics" in nested.get(name, {}):
                continue
            if key in old_flat and prop not in nested.get(name, {}):
                # Preserve the built-in values; caller-supplied flat constants are
                # also treated as explicit overrides for backwards compatibility.
                nested.setdefault(name, {})[prop] = old_flat[key]

    body_constants = _resolve_body_constants(descriptors, legacy_state, nested, resolved_universe["G"])
    for props in body_constants.values():
        # Spherical gravity is the explicit neutral default until a body-specific
        # gravity model is supplied.  This also keeps legacy build_params usable.
        props.setdefault("J2", 0.0)
    initial = _resolve_initial_conditions(
        descriptors, legacy_state, body_constants, initial_conditions,
        resolved_universe["G"], initial_velocity_mode=initial_velocity_mode
    )

    # Build the existing Starsystem container directly.  This avoids its legacy
    # missing-velocity fallback, which uses a module-global G instead of the
    # selected simulation G.
    legacy_records = {}
    names = list(descriptors)
    for name in names:
        props = body_constants[name]
        legacy_records[name] = [
            initial[name]["position_m"],
            initial[name]["velocity_m_s"],
            props["mass_kg"],
            props["radius_m"],
            descriptors[name]["type"],
        ]

    constants_for_run = _legacy_constants(resolved_universe, body_constants, old_flat)
    run_system = Starsystem(constants_for_run)
    run_system.assign_from_dict(legacy_records, xp=np)
    # The current Starsystem implementation maintains this attribute dynamically.
    run_system.satellites_object = []

    satellite_links = []
    if satellite_topology:
        if not isinstance(satellite_topology, Mapping):
            raise TypeError("satellite_topology must map parent names to constellation dictionaries or TLE paths")
        for parent_name, satellite_input in satellite_topology.items():
            if parent_name not in descriptors:
                raise ValueError(f"Satellite parent {parent_name!r} is absent from system_topology")
            parent_index = int(run_system.find_indices_of(parent_name)[0])
            parent_r, parent_v, _ = run_system.phase_space(name=parent_name)
            parent_props = body_constants[parent_name]
            tag = re.sub(r"[^A-Za-z0-9_]", "_", str(parent_name)) + "_sat_"

            if isinstance(satellite_input, (str, Path)):
                kwargs = {"tle_file_name": str(satellite_input), "planet": parent_name, "tag": tag}
                if satellite_epoch is not None:
                    # Current TLESatellites accepts a fixed default epoch only;
                    # explicit epoch support is intentionally rejected, not ignored.
                    raise NotImplementedError(
                        "satellite_epoch is not yet supported by TLESatellites; its current epoch is 2025-01-01"
                    )
                satellites = TLESatellites(**kwargs)
            elif isinstance(satellite_input, Mapping):
                # A single DictSatellites instance may contain many named
                # constellation groups (e.g. A/B/D).  It is one parent
                # population object, not one satellite.
                expected_by_constellation = _count_dict_satellites(satellite_input)
                expected_count = sum(expected_by_constellation.values())
                satellites = DictSatellites(
                    data_dict=satellite_input, planet=parent_name, tag=tag,
                    R_PLANET=parent_props["radius_m"],
                    MU_PLANET=parent_props["mu_m3_s2"],
                )
                actual_count = len(satellites.m_)
                if actual_count != expected_count:
                    raise RuntimeError(
                        f"Satellite construction mismatch for {parent_name!r}: "
                        f"expected {expected_count} particles from groups "
                        f"{expected_by_constellation}, got {actual_count}"
                    )
            else:
                raise TypeError(
                    f"Satellite population for {parent_name!r} must be a TLE path or constellation mapping"
                )

            satellites.add_planet_dependency(parent_name, parent_r, parent_v)
            satellites.set_global_planet_index(parent_index)
            first_index = len(run_system.m_)
            satellites.block_indices(first_index)
            run_system.add_particles(*satellites.phase_state())
            run_system.satellites_object.append([parent_name, satellites])
            satellite_links.append({
                "parent": parent_name,
                "parent_index": parent_index,
                "first_satellite_index": first_index,
                "count": len(satellites.m_),
                "constellation_counts": (
                    expected_by_constellation if isinstance(satellite_input, Mapping) else None
                ),
            })

    # Keep resolved names/indexes stable for downstream consumers.
    run_system.indices_ = {str(name): i for i, name in enumerate(run_system.celestial_names_)}

    override_report = {
        "universe_constants": sorted((universe_constants or {}).keys()),
        "celestial_constants": sorted((celestial_constants or {}).keys()),
        "initial_conditions": sorted((initial_conditions or {}).keys()),
        "topology": [] if system_topology is None else sorted(map(str, system_topology.keys())),
        "satellite_parents": sorted(str(link["parent"]) for link in satellite_links),
    }

    return BuiltSimulation(
        run_system=run_system,
        universe_constants=resolved_universe,
        celestial_constants=body_constants,
        system_topology=descriptors,
        initial_conditions=initial,
        satellite_topology=deepcopy(satellite_topology),
        legacy_system_constants=constants_for_run,
        override_report=override_report,
    )


# Descriptive alias for callers who prefer an explicit verb.
build_satellitic_system = build_simulation
