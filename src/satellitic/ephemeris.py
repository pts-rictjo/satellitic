"""JPL Horizons initial conditions for a barycentric Solar System model.

The built-in model uses geometric (VEC_CORR=NONE) Cartesian state vectors,
ICRF axes, TDB epochs, and the Solar System Barycenter as coordinate origin.
The Horizons API currently selects its service ephemeris internally; it does
not expose a request parameter that pins a query to DE440 versus DE441.  The
returned metadata therefore records the service-selected solution honestly.

No network access occurs at import time.  Call :func:`load_solar_system` to
fetch one state vector per configured body.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import json
import math
import re

import requests


HORIZONS_API = "https://ssd.jpl.nasa.gov/api/horizons.api"
DEFAULT_EPOCH_TDB_JD = 2451545.0  # J2000.0, 2000-01-01 12:00:00 TDB
_DEFAULT_DATA = Path(__file__).with_name("data")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_POSITION_RE = re.compile(
    rf"\bX\s*=\s*({_NUMBER})\s+Y\s*=\s*({_NUMBER})\s+Z\s*=\s*({_NUMBER})",
    re.IGNORECASE | re.DOTALL,
)
_VELOCITY_RE = re.compile(
    rf"\bVX\s*=\s*({_NUMBER})\s+VY\s*=\s*({_NUMBER})\s+VZ\s*=\s*({_NUMBER})",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class SolarSystemDefinition:
    """Resolved topology, constants, and ephemeris state at one TDB epoch."""

    system_topology: dict[str, dict[str, Any]]
    celestial_constants: dict[str, dict[str, Any]]
    initial_conditions: dict[str, dict[str, Any]]
    universe_constants: dict[str, float]
    metadata: dict[str, Any]

    def analysis_environment(
        self,
        primary_body: str | None = None,
        *,
        prime_meridian_angle_rad: float = 0.0,
    ) -> dict[str, Any]:
        """Return the planet-specific ``environment`` block for analysis JSON.

        The spin axis is copied from the same celestial-constants definition used
        by the dynamics model.  The prime-meridian angle is an analysis epoch
        convention and is therefore supplied explicitly (default 0 rad); it is
        not inferred from a pole direction or from the Horizons state vector.
        """
        if primary_body is None:
            if len(self.celestial_constants) != 1:
                raise ValueError(
                    "primary_body is required when the definition contains more than one body"
                )
            primary_body = next(iter(self.celestial_constants))
        if primary_body not in self.celestial_constants:
            raise KeyError(f"No celestial constants for primary body {primary_body!r}")
        constants = self.celestial_constants[primary_body]
        radius = constants.get("radius_m")
        spin_axis = constants.get("spin_axis")
        rotation_rate = constants.get("rotation_rate_rad_s")
        if radius is None or spin_axis is None or rotation_rate is None:
            raise ValueError(
                f"Profile for {primary_body!r} must define radius_m, spin_axis, "
                "and rotation_rate_rad_s to configure analysis orientation"
            )
        axis = [float(value) for value in spin_axis]
        if len(axis) != 3 or not all(math.isfinite(value) for value in axis):
            raise ValueError(f"Invalid spin_axis for {primary_body!r}")
        norm = math.sqrt(sum(value * value for value in axis))
        if norm <= 0.0:
            raise ValueError(f"spin_axis for {primary_body!r} cannot be zero")
        prime = float(prime_meridian_angle_rad)
        if not math.isfinite(prime):
            raise ValueError("prime_meridian_angle_rad must be finite")
        return {
            "primary_body": primary_body,
            "body_shape": "sphere",
            "reference_radius_m": float(radius),
            "body_orientation": {
                "model": "uniform_rotation",
                "spin_axis_inertial": [value / norm for value in axis],
                "angular_rate_rad_s": float(rotation_rate),
                "prime_meridian_angle_rad": prime,
            },
        }

    def build_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments accepted by ``builder.build_simulation``."""
        return {
            "system_topology": self.system_topology,
            "universe_constants": self.universe_constants,
            "celestial_constants": self.celestial_constants,
            "initial_conditions": self.initial_conditions,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable sidecar containing states and provenance."""
        return {
            "schema": "satellitic.solar_system_initial_conditions",
            "schema_version": 1,
            "metadata": self.metadata,
            "universe_constants": self.universe_constants,
            "system_topology": self.system_topology,
            "celestial_constants": self.celestial_constants,
            "states": self.initial_conditions,
        }

    def write(self, filename: str | Path) -> Path:
        """Atomically write the initial-condition sidecar as JSON."""
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
        return path


def _read_json_source(source: Mapping | str | Path | None, default_path: Path) -> dict:
    if source is None:
        data = json.loads(default_path.read_text(encoding="utf-8"))
    elif isinstance(source, Mapping):
        data = dict(source)
    else:
        data = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("Solar-system definition must be a JSON object or mapping")
    return data


def _extract_vector_result(result_text: str) -> tuple[list[float], list[float]]:
    """Extract XYZ and VX/VY/VZ from one Horizons VECTORS table record."""
    if "$$SOE" not in result_text or "$$EOE" not in result_text:
        raise ValueError("Horizons response did not contain a complete $$SOE/$$EOE data block")
    block = result_text.split("$$SOE", 1)[1].split("$$EOE", 1)[0]
    position = _POSITION_RE.search(block)
    velocity = _VELOCITY_RE.search(block)
    if position is None or velocity is None:
        excerpt = " ".join(block.split())[:500]
        raise ValueError(f"Could not parse a Horizons state vector from response: {excerpt}")
    return (
        [float(value) * 1000.0 for value in position.groups()],
        [float(value) * 1000.0 for value in velocity.groups()],
    )


def _query_horizons_state(
    target: str,
    epoch_tdb_jd: float,
    *,
    session=None,
    timeout: float = 30.0,
) -> tuple[list[float], list[float], dict[str, Any]]:
    """Fetch one geometric SSB-relative ICRF state from JPL Horizons.

    Horizons' ``KM-S`` output is converted to SI.  ``VEC_CORR=NONE`` is
    essential: light-time-corrected apparent vectors are not initial states
    for an N-body integration.
    """
    client = requests if session is None else session
    params = {
        "format": "json",
        "COMMAND": f"'{target}'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "VECTORS",
        "CENTER": "'@0'",
        "TLIST": f"'{epoch_tdb_jd:.9f}'",
        "TLIST_TYPE": "JD",
        "TIME_TYPE": "TDB",
        "REF_SYSTEM": "ICRF",
        "REF_PLANE": "FRAME",
        "OUT_UNITS": "KM-S",
        "VEC_TABLE": "2",
        "VEC_CORR": "NONE",
        "CSV_FORMAT": "NO",
        "VEC_LABELS": "YES",
    }
    response = client.get(HORIZONS_API, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if payload.get("error"):
        raise RuntimeError(f"JPL Horizons error for target {target}: {payload['error']}")
    result_text = payload.get("result")
    if not isinstance(result_text, str):
        raise ValueError(f"Unexpected JPL Horizons response for target {target}")
    position, velocity = _extract_vector_result(result_text)
    return position, velocity, {
        "target": str(target),
        "query_parameters": params,
        "signature": payload.get("signature"),
    }


def load_solar_system(
    epoch_tdb_jd: float = DEFAULT_EPOCH_TDB_JD,
    *,
    topology: Mapping | str | Path | None = None,
    celestial_constants: Mapping | str | Path | None = None,
    session=None,
    timeout: float = 30.0,
) -> SolarSystemDefinition:
    """Load the standard major-body topology and fetch Horizons initial states.

    Parameters
    ----------
    epoch_tdb_jd:
        Epoch as Julian Date on the TDB time scale.  Defaults to J2000.0.
    topology, celestial_constants:
        Optional mappings or JSON paths.  The packaged DE440-derived GM
        constants are used by default.  Horizons chooses its current planetary
        ephemeris internally; the API does not let clients pin DE440/DE441.
    session:
        Optional requests-compatible session, useful for retries and testing.
    timeout:
        HTTP timeout in seconds for each target request.

    Returns
    -------
    SolarSystemDefinition
        Ready to pass to ``build_simulation`` using ``**definition.build_kwargs()``.
    """
    epoch = float(epoch_tdb_jd)
    if not math.isfinite(epoch) or epoch <= 0.0:
        raise ValueError("epoch_tdb_jd must be a positive finite Julian Date")

    topology_doc = _read_json_source(
        topology, _DEFAULT_DATA / "solar_system_topology.json"
    )
    constants_doc = _read_json_source(
        celestial_constants,
        _DEFAULT_DATA / "solar_system_celestial_constants.json",
    )
    bodies = topology_doc.get("bodies")
    constants = constants_doc.get("bodies")
    if not isinstance(bodies, Mapping) or not bodies:
        raise ValueError("Solar-system topology must contain a non-empty 'bodies' mapping")
    if not isinstance(constants, Mapping):
        raise ValueError("Celestial-constants document must contain a 'bodies' mapping")

    body_topology: dict[str, dict[str, Any]] = {}
    body_constants: dict[str, dict[str, Any]] = {}
    states: dict[str, dict[str, Any]] = {}
    target_records = []

    for name, descriptor in bodies.items():
        if not isinstance(descriptor, Mapping):
            raise TypeError(f"Topology descriptor for {name!r} must be an object")
        constant_key = descriptor.get("constants_ref", name)
        if constant_key not in constants:
            raise ValueError(f"No celestial constants found for {name!r} (key {constant_key!r})")
        ephemeris = descriptor.get("ephemeris", {})
        target = ephemeris.get("target")
        if target is None:
            raise ValueError(f"Topology body {name!r} requires ephemeris.target")

        position, velocity, query_record = _query_horizons_state(
            str(target), epoch, session=session, timeout=timeout
        )
        body_topology[str(name)] = {
            "type": descriptor["type"],
            "parent": descriptor.get("parent"),
            "gravity_source": bool(descriptor.get("gravity_source", True)),
        }
        body_constants[str(name)] = dict(constants[constant_key])
        states[str(name)] = {
            "position_m": position,
            "velocity_m_s": velocity,
        }
        target_records.append({"body": str(name), **query_record})

    G = float(constants_doc.get("G_m3_kg_s2", 6.67430e-11))
    metadata = {
        "provider": "JPL Horizons API",
        "api_url": HORIZONS_API,
        "ephemeris_solution": "service-selected; not explicitly pin-able through this API",
        "gravity_parameter_source": constants_doc.get("source"),
        "epoch_tdb_jd": epoch,
        "frame": "ICRF",
        "origin": "Solar System Barycenter (SSB; Horizons CENTER=@0)",
        "time_scale": "TDB",
        "vector_correction": "NONE (geometric; no light-time correction)",
        "output_units_requested": "KM-S; converted to m and m/s",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "targets": target_records,
    }
    return SolarSystemDefinition(
        system_topology=body_topology,
        celestial_constants=body_constants,
        initial_conditions=states,
        universe_constants={"G": G},
        metadata=metadata,
    )


def compare_states_to_horizons(
    simulated_states: Mapping[str, Mapping[str, Any]],
    epoch_tdb_jd: float,
    *,
    topology: Mapping | str | Path | None = None,
    session=None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Compare supplied simulated Cartesian states with Horizons at one epoch.

    ``simulated_states`` maps each body name to ``position_m`` and
    ``velocity_m_s`` 3-vectors. The function returns signed component
    residuals and Euclidean position/velocity error magnitudes. This is a
    comparison utility, not an integrator or an assertion about model fidelity.
    """
    epoch = float(epoch_tdb_jd)
    if not math.isfinite(epoch) or epoch <= 0.0:
        raise ValueError("epoch_tdb_jd must be a positive finite Julian Date")
    topology_doc = _read_json_source(
        topology, _DEFAULT_DATA / "solar_system_topology.json"
    )
    bodies = topology_doc.get("bodies")
    if not isinstance(bodies, Mapping):
        raise ValueError("Solar-system topology must contain a 'bodies' mapping")

    comparisons: dict[str, Any] = {}
    for name, simulated in simulated_states.items():
        if name not in bodies:
            raise ValueError(f"Simulated body {name!r} is absent from comparison topology")
        if not isinstance(simulated, Mapping):
            raise TypeError(f"Simulated state for {name!r} must be a mapping")
        if "position_m" not in simulated or "velocity_m_s" not in simulated:
            raise ValueError(f"Simulated state for {name!r} requires position_m and velocity_m_s")
        sim_r = [float(x) for x in simulated["position_m"]]
        sim_v = [float(x) for x in simulated["velocity_m_s"]]
        if len(sim_r) != 3 or len(sim_v) != 3 or not all(math.isfinite(x) for x in sim_r + sim_v):
            raise ValueError(f"Simulated state for {name!r} must contain finite 3-vectors")
        target = bodies[name].get("ephemeris", {}).get("target")
        if target is None:
            raise ValueError(f"Comparison body {name!r} has no ephemeris target")
        ref_r, ref_v, query_record = _query_horizons_state(
            str(target), epoch, session=session, timeout=timeout
        )
        dr = [sim_r[i] - ref_r[i] for i in range(3)]
        dv = [sim_v[i] - ref_v[i] for i in range(3)]
        comparisons[str(name)] = {
            "position_delta_m": dr,
            "velocity_delta_m_s": dv,
            "position_error_m": math.sqrt(sum(x * x for x in dr)),
            "velocity_error_m_s": math.sqrt(sum(x * x for x in dv)),
            "reference_position_m": ref_r,
            "reference_velocity_m_s": ref_v,
            "query": query_record,
        }

    return {
        "provider": "JPL Horizons API",
        "epoch_tdb_jd": epoch,
        "frame": "ICRF",
        "origin": "Solar System Barycenter",
        "time_scale": "TDB",
        "vector_correction": "NONE",
        "ephemeris_solution": "service-selected; not explicitly pin-able through this API",
        "comparisons": comparisons,
    }


__all__ = [
    "DEFAULT_EPOCH_TDB_JD",
    "HORIZONS_API",
    "SolarSystemDefinition",
    "load_solar_system",
    "compare_states_to_horizons",
]
