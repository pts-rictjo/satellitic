"""
Main simulation orchestration for Satellitic.

This module deliberately leaves the JAX propagation core in simulator.py
unchanged. It replaces the older input/setup/output orchestration.

Coordinate convention
---------------------
The default ``barycentric`` mode preserves initial positions and subtracts
the full-system centre-of-mass velocity after satellite populations have
been attached. In legacy missing-velocity mode, the builder first performs
the historical celestial-only barycentric correction, before satellites
inherit their parent velocities. The axes are inertial and are not rotated
or continuously recentered. ``ssb_icrf`` is the strict no-transform mode for
initial states imported in the Solar-System-Barycentric ICRF frame.

The optional sphere/box describes the simulation domain only. It does not
truncate Newtonian gravity or alter propagation.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import json
import time

import numpy as np


@dataclass(frozen=True)
class SimulationFrame:
    """Initial inertial frame and optional geometric simulation domain."""
    origin_particle_index: int
    origin_particle_name: str
    origin_position_m: list[float]
    origin_velocity_m_s: list[float]
    axes: str = "inertial_cartesian"
    domain_shape: str = "unbounded"
    domain_parameters: dict[str, Any] | None = None


def _jsonable(value):
    """Convert common Python/NumPy values into JSON-compatible values."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _set_simulation_frame(run_system, domain=None, coordinate_frame="barycentric"):
    """Apply a selectable Galilean frame transformation to the initial state.

    ``barycentric`` is the legacy default: positions are left untouched and
    the full-system centre-of-mass velocity is subtracted. This is the final
    correction from the old execution path; when legacy velocities are guessed,
    the builder has already performed the old celestial-only correction before
    satellites were appended. ``most_massive`` retains the newer behaviour of moving
    the most massive particle to the origin and to rest. ``inertial`` applies
    no transformation.
    """
    r, v, m, types, names = run_system.phase_state()
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    names = np.asarray(names)

    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("Particle positions must have shape (N, 3)")
    if v.shape != r.shape or m.shape != (len(r),):
        raise ValueError("Inconsistent initial phase-state dimensions")
    if len(r) == 0:
        raise ValueError("Cannot simulate an empty system")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(v)):
        raise ValueError("Initial positions and velocities must be finite")
    if not np.all(np.isfinite(m)) or np.any(m < 0):
        raise ValueError("Initial particle masses must be finite and non-negative")

    if coordinate_frame == "barycentric":
        total_mass = float(np.sum(m))
        if total_mass <= 0.0:
            raise ValueError("Cannot establish barycentric frame: total mass is zero")
        v_cm = np.sum(m[:, None] * v, axis=0) / total_mass
        run_system.r_ = r.copy()  # Historical implementation never translated positions.
        run_system.v_ = v - v_cm
        origin_index = -1
        origin_name = "system_barycentre_velocity_reference"
        origin_position = [0.0, 0.0, 0.0]
        origin_velocity = v_cm
    elif coordinate_frame == "most_massive":
        i0 = int(np.argmax(m))
        r0 = r[i0].copy()
        v0 = v[i0].copy()
        run_system.r_ = r - r0
        run_system.v_ = v - v0
        origin_index = i0
        origin_name = str(names[i0])
        origin_position = r0
        origin_velocity = v0
    elif coordinate_frame in {"inertial", "ssb_icrf"}:
        # ``ssb_icrf`` is intentionally a strict no-op: Horizons state vectors
        # already use the SSB origin and ICRF axes.  Do not subtract a COM
        # velocity or translate positions, otherwise the imported ephemeris
        # would no longer be directly comparable with the source.
        run_system.r_ = r.copy()
        run_system.v_ = v.copy()
        origin_index = -1
        origin_name = "solar_system_barycenter" if coordinate_frame == "ssb_icrf" else "inertial_origin"
        origin_position = np.zeros(3)
        origin_velocity = np.zeros(3)
    else:
        raise ValueError(
            "coordinate_frame must be 'barycentric', 'most_massive', 'inertial', or 'ssb_icrf'"
        )

    shape = "unbounded"
    parameters = None
    if domain is not None:
        shape = str(domain.get("shape", "unbounded")).lower()
        if shape == "sphere":
            radius = float(domain["radius_m"])
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Sphere radius_m must be positive and finite")
            parameters = {"radius_m": radius}
        elif shape == "box":
            half_extent = np.asarray(domain["half_extent_m"], dtype=float)
            if half_extent.shape == ():
                half_extent = np.repeat(half_extent, 3)
            if half_extent.shape != (3,) or np.any(~np.isfinite(half_extent)) or np.any(half_extent <= 0):
                raise ValueError("Box half_extent_m must be a positive scalar or 3-vector")
            parameters = {"half_extent_m": half_extent.tolist()}
        elif shape == "unbounded":
            parameters = None
        else:
            raise ValueError("domain.shape must be 'unbounded', 'sphere', or 'box'")

    return SimulationFrame(
        origin_particle_index=origin_index,
        origin_particle_name=origin_name,
        origin_position_m=np.asarray(origin_position).tolist(),
        origin_velocity_m_s=np.asarray(origin_velocity).tolist(),
        domain_shape=shape,
        domain_parameters=parameters,
    )


def _build_ledger(run_system, run_parameters, xp):
    """Attach the existing InteractionLedger and populate its topology data."""
    from .constants import InteractionLedger

    mass_rule = run_parameters.get("mass_rule", "max")
    mass_epsilon = run_parameters.get("mass_epsilon", 1e-12)

    run_system.ledger = InteractionLedger(
        mass_rule=mass_rule,
        mass_epsilon=mass_epsilon,
    )
    ledger = run_system.ledger

    # build_params() expects a callable constants accessor.
    ledger.constants = run_system.constants
    ledger.set_phase_space(run_system.phase_space())

    satellites = getattr(run_system, "satellites_object", None) or []
    ledger.satellites_objects = [
        [item[0], *item[1].get_index_pairs()] for item in satellites
    ]
    ledger.convert_partition_types(xp)
    return ledger


def _write_ledger_topology(
    filename,
    run_system,
    system_topology,
    system_constants,
    satellite_topology,
    run_parameters,
    frame,
    ledger,
    resolved_definition=None,
):
    """Write all stable system/topology information outside the binary trajectory."""
    r, v, m, types, names = run_system.phase_state()
    r = np.asarray(r)
    v = np.asarray(v)
    m = np.asarray(m)
    types = np.asarray(types)
    names = np.asarray(names)

    type_names = {0: "Star", 1: "Planet", 2: "Moon", 3: "Satellite",
                  4: "Other", 5: "Debris"}

    particles = []
    for i in range(len(m)):
        particles.append({
            "index": i,
            "name": str(names[i]),
            "type_id": int(types[i]),
            "type": type_names.get(int(types[i]), "unknown"),
            "mass_kg": float(m[i]),
        })

    satellite_links = []
    for parent_name, parent_index, satellite_indices in ledger.satellites_objects:
        satellite_links.append({
            "parent_name": str(parent_name),
            "parent_index": int(parent_index),
            "satellite_indices": [int(i) for i in np.asarray(satellite_indices).tolist()],
        })

    massive, light = ledger.get_mass_partition()
    document = {
        "schema": "satellitic.ledger_topology",
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_frame": asdict(frame),
        "units": {
            "position": "m",
            "velocity": "m/s",
            "mass": "kg",
            "time": "s",
        },
        "system_topology": _jsonable(system_topology),
        "system_constants": _jsonable(system_constants),
        "resolved_definition": _jsonable(resolved_definition),
        "satellite_topology_input": _jsonable(satellite_topology),
        "run_parameters": _jsonable(run_parameters),
        "interaction_ledger": {
            "mass_rule": ledger.mass_rule_,
            "mass_epsilon": ledger.mass_epsilon_,
            "dominant_mass_scale_kg": float(np.asarray(ledger.m_dom_)),
            "massive_indices": np.asarray(massive, dtype=int).tolist(),
            "light_indices": np.asarray(light, dtype=int).tolist(),
            "satellite_parent_links": satellite_links,
        },
        "particle_count": len(m),
        "particles": particles,
    }

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(document, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)
    return str(path)


def main_simulator(
    run_parameters=None,
    system_topology=None,
    system_constants=None,
    satellite_topology=None,
    *,
    universe_constants=None,
    celestial_constants=None,
    initial_conditions=None,
    domain=None,
    bWriteTrajectory=False,
    trajectory_filename=None,
    ledger_filename=None,
    bVerbose=False,
    bDebug=False,
    return_details=False,
    initial_velocity_mode="legacy",
    coordinate_frame="barycentric",
):
    """
    Build a system, establish its initial inertial frame, and propagate it.

    Existing inputs are retained:
      * system_topology: constants.solarsystem-style dictionary
      * system_constants: legacy flat constants dictionary (compatibility)
      * satellite_topology: {parent_name: constellation_dict_or_tle_path}
      * universe_constants: fundamental constants, e.g. G
      * celestial_constants: per-body mass, radius, MU, unnormalised zonal_harmonics,
        spin_axis (body pole), and optional gravity_axis (zonal symmetry axis).
        gravity_axis defaults to spin_axis; both are fixed in the inertial frame.
      * initial_conditions: per-body position_m and velocity_m_s vectors
      * initial_velocity_mode: 'legacy' (default) or 'parent_tangent'
      * coordinate_frame: 'barycentric' (default), 'most_massive', 'inertial', or 'ssb_icrf'

    Omitted definitions inherit the built-in Solar-system preset. The builder
    resolves all overrides before the phase state is passed to JAX.

    Returns the final SimState by default, matching jax_chunked_simulator.
    Set return_details=True to return a dictionary containing the state and
    the ledger/frame/build metadata.
    """
    import jax
    import jax.numpy as jnp

    from . import constants as constants_module
    from .constants import build_params, _build_srp_dynamic_parameters, DynamicParams, StaticConfig
    from .builder import build_simulation
    from .simulator import initialize_state, run_chunk, run_output_batch
    from .iotools import TrajectoryManager

    rp = dict(run_parameters or {})
    # Explicit keyword arguments make the compatibility switches discoverable;
    # run_parameters may override them for configuration-file workflows.
    initial_velocity_mode = rp.pop("initial_velocity_mode", initial_velocity_mode)
    coordinate_frame = rp.pop("coordinate_frame", coordinate_frame)
    if initial_velocity_mode not in {"legacy", "parent_tangent"}:
        raise ValueError("initial_velocity_mode must be 'legacy' or 'parent_tangent'")
    if coordinate_frame not in {"barycentric", "most_massive", "inertial", "ssb_icrf"}:
        raise ValueError("coordinate_frame must be 'barycentric', 'most_massive', 'inertial', or 'ssb_icrf'")
    # Retain the selected modes in the ledger sidecar for reproducibility.
    rp["initial_velocity_mode"] = initial_velocity_mode
    rp["coordinate_frame"] = coordinate_frame
    rp.setdefault("dt", 0.5)
    rp.setdefault("Nframes", 1)
    rp.setdefault("steps_per_frame", 100)
    rp.setdefault("mass_epsilon", 1e-12)
    rp.setdefault("mass_rule", "max")
    rp.setdefault("write positions", True)
    rp.setdefault("write velocities", False)
    rp.setdefault("write masses", False)
    # Absolute epoch is optional for purely dynamical/visual runs, but must be
    # explicit before time-dependent Earth-fixed/geographic analysis is enabled.
    epoch_tdb_jd = rp.get("epoch_tdb_jd")
    if epoch_tdb_jd is not None:
        epoch_tdb_jd = float(epoch_tdb_jd)
        if not np.isfinite(epoch_tdb_jd):
            raise ValueError("epoch_tdb_jd must be finite when supplied")
        rp["epoch_tdb_jd"] = epoch_tdb_jd
        rp["epoch_time_scale"] = str(rp.get("epoch_time_scale", "TDB")).upper()
        if rp["epoch_time_scale"] != "TDB":
            raise ValueError("epoch_tdb_jd is expressed in TDB; epoch_time_scale must be 'TDB'")
    else:
        rp.setdefault("epoch_time_scale", None)
    rp.setdefault("close range interactions", False)
    rp.setdefault("restitution", 1.0)

    dt = float(rp["dt"])
    nframes = int(rp["Nframes"])
    steps_per_frame = int(rp["steps_per_frame"])
    trajectory_batch_frames = int(rp.get("trajectory_batch_frames", 16))
    if trajectory_batch_frames <= 0:
        raise ValueError("run_parameters['trajectory_batch_frames'] must be > 0")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("run_parameters['dt'] must be positive and finite")
    if nframes < 0 or steps_per_frame <= 0:
        raise ValueError("Nframes must be >= 0 and steps_per_frame must be > 0")

    built = build_simulation(
        system_topology=system_topology,
        system_constants=system_constants,
        universe_constants=universe_constants,
        celestial_constants=celestial_constants,
        initial_conditions=initial_conditions,
        satellite_topology=satellite_topology,
        initial_velocity_mode=initial_velocity_mode,
    )
    run_system = built.run_system
    topology = built.system_topology
    physical_constants = built.legacy_system_constants

    # Establish the requested coordinate frame before building JAX parameters.
    frame = _set_simulation_frame(
        run_system, domain=domain, coordinate_frame=coordinate_frame
    )

    ledger = _build_ledger(run_system, rp, jnp)
    base = build_params(run_system)

    r, v, m, particle_types, particle_names = run_system.phase_state()
    r = jnp.asarray(r)
    v = jnp.asarray(v)
    m = jnp.asarray(m)

    dyn = DynamicParams(
        G=base["G"],
        idx_massive=jnp.asarray(base["idx_massive"], dtype=jnp.int32),
        idx_light=jnp.asarray(base["idx_light"], dtype=jnp.int32),
        satellite_indices=jnp.asarray(base["satellite_indices"], dtype=jnp.int32),
        satellite_parent=jnp.asarray(base["satellite_parent"], dtype=jnp.int32),
        has_satellites=bool(len(base["satellite_indices"]) > 0),
        planet_indices=jnp.asarray(base["planet_indices"], dtype=jnp.int32),
        planet_J2=jnp.asarray(base["planet_J2"]),
        planet_R=jnp.asarray(base["planet_R"]),
        planet_MU=jnp.asarray(base["planet_MU"]),
        planet_Jn=jnp.asarray(base["planet_Jn"]),
        planet_Jn_axis=jnp.asarray(base["planet_Jn_axis"]),
        **_build_srp_dynamic_parameters(base, rp, r.dtype),
        restitution=float(rp["restitution"]),
        radii=jnp.ones(len(r), dtype=r.dtype),
        m=m,
        dt=dt,
    )

    config = StaticConfig(
        cell_size=float(rp.get("cell_size", 2e4)),
        cutoff=float(rp.get("cutoff", 5e4)),
        skin=float(rp.get("skin", 1e4)),
        max_neighbors=int(rp.get("max_neighbors", 128)),
        grid_capacity=int(rp.get("grid_capacity", 128)),
        has_satellites=dyn.has_satellites,
        use_collisions=bool(rp["close range interactions"]),
    )

    # Names are stable topology data; the binary trajectory stores numerical
    # phase-state frames only.
    if bWriteTrajectory and trajectory_filename is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        trajectory_filename = f"trajectory_{stamp}.trj"

    if ledger_filename is None and trajectory_filename is not None:
        ledger_filename = str(Path(trajectory_filename).with_suffix(".ledger.json"))
    elif ledger_filename is None:
        ledger_filename = "ledger_topology.json"

    ledger_path = _write_ledger_topology(
        ledger_filename,
        run_system,
        topology,
        physical_constants,
        satellite_topology,
        rp,
        frame,
        ledger,
        resolved_definition={
            "universe_constants": built.universe_constants,
            "celestial_constants": built.celestial_constants,
            "initial_conditions": built.initial_conditions,
            "override_report": built.override_report,
        },
    )

    state = initialize_state(r, v, dyn, config)

    writer = None
    if bWriteTrajectory:
        if not rp["write positions"]:
            raise ValueError(
                "The current TrajectoryManager format always writes positions; "
                "keep 'write positions': True"
            )
        flags = 0
        if rp["write positions"]:
            flags |= TrajectoryManager.FLAG_POS
        if rp["write velocities"]:
            flags |= TrajectoryManager.FLAG_VEL
        if rp["write masses"]:
            flags |= TrajectoryManager.FLAG_MASS
        if flags == 0:
            raise ValueError("At least one trajectory field must be enabled")

        writer = TrajectoryManager(
            trajectory_filename,
            particle_types=np.asarray(particle_types),
            particle_names=[str(x) for x in np.asarray(particle_names)],
            dt_frame=dt * steps_per_frame,
            version=3, precision=rp.get("trajectory precision", rp.get("trajectory_precision", "float64")),
            flags=flags,
            metadata={
                "coordinate_frame": asdict(frame),
                "ledger_topology_file": Path(ledger_path).name,
                "position_unit": "m",
                "velocity_unit": "m/s",
                "mass_unit": "kg",
                "time_unit": "s",
                "initial_frame_label": "Before",
                "frame_zero_is_initial_state": True,
                "epoch_jd": rp.get("epoch_tdb_jd"),
                "epoch_time_scale": rp.get("epoch_time_scale"),
                "time_axis": "elapsed_from_initial_state",
            },
        )

        # Frame zero is the initial state, before propagation.  Masses are
        # constant in this simulator and are transferred only once.
        mass_host = (
            np.asarray(jax.device_get(dyn.m))
            if flags & TrajectoryManager.FLAG_MASS else None
        )
        writer.write_step(
            r=np.asarray(jax.device_get(state.r)),
            v=np.asarray(jax.device_get(state.v))
            if flags & TrajectoryManager.FLAG_VEL else None,
            m=mass_host,
        )

    if bVerbose:
        total_time = nframes * steps_per_frame * dt
        print("Satellitic main simulator")
        print(f"Particles: {len(m)}")
        print(f"Central object: {frame.origin_particle_name} (index {frame.origin_particle_index})")
        print(f"Coordinate frame: {frame.axes}; domain: {frame.domain_shape}")
        print(f"dt={dt:g} s; frames={nframes}; steps/frame={steps_per_frame}")
        print(f"Simulated duration: {total_time:g} s")
        print(f"Ledger topology: {ledger_path}")
        if satellite_topology:
            satellite_objects = getattr(run_system, "satellites_object", None) or []
            satellite_count = sum(len(item[1].m_) for item in satellite_objects)
            print(
                f"Satellite populations: {len(satellite_objects)} parent population(s); "
                f"individual satellites: {satellite_count:,}"
            )
            for parent_name, satellites in satellite_objects:
                print(f"  {parent_name}: {len(satellites.m_):,} satellites")

    sim_time = 0.0
    try:
        if writer is not None:
            include_velocities = bool(flags & TrajectoryManager.FLAG_VEL)
            # Integrate several output intervals inside one JAX scan.  Only
            # the selected boundary states are returned to the host.
            for batch_start in range(0, nframes, trajectory_batch_frames):
                batch_count = min(
                    trajectory_batch_frames, nframes - batch_start
                )
                state, snapshots = run_output_batch(
                    state,
                    dyn,
                    config,
                    steps_per_frame,
                    batch_count,
                    include_velocities=include_velocities,
                )
                if include_velocities:
                    r_host, v_host = jax.device_get(snapshots)
                else:
                    r_host = jax.device_get(snapshots)
                    v_host = None

                writer.write_batch(
                    r=np.asarray(r_host),
                    v=None if v_host is None else np.asarray(v_host),
                    m=mass_host,
                )
                sim_time += dt * steps_per_frame * batch_count

                if bVerbose and bDebug:
                    print(
                        f"\\rFrame {batch_start + batch_count}/{nframes} | "
                        f"t={sim_time:.3f} s",
                        end="",
                        flush=True,
                    )
        else:
            # No output requested: avoid host transfers and retain only the
            # current state.  The integration kernel remains unchanged.
            for frame_index in range(nframes):
                state, _ = run_chunk(state, dyn, config, steps_per_frame)
                sim_time += dt * steps_per_frame
                if bVerbose and (frame_index % 10 == 0 or nframes < 10):
                    print(
                        f"\\rFrame {frame_index + 1}/{nframes} | "
                        f"t={sim_time:.3f} s",
                        end="",
                        flush=True,
                    )
    finally:
        if writer is not None:
            writer.close()

    if bVerbose:
        print("\nSimulation complete.")

    if bDebug:
        r_final = np.asarray(state.r)
        print("Final positions (m):", r_final)

    # Match the original simulator API: the default result is the final
    # JAX SimState (r, v, a).  Metadata remains available on disk in the
    # ledger sidecar; callers that need the orchestration objects can opt in.
    if not return_details:
        return state

    return {
        "state": state,
        "ledger": ledger,
        "frame": frame,
        "built_simulation": built,
        "ledger_topology_filename": ledger_path,
        "trajectory_filename": trajectory_filename if bWriteTrajectory else None,
        "simulated_time_s": sim_time,
        "frames_written": nframes + 1 if bWriteTrajectory else 0,
    }


# A descriptive alias for scripts that prefer the longer name.
simulate_system = main_simulator


def main(argv: list[str] | None = None) -> int:
    """Run the simulator from a JSON file containing ``main_simulator`` kwargs.

    Example: ``python -m satellitic.main_simulator run.json``.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Run a Satellitic simulation from JSON configuration.")
    parser.add_argument("config", type=Path, help="JSON file with main_simulator keyword arguments")
    args = parser.parse_args(argv)
    with args.config.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        parser.error("configuration root must be a JSON object")
    result = main_simulator(**config)
    if isinstance(result, dict):
        print("Simulation completed.")
        if "simulated_time_s" in result:
            print(f"Simulated time: {result['simulated_time_s']:g} s")
        if "trajectory_filename" in result:
            print(f"Trajectory: {result['trajectory_filename']}")
    else:
        print("Simulation completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
