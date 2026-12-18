"""End-to-end validation of N-body Solar System runs against JPL Horizons.

The validator deliberately exercises the public ``main_simulator`` path and
reads its TRJX output through ``TrajectoryManager``.  Reference vectors are
queried at the exact TRJX frame epochs, in the same SSB/ICRF/TDB convention.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import csv
import json
import math
import re

import numpy as np

from ..ephemeris import SolarSystemDefinition, HORIZONS_API


# Keep GET requests comfortably below common proxy/server URL limits.  The
# exact encoded URL length is measured after requests applies percent-encoding.
HORIZONS_MAX_URL_LENGTH = 1800


_VECTOR_RE = re.compile(
    r"\bX\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s+"
    r"Y\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s+"
    r"Z\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)",
    re.IGNORECASE,
)
_VELOCITY_RE = re.compile(
    r"\bVX\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s+"
    r"VY\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s+"
    r"VZ\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RunRecord:
    dt_s: float
    trajectory_path: Path
    ledger_path: Path
    times_s: np.ndarray
    positions_m: np.ndarray
    velocities_m_s: np.ndarray
    names: tuple[str, ...]
    masses_kg: np.ndarray


def _query_horizons_series(
    target: str,
    epochs_tdb_jd: Sequence[float],
    *,
    session=None,
    timeout: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fetch geometric SSB/ICRF states for one target.

    Uniform epochs use Horizons' compact START_TIME/STOP_TIME/STEP_SIZE
    representation.  Irregular epochs use TLIST, split into multiple requests
    when the fully encoded GET URL would exceed ``HORIZONS_MAX_URL_LENGTH``.
    Returned arrays retain the caller's epoch order.
    """
    import requests

    epochs = [float(x) for x in epochs_tdb_jd]
    if not epochs or not all(math.isfinite(x) and x > 0 for x in epochs):
        raise ValueError("epochs_tdb_jd must contain positive finite Julian dates")
    if any(b <= a for a, b in zip(epochs, epochs[1:])):
        raise ValueError("epochs_tdb_jd must be strictly increasing")

    client = requests if session is None else session
    base_params = {
        "format": "json",
        "COMMAND": f"'{target}'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "VECTORS",
        "CENTER": "'@0'",
        "TIME_TYPE": "TDB",
        "REF_SYSTEM": "ICRF",
        "REF_PLANE": "FRAME",
        "OUT_UNITS": "KM-S",
        "VEC_TABLE": "2",
        "VEC_CORR": "NONE",
        "CSV_FORMAT": "NO",
        "VEC_LABELS": "YES",
    }

    if len(epochs) >= 2:
        epoch_array = np.asarray(epochs, dtype=np.float64)
        intervals = np.diff(epoch_array)
        jd_resolution = float(np.spacing(np.max(np.abs(epoch_array))))
        uniform = np.allclose(
            intervals, intervals[0], rtol=1e-10, atol=8.0 * jd_resolution
        )
    else:
        uniform = False

    if uniform:
        request_params = [{
            **base_params,
            "START_TIME": f"JD {epochs[0]:.9f}",
            "STOP_TIME": f"JD {epochs[-1]:.9f}",
            "STEP_SIZE": str(len(epochs) - 1),
        }]
    else:
        # Greedily pack epochs using the actual percent-encoded URL length.
        # This avoids relying on an arbitrary number of dates per request and
        # also protects against target IDs / base parameters of varying size.
        request_params = []
        chunk: list[float] = []

        def tlist_params(values: list[float]) -> dict[str, Any]:
            return {
                **base_params,
                "TLIST": "'" + ",".join(f"{x:.9f}" for x in values) + "'",
                "TLIST_TYPE": "JD",
            }

        for epoch in epochs:
            candidate = [*chunk, epoch]
            candidate_params = tlist_params(candidate)
            prepared = requests.Request(
                "GET", HORIZONS_API, params=candidate_params
            ).prepare()
            if len(prepared.url or "") <= HORIZONS_MAX_URL_LENGTH:
                chunk = candidate
                continue
            if not chunk:
                raise ValueError(
                    "A single Horizons TLIST epoch exceeds the configured URL-length limit"
                )
            request_params.append(tlist_params(chunk))
            chunk = [epoch]
            single_url = requests.Request(
                "GET", HORIZONS_API, params=tlist_params(chunk)
            ).prepare().url or ""
            if len(single_url) > HORIZONS_MAX_URL_LENGTH:
                raise ValueError(
                    "A single Horizons TLIST epoch exceeds the configured URL-length limit"
                )
        if chunk:
            request_params.append(tlist_params(chunk))

    all_positions: list[list[float]] = []
    all_velocities: list[list[float]] = []
    signatures = []
    for params in request_params:
        response = client.get(HORIZONS_API, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            raise RuntimeError(f"JPL Horizons error for target {target}: {payload['error']}")
        result = payload.get("result")
        if not isinstance(result, str) or "$$SOE" not in result or "$$EOE" not in result:
            raise ValueError(f"Incomplete Horizons vector response for target {target}")
        block = result.split("$$SOE", 1)[1].split("$$EOE", 1)[0]
        p_matches = list(_VECTOR_RE.finditer(block))
        v_matches = list(_VELOCITY_RE.finditer(block))
        expected_count = (
            len(epochs) if "START_TIME" in params else
            len(params["TLIST"].strip("'").split(","))
        )
        if len(p_matches) != expected_count or len(v_matches) != expected_count:
            raise ValueError(
                f"Horizons returned {len(p_matches)} positions and {len(v_matches)} velocities "
                f"for {expected_count} requested epochs (target {target})"
            )
        all_positions.extend(
            [[float(x) * 1000.0 for x in match.groups()] for match in p_matches]
        )
        all_velocities.extend(
            [[float(x) * 1000.0 for x in match.groups()] for match in v_matches]
        )
        signatures.append(payload.get("signature"))

    if len(all_positions) != len(epochs) or len(all_velocities) != len(epochs):
        raise ValueError(
            f"Horizons returned {len(all_positions)} states for {len(epochs)} epochs "
            f"(target {target})"
        )
    return np.asarray(all_positions), np.asarray(all_velocities), {
        "target": str(target),
        "query_parameters": request_params[0] if len(request_params) == 1 else {
            "chunks": request_params
        },
        "signature": signatures[0] if len(signatures) == 1 else signatures,
    }


def _load_ledger(ledger_path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    document = json.loads(ledger_path.read_text(encoding="utf-8"))
    particles = sorted(document["particles"], key=lambda item: int(item["index"]))
    names = tuple(str(item["name"]) for item in particles)
    masses = np.asarray([float(item["mass_kg"]) for item in particles], dtype=np.float64)
    if not names or np.any(~np.isfinite(masses)) or np.any(masses < 0):
        raise ValueError(f"Invalid particle metadata in {ledger_path}")
    return names, masses


def _read_run(trajectory_path: Path, ledger_path: Path, dt_s: float) -> RunRecord:
    from ..iotools import TrajectoryManager

    reader = TrajectoryManager(str(trajectory_path))
    try:
        reader.open_for_read()
        if reader.velocities is None:
            raise ValueError(f"Trajectory {trajectory_path} does not contain velocities")
        if reader.flags & reader.FLAG_DYN:
            raise ValueError("Solar-system validation currently requires a fixed particle table")
        positions = np.asarray(reader.positions, dtype=np.float64).copy()
        velocities = np.asarray(reader.velocities, dtype=np.float64).copy()
        dt_frame = float(reader.dt_frame)
    finally:
        if reader.f is not None:
            reader.f.close()
    names, masses = _load_ledger(ledger_path)
    if positions.shape[1] != len(names) or velocities.shape != positions.shape:
        raise ValueError("TRJX particle count does not match ledger particle metadata")
    times = np.arange(len(positions), dtype=np.float64) * dt_frame
    if not math.isclose(dt_frame, dt_s * round(dt_frame / dt_s), rel_tol=0, abs_tol=1e-8):
        raise ValueError("TRJX frame interval is inconsistent with requested integration step")
    return RunRecord(dt_s, trajectory_path, ledger_path, times, positions, velocities, names, masses)


def _energy_momentum(record: RunRecord, G: float) -> dict[str, np.ndarray]:
    r = record.positions_m
    v = record.velocities_m_s
    m = record.masses_kg
    kinetic = 0.5 * np.sum(m[None, :] * np.sum(v * v, axis=2), axis=1)
    potential = np.zeros(len(r), dtype=np.float64)
    for i in range(len(m) - 1):
        delta = r[:, i + 1 :, :] - r[:, i : i + 1, :]
        distance = np.linalg.norm(delta, axis=2)
        pair_mu = G * m[i] * m[i + 1 :]
        potential -= np.sum(pair_mu[None, :] / distance, axis=1)
    energy = kinetic + potential
    momentum = np.sum(m[None, :, None] * v, axis=1)
    momentum_scale = float(np.sum(m * np.linalg.norm(v[0], axis=1)))
    energy_scale = max(abs(float(energy[0])), np.finfo(float).tiny)
    return {
        "energy_j": energy,
        "relative_energy_drift": np.abs(energy - energy[0]) / energy_scale,
        "momentum_kg_m_s": momentum,
        "relative_momentum_drift": np.linalg.norm(momentum - momentum[0], axis=1)
        / max(momentum_scale, np.finfo(float).tiny),
    }


def _orbital_elements(r: np.ndarray, v: np.ndarray, mu: float) -> dict[str, float]:
    rn = float(np.linalg.norm(r))
    vn2 = float(np.dot(v, v))
    h = np.cross(r, v)
    hn = float(np.linalg.norm(h))
    evec = np.cross(v, h) / mu - r / rn
    eccentricity = float(np.linalg.norm(evec))
    specific_energy = 0.5 * vn2 - mu / rn
    semimajor = math.inf if abs(specific_energy) < 1e-30 else -mu / (2.0 * specific_energy)
    inclination = math.degrees(math.acos(np.clip(h[2] / max(hn, 1e-300), -1.0, 1.0)))
    return {
        "semimajor_axis_m": semimajor,
        "eccentricity": eccentricity,
        "inclination_deg": inclination,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _make_plots(output_dir: Path, error_rows: list[dict[str, Any]], drift_by_dt: dict[str, dict[str, np.ndarray]], times_days: np.ndarray) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    created = []
    for metric, ylabel, filename in (
        ("position_error_m", "Position error [m]", "position_error.png"),
        ("velocity_error_m_s", "Velocity error [m/s]", "velocity_error.png"),
    ):
        fig, ax = plt.subplots(figsize=(11, 6))
        for dt_label in sorted({row["dt_s"] for row in error_rows}):
            subset = [row for row in error_rows if row["dt_s"] == dt_label]
            # Keep the largest planetary error at each checkpoint for a compact overview.
            by_time: dict[float, float] = {}
            for row in subset:
                t = float(row["time_days"])
                by_time[t] = max(by_time.get(t, 0.0), float(row[metric]))
            xs = sorted(by_time)
            ax.plot(xs, [by_time[x] for x in xs], marker=".", label=f"dt={dt_label:g} s")
        ax.set_xlabel("Elapsed time [days]")
        ax.set_ylabel(ylabel + " (maximum over bodies)")
        ax.set_yscale("symlog", linthresh=1e-6 if metric == "velocity_error_m_s" else 1.0)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)
        created.append(filename)

    fig, ax = plt.subplots(figsize=(11, 6))
    for dt_label, drift in sorted(drift_by_dt.items()):
        ax.plot(times_days, drift["relative_energy_drift"], label=f"Energy dt={dt_label} s")
    ax.set_xlabel("Elapsed time [days]")
    ax.set_ylabel("Relative energy drift")
    ax.set_yscale("symlog", linthresh=1e-16)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "energy_drift.png", dpi=150)
    plt.close(fig)
    created.append("energy_drift.png")

    fig, ax = plt.subplots(figsize=(11, 6))
    for dt_label, drift in sorted(drift_by_dt.items()):
        ax.plot(times_days, drift["relative_momentum_drift"], label=f"dt={dt_label} s")
    ax.set_xlabel("Elapsed time [days]")
    ax.set_ylabel("Relative momentum drift")
    ax.set_yscale("symlog", linthresh=1e-16)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "momentum_drift.png", dpi=150)
    plt.close(fig)
    created.append("momentum_drift.png")
    return created


def validate_solar_system(
    definition: SolarSystemDefinition,
    *,
    output_dir: str | Path = "solar_system_validation",
    duration_days: float = 35.0,
    output_interval_days: float = 1.0,
    timestep_seconds: Sequence[float] = (300.0, 150.0, 75.0),
    session=None,
    timeout: float = 30.0,
    b_verbose: bool = True,
) -> dict[str, Any]:
    """Run timestep-convergence simulations and compare TRJX frames to Horizons.

    Each timestep run starts from the same ``SolarSystemDefinition`` and writes
    float64 positions/velocities to TRJX.  Output frames are emitted at the same
    elapsed-time interval for every run.  Horizons is queried once per body for
    the complete set of output epochs.

    The report includes absolute and heliocentric-relative state errors,
    Earth--Moon relative-position error, Newtonian energy/momentum drift, and
    final-state differences between timestep runs.  This is a point-mass
    Newtonian baseline comparison; discrepancies with Horizons also include
    physical-model differences (e.g. relativistic and small-body perturbations).
    """
    from ..main_simulator import main_simulator

    duration_days = float(duration_days)
    output_interval_days = float(output_interval_days)
    dts = tuple(float(x) for x in timestep_seconds)
    if not math.isfinite(duration_days) or duration_days <= 0:
        raise ValueError("duration_days must be positive and finite")
    if not math.isfinite(output_interval_days) or output_interval_days <= 0:
        raise ValueError("output_interval_days must be positive and finite")
    if not dts or any(not math.isfinite(x) or x <= 0 for x in dts):
        raise ValueError("timestep_seconds must contain positive finite values")
    if len(set(dts)) != len(dts):
        raise ValueError("timestep_seconds must not contain duplicates")

    seconds_per_day = 86400.0
    duration_s = duration_days * seconds_per_day
    interval_s = output_interval_days * seconds_per_day
    n_output_intervals = round(duration_s / interval_s)
    if not math.isclose(n_output_intervals * interval_s, duration_s, rel_tol=0, abs_tol=1e-6):
        raise ValueError("duration_days must be an integer multiple of output_interval_days")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs: dict[str, RunRecord] = {}
    for dt in dts:
        steps_per_frame = round(interval_s / dt)
        if steps_per_frame <= 0 or not math.isclose(steps_per_frame * dt, interval_s, rel_tol=0, abs_tol=1e-7):
            raise ValueError(
                f"output interval {interval_s:g} s must be divisible by timestep {dt:g} s"
            )
        run_dir = output_dir / f"dt_{dt:g}s"
        run_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = run_dir / "solar_system.trjx"
        ledger_path = run_dir / "solar_system.ledger.json"
        if b_verbose:
            print(f"\nSolar-system validation: dt={dt:g} s, {n_output_intervals} output intervals")
        main_simulator(
            **definition.build_kwargs(),
            run_parameters={
                "dt": dt,
                "Nframes": n_output_intervals,
                "steps_per_frame": steps_per_frame,
                "write positions": True,
                "write velocities": True,
                "write masses": False,
                "trajectory precision": "float64",
                "trajectory_batch_frames": 8,
            },
            coordinate_frame="ssb_icrf",
            bWriteTrajectory=True,
            trajectory_filename=str(trajectory_path),
            ledger_filename=str(ledger_path),
            bVerbose=b_verbose,
            return_details=True,
        )
        runs[f"{dt:g}"] = _read_run(trajectory_path, ledger_path, dt)

    first = next(iter(runs.values()))
    names = first.names
    if any(run.names != names for run in runs.values()):
        raise ValueError("Particle ordering changed between timestep runs")
    for run in runs.values():
        if not np.allclose(first.times_s, run.times_s, rtol=0.0, atol=1e-8):
            raise ValueError("Timestep runs do not share the same output epochs")
    times_s = first.times_s
    if len(times_s) != n_output_intervals + 1:
        raise ValueError("Unexpected TRJX frame count; expected initial frame plus each output interval")

    body_names = [name for name in definition.initial_conditions if name in names]
    if not body_names:
        raise ValueError("No ephemeris bodies found in the simulator particle table")
    particle_indices = {name: names.index(name) for name in body_names}
    # load_solar_system normalizes topology descriptors for the simulator, but
    # retains the exact Horizons target IDs in the definition's provenance.
    target_by_name = {
        str(item["body"]): str(item["target"])
        for item in definition.metadata.get("targets", [])
        if "body" in item and "target" in item
    }
    missing_targets = [name for name in body_names if name not in target_by_name]
    if missing_targets:
        raise ValueError(
            "SolarSystemDefinition metadata is missing Horizons target IDs for: "
            + ", ".join(missing_targets)
        )

    epoch0 = float(definition.metadata["epoch_tdb_jd"])
    epochs_jd = epoch0 + times_s / seconds_per_day
    references: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    query_records = []
    for name in body_names:
        target = target_by_name[name]
        ref_r, ref_v, query_record = _query_horizons_series(
            target, epochs_jd, session=session, timeout=timeout
        )
        references[name] = (ref_r, ref_v)
        query_records.append({"body": name, **query_record})

    error_rows: list[dict[str, Any]] = []
    run_summaries: dict[str, Any] = {}
    body_error_summaries: dict[str, dict[str, Any]] = {}
    drift_by_dt: dict[str, dict[str, np.ndarray]] = {}
    G = float(definition.universe_constants["G"])
    for dt_label, run in runs.items():
        drift = _energy_momentum(run, G)
        drift_by_dt[dt_label] = drift
        run_summaries[dt_label] = {
            "dt_s": run.dt_s,
            "trajectory": str(run.trajectory_path),
            "ledger": str(run.ledger_path),
            "frame_count": len(run.times_s),
            "max_relative_energy_drift": float(np.max(drift["relative_energy_drift"])),
            "max_relative_momentum_drift": float(np.max(drift["relative_momentum_drift"])),
        }
        for body in body_names:
            idx = particle_indices[body]
            ref_r, ref_v = references[body]
            dr = run.positions_m[:, idx, :] - ref_r
            dv = run.velocities_m_s[:, idx, :] - ref_v
            position_error = np.linalg.norm(dr, axis=1)
            velocity_error = np.linalg.norm(dv, axis=1)
            if body != "Sun" and "Sun" in particle_indices:
                orbital_scale = np.linalg.norm(ref_r - references["Sun"][0], axis=1)
            else:
                orbital_scale = np.full(len(times_s), np.nan)
            relative_error = position_error / np.maximum(orbital_scale, 1.0)
            body_error_summaries.setdefault(dt_label, {})[body] = {
                "max_position_error_m": float(np.max(position_error)),
                "final_position_error_m": float(position_error[-1]),
                "max_velocity_error_m_s": float(np.max(velocity_error)),
                "final_velocity_error_m_s": float(velocity_error[-1]),
                "initial_position_error_m": float(position_error[0]),
                "initial_velocity_error_m_s": float(velocity_error[0]),
            }
            for frame_index, time_s in enumerate(times_s):
                error_rows.append({
                    "dt_s": run.dt_s,
                    "time_days": float(time_s / seconds_per_day),
                    "body": body,
                    "position_error_m": float(position_error[frame_index]),
                    "velocity_error_m_s": float(velocity_error[frame_index]),
                    "relative_heliocentric_position_error": float(relative_error[frame_index]),
                })

        # A separate relative Earth-Moon metric avoids confusing common SSB motion
        # with the quality of the lunar orbit.
        if "Earth" in particle_indices and "Moon" in particle_indices:
            e_idx, m_idx = particle_indices["Earth"], particle_indices["Moon"]
            ref_rel = references["Moon"][0] - references["Earth"][0]
            sim_rel = run.positions_m[:, m_idx, :] - run.positions_m[:, e_idx, :]
            rel_error = np.linalg.norm(sim_rel - ref_rel, axis=1)
            for frame_index, time_s in enumerate(times_s):
                error_rows.append({
                    "dt_s": run.dt_s,
                    "time_days": float(time_s / seconds_per_day),
                    "body": "Moon_relative_to_Earth",
                    "position_error_m": float(rel_error[frame_index]),
                    "velocity_error_m_s": float(np.linalg.norm(
                        (run.velocities_m_s[frame_index, m_idx] - run.velocities_m_s[frame_index, e_idx])
                        - (references["Moon"][1][frame_index] - references["Earth"][1][frame_index])
                    )),
                    "relative_heliocentric_position_error": float(
                        rel_error[frame_index] / max(np.linalg.norm(ref_rel[frame_index]), 1.0)
                    ),
                })

    _write_csv(output_dir / "state_errors.csv", error_rows)

    convergence_rows = []
    baseline_label = f"{max(dts):g}"
    baseline = runs[baseline_label]
    for dt_label, run in runs.items():
        for body in body_names:
            idx = particle_indices[body]
            delta_r = run.positions_m[-1, idx] - baseline.positions_m[-1, idx]
            delta_v = run.velocities_m_s[-1, idx] - baseline.velocities_m_s[-1, idx]
            convergence_rows.append({
                "dt_s": run.dt_s,
                "reference_dt_s": baseline.dt_s,
                "body": body,
                "final_position_difference_m": float(np.linalg.norm(delta_r)),
                "final_velocity_difference_m_s": float(np.linalg.norm(delta_v)),
            })
    _write_csv(output_dir / "timestep_convergence.csv", convergence_rows)

    orbital_rows = []
    for body in body_names:
        if body == "Sun" or body not in particle_indices:
            continue
        idx = particle_indices[body]
        mu_body = G * (first.masses_kg[particle_indices["Sun"]] + first.masses_kg[idx])
        for label, run in (("initial", first), ("final", first)):
            state_index = 0 if label == "initial" else -1
            r_rel = run.positions_m[state_index, idx] - run.positions_m[state_index, particle_indices["Sun"]]
            v_rel = run.velocities_m_s[state_index, idx] - run.velocities_m_s[state_index, particle_indices["Sun"]]
            elements = _orbital_elements(r_rel, v_rel, mu_body)
            orbital_rows.append({"body": body, "epoch": label, **elements})
    _write_csv(output_dir / "orbital_elements.csv", orbital_rows)

    plot_files = _make_plots(output_dir, error_rows, drift_by_dt, times_s / seconds_per_day)
    report = {
        "schema": "satellitic.solar_system_validation",
        "schema_version": 1,
        "reference": {
            "provider": "JPL Horizons API",
            "epoch_tdb_jd": epoch0,
            "frame": "ICRF",
            "origin": "Solar System Barycenter",
            "time_scale": "TDB",
            "vector_correction": "NONE",
            "ephemeris_solution": "service-selected; not explicitly pin-able through this API",
        },
        "configuration": {
            "duration_days": duration_days,
            "output_interval_days": output_interval_days,
            "timestep_seconds": list(dts),
            "coordinate_frame": "ssb_icrf",
            "integrator": "velocity-Verlet",
            "gravity_model": "Newtonian point-mass baseline (plus any enabled simulator corrections)",
        },
        "runs": run_summaries,
        "body_error_summary": body_error_summaries,
        "horizons_queries": query_records,
        "files": ["state_errors.csv", "timestep_convergence.csv", "orbital_elements.csv", *plot_files],
        "interpretation": [
            "Horizons state residuals combine numerical integration error and differences between the simulator's force model and the Horizons ephemeris solution.",
            "Timestep convergence isolates the timestep-sensitive part of the numerical error; the coarsest run is used as the comparison baseline in timestep_convergence.csv.",
            "Energy and momentum drift are internal Newtonian point-mass conservation diagnostics, not direct measures of agreement with Horizons. If additional non-point-mass or non-conservative forces are enabled, the reported point-mass energy is not the complete conserved energy.",
            "The relative Earth-Moon row measures lunar-orbit error after subtracting common barycentric motion.",
            "Orbital-element inclinations in orbital_elements.csv are measured relative to the ICRF XY plane, not the ecliptic plane.",
        ],
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    report["output_dir"] = str(output_dir)
    return report


__all__ = ["validate_solar_system"]
