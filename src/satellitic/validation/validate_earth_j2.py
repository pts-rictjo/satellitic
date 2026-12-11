#!/usr/bin/env python3
"""Validate the simulator's Earth J2 perturbation using orbital-plane precession.

The test runs the same three initially circular Earth-centred orbits twice:
(1) spherical Earth (all zonal coefficients zero), and (2) J2-only Earth.
It uses the public ``main_simulator`` path and reads the resulting TRJX files
through ``TrajectoryManager``.  No Horizons request is required.

Default cases: 700 km altitude, inclinations 30/90/120 deg, 10 days, dt=10 s.
The current DictSatellites generator defines its orbital elements relative to
its +Z axis.  This validator therefore explicitly checks that the configured
Earth spin axis is aligned with inertial +Z before interpreting inclination
and RAAN.

The generator creates circular orbits.  RAAN is well-defined and is tested;
argument of perigee is not defined for a circular orbit and is intentionally
not reported.  The test also isolates J2 from J3/J4, third-body perturbations,
SRP and tesseral terms.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


def analytical_raan_rate_rad_s(mu_m3_s2: float, radius_m: float, j2: float,
                               semimajor_axis_m: float, eccentricity: float,
                               inclination_rad: float) -> float:
    """First-order secular J2 nodal rate for mean Keplerian elements."""
    a = float(semimajor_axis_m)
    e = float(eccentricity)
    p = a * (1.0 - e * e)
    mean_motion = math.sqrt(float(mu_m3_s2) / a**3)
    return (
        -1.5 * mean_motion * float(j2)
        * (float(radius_m) / p) ** 2
        * math.cos(float(inclination_rad))
    )


def orbital_plane_elements(r: np.ndarray, v: np.ndarray,
                           spin_axis: np.ndarray, mu_m3_s2: float) -> tuple[float, float, float]:
    """Return inclination [rad], RAAN [rad], and eccentricity from r/v."""
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    k = np.asarray(spin_axis, dtype=np.float64)
    k /= np.linalg.norm(k)
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)
    if h_norm == 0.0:
        raise ValueError("Cannot determine orbital plane from zero angular momentum")
    h_hat = h / h_norm
    inclination = math.acos(float(np.clip(np.dot(h_hat, k), -1.0, 1.0)))
    node = np.cross(k, h_hat)
    node_norm = np.linalg.norm(node)
    if node_norm < 1e-12:
        raise ValueError("RAAN is undefined for an equatorial orbit")
    node /= node_norm
    raan = math.atan2(float(node[1]), float(node[0]))
    eccentricity_vector = np.cross(v, h) / float(mu_m3_s2) - r / np.linalg.norm(r)
    eccentricity = float(np.linalg.norm(eccentricity_vector))
    return inclination, raan, eccentricity


def _wait_for_stable_file(path: Path, timeout_s: float = 5.0) -> None:
    """Block until ``path`` exists, is non-empty, and has stopped growing.

    The simulator may return from ``main_simulator`` while a batched
    trajectory writer still holds the last frame in a buffer.  We poll the
    file size until it is stable for two consecutive checks.
    """
    import time

    deadline = time.monotonic() + timeout_s
    last_size = -1
    stable_count = 0
    while time.monotonic() < deadline:
        if path.exists():
            size = path.stat().st_size
            if size > 0 and size == last_size:
                stable_count += 1
                if stable_count >= 2:
                    return
            else:
                stable_count = 0
            last_size = size
        time.sleep(0.05)
    raise RuntimeError(f"Trajectory file {path} did not become stable within {timeout_s}s")


def _read_trjx(path: Path, ledger_path: Path):
    """Read a TRJX trajectory and the companion ledger.

    Defensive ordering: validate the file exists and is non-empty *before*
    constructing ``TrajectoryManager``, because its ``__init__`` parses the
    header immediately (``self.N = len(particle_types)``) and will raise
    ``TypeError: object of type 'NoneType' has no len()`` if the file is
    missing, empty, or truncated.
    """
    from satellitic_local.iotools import TrajectoryManager

    path = Path(path)
    ledger_path = Path(ledger_path)

    if not path.exists():
        raise FileNotFoundError(f"Trajectory file does not exist: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Trajectory file is empty (0 bytes): {path}")
    if not ledger_path.exists():
        raise FileNotFoundError(f"Ledger file does not exist: {ledger_path}")

    _wait_for_stable_file(path)

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    particles = sorted(ledger["particles"], key=lambda item: int(item["index"]))
    names = [str(item["name"]) for item in particles]

    # Resolve the central object's particle name (index -1 in the ledger
    # corresponds to ``inertial_origin``; we look it up so the caller does not
    # have to assume "Earth" is a particle name).
    central_name = "inertial_origin"
    for item in particles:
        if int(item["index"]) < 0:
            central_name = str(item["name"])
            break

    reader = TrajectoryManager(str(path))
    try:
        reader.open_for_read()
        if getattr(reader, "velocities", None) is None:
            raise RuntimeError(f"Trajectory has no velocities: {path}")
        positions = np.asarray(reader.positions, dtype=np.float64).copy()
        velocities = np.asarray(reader.velocities, dtype=np.float64).copy()
        dt_frame = float(reader.dt_frame)
    finally:
        try:
            if getattr(reader, "f", None) is not None:
                reader.f.close()
        except Exception:
            pass

    if positions.ndim != 3 or positions.shape[2] != 3:
        raise RuntimeError(
            f"Unexpected positions shape {positions.shape} in {path}; "
            "expected (n_frames, n_particles, 3)"
        )
    if positions.shape[1] != len(names):
        raise RuntimeError(
            f"TRJX particle count ({positions.shape[1]}) does not match "
            f"ledger ({len(names)}) for {path}"
        )
    return names, positions, velocities, dt_frame, central_name


def _run_case(*, output_dir: Path, j2_enabled: bool, duration_days: float,
              dt_s: float, output_interval_s: float, altitude_km: float,
              mu: float, radius: float, mass: float, j2: float, spin_axis: np.ndarray,
              inclinations_deg: tuple[float, ...], b_verbose: bool):
    from satellitic_local.constants import celestial_types
    from satellitic_local.main_simulator import main_simulator

    case_name = "j2_on" if j2_enabled else "j2_off"
    case_dir = output_dir / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = case_dir / "earth_j2.trjx"
    ledger_path = case_dir / "earth_j2.ledger.json"

    # Remove stale outputs from a previous (possibly failed) run so the
    # trajectory reader cannot pick up a truncated or outdated file.
    for stale in (trajectory_path, ledger_path):
        if stale.exists():
            stale.unlink()

    satellite_groups = {
        f"inc{int(round(inc))}": [(float(altitude_km), 1, 1, float(inc), 0.0)]
        for inc in inclinations_deg
    }
    zonals = {2: float(j2)} if j2_enabled else {2: 0.0}
    celestial = {
        "Earth": {
            "mu_m3_s2": float(mu),
            "radius_m": float(radius),
            "zonal_harmonics": zonals,
            "spin_axis": np.asarray(spin_axis, dtype=float).tolist(),
        }
    }
    topology = {
        "Earth": [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            float(mass),
            float(radius),
            celestial_types["Planet"],
        ]
    }
    duration_s = float(duration_days) * 86400.0
    n_frames = int(round(duration_s / output_interval_s))
    steps_per_frame = int(round(output_interval_s / dt_s))
    if not math.isclose(n_frames * output_interval_s, duration_s, abs_tol=1e-6):
        raise ValueError("duration_days must be divisible by output_interval_s")
    if not math.isclose(steps_per_frame * dt_s, output_interval_s, abs_tol=1e-8):
        raise ValueError("output_interval_s must be divisible by dt_s")

    details = main_simulator(
        system_topology=topology,
        celestial_constants=celestial,
        satellite_topology={"Earth": satellite_groups},
        run_parameters={
            "dt": float(dt_s),
            "Nframes": n_frames,
            "steps_per_frame": steps_per_frame,
            "write positions": True,
            "write velocities": True,
            "write masses": False,
            "trajectory precision": "float64",
            # Write each frame immediately so the file is complete (and
            # flushed) by the time ``main_simulator`` returns.
            "trajectory_batch_frames": 1,
            "mass_rule": "max",
            "mass_epsilon": 1e-12,
        },
        coordinate_frame="inertial",
        bWriteTrajectory=True,
        trajectory_filename=str(trajectory_path),
        ledger_filename=str(ledger_path),
        bVerbose=b_verbose,
        return_details=True,
    )

    # If main_simulator returned a live trajectory handle, prefer closing it
    # before re-opening by path (some simulator paths keep the handle open).
    _close_returned_handle(details)

    names, positions, velocities, frame_dt, central_name = _read_trjx(
        trajectory_path, ledger_path
    )
    return {
        "case": case_name,
        "names": names,
        "central_name": central_name,
        "positions": positions,
        "velocities": velocities,
        "times_s": np.arange(len(positions), dtype=np.float64) * frame_dt,
        "trajectory": str(trajectory_path),
        "ledger": str(ledger_path),
    }


def _close_returned_handle(details: Any) -> None:
    """Best-effort close of any file handle embedded in ``return_details``."""
    if details is None:
        return
    candidates = []
    if isinstance(details, dict):
        for key in ("trajectory_manager", "trajectory", "writer", "handle"):
            candidates.append(details.get(key))
    for candidate in candidates:
        if candidate is None:
            continue
        f = getattr(candidate, "f", None)
        try:
            if f is not None:
                f.close()
        except Exception:
            pass


def validate_earth_j2(*, output_dir: str | Path = "earth_j2_validation",
                      duration_days: float = 10.0, dt_s: float = 10.0,
                      output_interval_s: float = 600.0,
                      altitude_km: float = 700.0,
                      inclinations_deg: tuple[float, ...] = (30.0, 90.0, 120.0),
                      b_verbose: bool = True) -> dict[str, Any]:
    """Run J2-off/on comparison and write CSV, JSON and plots."""
    constants_path = (
        Path(__file__).resolve().parents[1]
        / "src" / "satellitic" / "planets" / "earth_constants.json"
    )
    constants_document = json.loads(constants_path.read_text(encoding="utf-8"))
    earth_constants = constants_document["bodies"]["Earth"]
    mu = float(earth_constants["mu_m3_s2"])
    radius = float(earth_constants["radius_m"])
    j2 = float(earth_constants.get("zonal_harmonics", {}).get("2", earth_constants.get("J2", 0.0)))
    gravitational_constant = float(constants_document.get("G_m3_kg_s2", 6.67430e-11))
    mass = mu / gravitational_constant
    spin_axis = np.asarray(earth_constants.get("spin_axis", [0.0, 0.0, 1.0]), dtype=np.float64)
    spin_axis /= np.linalg.norm(spin_axis)
    if not np.allclose(spin_axis, [0.0, 0.0, 1.0], rtol=0.0, atol=1e-10):
        raise ValueError(
            "The current DictSatellites initial-state generator defines orbit "
            "inclinations relative to inertial +Z, but this Earth profile's "
            f"spin_axis is {spin_axis.tolist()}. Align the test frame or rotate "
            "the generated states before using this validator."
        )

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    on = _run_case(
        output_dir=output_dir, j2_enabled=True, duration_days=duration_days,
        dt_s=dt_s, output_interval_s=output_interval_s, altitude_km=altitude_km,
        mu=mu, radius=radius, mass=mass, j2=j2, spin_axis=spin_axis,
        inclinations_deg=inclinations_deg, b_verbose=b_verbose,
    )
    off = _run_case(
        output_dir=output_dir, j2_enabled=False, duration_days=duration_days,
        dt_s=dt_s, output_interval_s=output_interval_s, altitude_km=altitude_km,
        mu=mu, radius=radius, mass=mass, j2=j2, spin_axis=spin_axis,
        inclinations_deg=inclinations_deg, b_verbose=b_verbose,
    )
    if on["names"] != off["names"]:
        raise RuntimeError("J2-on and J2-off particle ordering differs")
    if not np.allclose(on["times_s"], off["times_s"], rtol=0.0, atol=1e-9):
        raise RuntimeError("J2-on and J2-off output epochs differ")

    if False:
        central_name = on["central_name"]
        try:
            earth_idx = on["names"].index(central_name)
        except ValueError as exc:
            raise RuntimeError(
                f"Central object {central_name!r} not found in trajectory names "
                f"{on['names']}"
            ) from exc
    else:
        earth_name = "Earth"
        central_name = earth_name
        try:
            earth_idx = on["names"].index(earth_name)
        except ValueError as exc:
            raise RuntimeError(
                f"Central body {earth_name!r} not found in trajectory names "
                f"{on['names']}; the validator expects Earth as a particle in the "
                f"ledger topology."
            ) from exc

    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for inc in inclinations_deg:
        sat_name = f"inc{int(round(inc))}0"
        if sat_name not in on["names"]:
            raise RuntimeError(
                f"Could not find generated satellite {sat_name!r}; "
                f"names={on['names']}"
            )
        sat_idx = on["names"].index(sat_name)
        rel_r_on = on["positions"][:, sat_idx, :] - on["positions"][:, earth_idx, :]
        rel_v_on = on["velocities"][:, sat_idx, :] - on["velocities"][:, earth_idx, :]
        rel_r_off = off["positions"][:, sat_idx, :] - off["positions"][:, earth_idx, :]
        rel_v_off = off["velocities"][:, sat_idx, :] - off["velocities"][:, earth_idx, :]

        elements_on = [
            orbital_plane_elements(r, v, spin_axis, mu)
            for r, v in zip(rel_r_on, rel_v_on)
        ]
        elements_off = [
            orbital_plane_elements(r, v, spin_axis, mu)
            for r, v in zip(rel_r_off, rel_v_off)
        ]
        inc_on = np.asarray([x[0] for x in elements_on])
        raan_on = np.unwrap(np.asarray([x[1] for x in elements_on]))
        ecc_on = np.asarray([x[2] for x in elements_on])
        raan_off = np.unwrap(np.asarray([x[1] for x in elements_off]))
        times = on["times_s"]

        measured_rate = float(np.polyfit(times, raan_on, 1)[0])
        measured_off_rate = float(np.polyfit(times, raan_off, 1)[0])
        a0 = float(np.linalg.norm(rel_r_on[0]))
        e0 = float(ecc_on[0])
        expected_rate = analytical_raan_rate_rad_s(
            mu, radius, j2, a0, e0, math.radians(float(inc))
        )
        expected_deg_day = math.degrees(expected_rate) * 86400.0
        measured_deg_day = math.degrees(measured_rate) * 86400.0
        off_deg_day = math.degrees(measured_off_rate) * 86400.0
        rate_error = measured_deg_day - expected_deg_day
        relative_rate_error = (
            abs(rate_error / expected_deg_day) if abs(expected_deg_day) > 1e-9 else None
        )
        summaries[str(inc)] = {
            "satellite": sat_name,
            "initial_semimajor_axis_m": a0,
            "initial_eccentricity": e0,
            "initial_inclination_deg": math.degrees(float(inc_on[0])),
            "analytical_j2_raan_rate_deg_day": expected_deg_day,
            "measured_j2_on_raan_rate_deg_day": measured_deg_day,
            "measured_j2_off_raan_rate_deg_day": off_deg_day,
            "j2_on_rate_error_deg_day": rate_error,
            "relative_rate_error": relative_rate_error,
            "final_raan_change_j2_on_deg": math.degrees(float(raan_on[-1] - raan_on[0])),
            "final_raan_change_j2_off_deg": math.degrees(float(raan_off[-1] - raan_off[0])),
            "mean_eccentricity_j2_on": float(np.mean(ecc_on)),
        }
        for idx, time_s in enumerate(times):
            rows.append({
                "inclination_deg": float(inc),
                "time_days": float(time_s / 86400.0),
                "raan_j2_on_deg": math.degrees(float(raan_on[idx])),
                "raan_j2_off_deg": math.degrees(float(raan_off[idx])),
                "raan_j2_analytical_secular_deg": math.degrees(
                    expected_rate * time_s + raan_on[0]
                ),
                "inclination_j2_on_deg": math.degrees(float(inc_on[idx])),
                "eccentricity_j2_on": float(ecc_on[idx]),
                "earth_relative_position_difference_on_off_m": float(
                    np.linalg.norm(rel_r_on[idx] - rel_r_off[idx])
                ),
                "earth_relative_velocity_difference_on_off_m_s": float(
                    np.linalg.norm(rel_v_on[idx] - rel_v_off[idx])
                ),
            })

    csv_path = output_dir / "earth_j2_timeseries.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "model": "Earth J2-only perturbation; spherical reference has all zonal coefficients zero",
        "duration_days": float(duration_days),
        "integration_timestep_s": float(dt_s),
        "output_interval_s": float(output_interval_s),
        "altitude_km": float(altitude_km),
        "earth_mu_m3_s2": mu,
        "earth_equatorial_radius_m": radius,
        "earth_j2": j2,
        "earth_spin_axis_inertial": spin_axis.tolist(),
        "central_object": central_name,
        "integrator": "existing main_simulator velocity-Verlet path",
        "trajectory_reader": "existing TrajectoryManager TRJX reader",
        "limitations": [
            "The current DictSatellites generator creates circular initial orbits.",
            "Argument of perigee is undefined for circular orbits and is not tested.",
            "J2 is a one-way satellite perturbation in the current gravity kernel; the Earth receives no multipole reaction acceleration.",
            "This isolates J2: no J3/J4, tesseral terms, Sun/Moon perturbations, SRP or drag.",
            "The analytical secular rate uses first-order J2 theory and initial osculating elements; short-period terms remain in the measured series.",
        ],
        "cases": summaries,
        "outputs": {
            "timeseries_csv": str(csv_path),
            "j2_on_trajectory": on["trajectory"],
            "j2_off_trajectory": off["trajectory"],
        },
    }
    json_path = output_dir / "earth_j2_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        for inc in inclinations_deg:
            subset = [row for row in rows if row["inclination_deg"] == float(inc)]
            t = [row["time_days"] for row in subset]
            ax.plot(t, [row["raan_j2_on_deg"] for row in subset], label=f"{inc:g}° J2 on")
            ax.plot(t, [row["raan_j2_off_deg"] for row in subset],
                    linestyle="--", alpha=0.7, label=f"{inc:g}° J2 off")
            ax.plot(t, [row["raan_j2_analytical_secular_deg"] for row in subset],
                    linestyle=":", label=f"{inc:g}° analytical")
        ax.set_xlabel("Elapsed time [days]")
        ax.set_ylabel("Unwrapped RAAN [deg]")
        ax.set_title("Earth J2: simulated and analytical nodal precession")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2)
        fig.tight_layout()
        plot_path = output_dir / "earth_j2_raan_precession.png"
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)
        report["outputs"]["raan_plot"] = str(plot_path)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except ImportError:
        report["plot_note"] = (
            "matplotlib is not installed; CSV and JSON were still generated"
        )
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if b_verbose:
        print("\nEarth J2 validation summary (RAAN secular rates, deg/day)")
        print("inclination | analytical | simulated J2 on | simulated J2 off")
        for inc, item in summaries.items():
            print(
                f"{float(inc):10.1f} | {item['analytical_j2_raan_rate_deg_day']:10.5f} | "
                f"{item['measured_j2_on_raan_rate_deg_day']:15.5f} | "
                f"{item['measured_j2_off_raan_rate_deg_day']:16.5f}"
            )
        print(f"\nReport: {json_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="earth_j2_validation")
    parser.add_argument("--duration-days", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=10.0,
                        help="Integration timestep [s]")
    parser.add_argument("--output-interval", type=float, default=600.0,
                        help="TRJX output interval [s]")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    validate_earth_j2(
        output_dir=args.output_dir,
        duration_days=args.duration_days,
        dt_s=args.dt,
        output_interval_s=args.output_interval,
        b_verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
