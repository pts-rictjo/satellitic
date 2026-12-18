"""Read-only statistical and physical diagnostics for TRJ1/TRJX triplets.

The trajectory is streamed through :class:`TrajectorySource`; the binary
trajectory and its sidecars are never modified.  All reported coordinate and
velocity quantities are expressed in the trajectory's stored global frame.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .trajectory import TrajectorySource, TrajectoryError

G_SI = 6.674e-11  # matches satellitic.constants.constants_solar_system["G"]


def _finite_stats(values: np.ndarray) -> dict[str, float | int | None]:
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        return {"count": 0, "mean": None, "std": None, "skewness": None,
                "excess_kurtosis": None, "min": None, "max": None,
                "rms": None, "first": None, "last": None}
    mean = float(np.mean(x, dtype=np.float64))
    centered = x - mean
    variance = float(np.mean(centered * centered))
    std = math.sqrt(max(variance, 0.0))
    if std > 0.0:
        z = centered / std
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4) - 3.0)
    else:
        skew = kurt = 0.0
    return {
        "count": int(x.size), "mean": mean, "std": std,
        "skewness": skew, "excess_kurtosis": kurt,
        "min": float(np.min(x)), "max": float(np.max(x)),
        "rms": float(np.sqrt(np.mean(x * x))),
        "first": float(x[0]), "last": float(x[-1]),
    }


def _running_mean_diagnostics(times: np.ndarray, values: np.ndarray) -> dict[str, float | None]:
    t = np.asarray(times, dtype=np.float64)
    x = np.asarray(values, dtype=np.float64)
    good = np.isfinite(t) & np.isfinite(x)
    t, x = t[good], x[good]
    if not x.size:
        return {"initial_running_mean": None, "final_running_mean": None,
                "change": None, "linear_slope_per_s": None,
                "max_abs_deviation_from_final": None}
    running = np.cumsum(x, dtype=np.float64) / np.arange(1, x.size + 1)
    change = float(running[-1] - running[0])
    slope = 0.0
    if x.size > 1 and np.ptp(t) > 0:
        slope = float(np.polyfit(t - t[0], running, 1)[0])
    return {
        "initial_running_mean": float(running[0]),
        "final_running_mean": float(running[-1]),
        "change": change,
        "linear_slope_per_s": slope,
        "max_abs_deviation_from_final": float(np.max(np.abs(running - running[-1]))),
    }



class _VectorMomentAccumulator:
    """Memory-bounded per-column moments for frame x particle diagnostics."""
    def __init__(self, n_columns: int):
        self.n = np.zeros(n_columns, dtype=np.int64)
        self.origin = np.zeros(n_columns, dtype=np.float64)
        self.initialized = np.zeros(n_columns, dtype=bool)
        self.sums = [np.zeros(n_columns, dtype=np.longdouble) for _ in range(4)]
        self.minimum = np.full(n_columns, np.inf)
        self.maximum = np.full(n_columns, -np.inf)
        self.first = np.full(n_columns, np.nan)
        self.last = np.full(n_columns, np.nan)
        self.running_sum = np.zeros(n_columns, dtype=np.longdouble)
        self.running_first = np.full(n_columns, np.nan)
        self.running_last = np.full(n_columns, np.nan)
        self.running_min = np.full(n_columns, np.inf)
        self.running_max = np.full(n_columns, -np.inf)
        self.reg_t = np.zeros(n_columns, dtype=np.longdouble)
        self.reg_t2 = np.zeros(n_columns, dtype=np.longdouble)
        self.reg_y = np.zeros(n_columns, dtype=np.longdouble)
        self.reg_ty = np.zeros(n_columns, dtype=np.longdouble)

    def update(self, values: np.ndarray, times_s: np.ndarray) -> None:
        a = np.asarray(values, dtype=np.float64)
        times = np.asarray(times_s, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != self.n.size:
            raise ValueError("particle diagnostic batch has an unexpected shape")
        if times.shape != (a.shape[0],):
            raise ValueError("particle diagnostic timestamps do not match batch")
        for row, time_s in zip(a, times):
            good = np.isfinite(row)
            new = good & ~self.initialized
            self.origin[new] = row[new]
            self.first[new] = row[new]
            self.initialized[new] = True
            if not np.any(good):
                continue
            y = np.zeros_like(row, dtype=np.longdouble)
            y[good] = row[good].astype(np.longdouble) - self.origin[good].astype(np.longdouble)
            for k in range(4):
                self.sums[k] += y ** (k + 1)
            self.n[good] += 1
            self.minimum[good] = np.minimum(self.minimum[good], row[good])
            self.maximum[good] = np.maximum(self.maximum[good], row[good])
            self.last[good] = row[good]
            self.running_sum[good] += row[good].astype(np.longdouble)
            running = np.full(self.n.size, np.nan, dtype=np.float64)
            running[good] = np.asarray(self.running_sum[good] / self.n[good], dtype=np.float64)
            first_running = good & ~np.isfinite(self.running_first)
            self.running_first[first_running] = running[first_running]
            self.running_last[good] = running[good]
            self.running_min[good] = np.minimum(self.running_min[good], running[good])
            self.running_max[good] = np.maximum(self.running_max[good], running[good])
            t = np.longdouble(time_s)
            self.reg_t[good] += t
            self.reg_t2[good] += t*t
            self.reg_y[good] += running[good].astype(np.longdouble)
            self.reg_ty[good] += t*running[good].astype(np.longdouble)

    def reports(self) -> list[dict]:
        out = []
        for i, count in enumerate(self.n):
            if count == 0:
                empty = _finite_stats(np.asarray([], dtype=np.float64))
                empty["running_mean"] = {
                    "initial_running_mean": None, "final_running_mean": None,
                    "change": None, "linear_slope_per_s": None,
                    "max_abs_deviation_from_final": None,
                }
                out.append(empty)
                continue
            n = np.longdouble(count)
            m1, m2, m3, m4 = (s[i] / n for s in self.sums)
            mu2 = max(float(m2 - m1*m1), 0.0)
            mu3 = float(m3 - 3*m1*m2 + 2*m1**3)
            mu4 = float(m4 - 4*m1*m3 + 6*m1*m1*m2 - 3*m1**4)
            std = math.sqrt(mu2)
            skew = mu3 / std**3 if std else 0.0
            kurt = mu4 / std**4 - 3.0 if std else 0.0
            offset = np.longdouble(self.origin[i])
            mean = float(offset + m1)
            mean_square = float(m2 + 2*offset*m1 + offset*offset)
            out.append({
                "count": int(count), "mean": mean, "std": std,
                "skewness": float(skew), "excess_kurtosis": float(kurt),
                "min": float(self.minimum[i]), "max": float(self.maximum[i]),
                "rms": math.sqrt(max(mean_square, 0.0)),
                "first": float(self.first[i]), "last": float(self.last[i]),
                "running_mean": {
                    "initial_running_mean": float(self.running_first[i]),
                    "final_running_mean": float(self.running_last[i]),
                    "change": float(self.running_last[i] - self.running_first[i]),
                    "linear_slope_per_s": (
                        float((count*self.reg_ty[i] - self.reg_t[i]*self.reg_y[i]) /
                              (count*self.reg_t2[i] - self.reg_t[i]**2))
                        if count > 1 and count*self.reg_t2[i] > self.reg_t[i]**2 else 0.0
                    ),
                    "max_abs_deviation_from_final": float(max(
                        abs(self.running_min[i] - self.running_last[i]),
                        abs(self.running_max[i] - self.running_last[i]),
                    )),
                },
            })
        return out

def _particle_masses(source: TrajectorySource) -> np.ndarray | None:
    # The ledger is the authoritative physical-constant source and commonly
    # retains float64 masses even when the trajectory payload is float32.
    records = source.particles
    if len(records) == source.n_particles and all("mass_kg" in p for p in records):
        mass = np.asarray([float(p["mass_kg"]) for p in records], dtype=np.float64)
        if not np.all(np.isfinite(mass)) or np.any(mass < 0):
            raise TrajectoryError("Ledger mass_kg values must be finite and non-negative")
        return mass
    if source.masses is not None:
        mass = np.asarray(source.masses[0], dtype=np.float64)
        if not np.all(np.isfinite(mass)) or np.any(mass < 0):
            raise TrajectoryError("Trajectory mass field contains invalid values")
        for start in range(0, source.n_frames, 256):
            if not np.allclose(source.masses[start:start + 256], mass[None, :], rtol=1e-12, atol=0.0):
                raise TrajectoryError("Time-varying mass fields are not yet supported by total-energy diagnostics")
        return mass
    return None


def _potential_energy(positions: np.ndarray, masses: np.ndarray, *, block_size: int = 256) -> float:
    """Newtonian pair potential, evaluated in blocks to bound temporary memory."""
    n = len(masses)
    total = np.longdouble(0.0)
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        delta = positions[i0:i1, None, :] - positions[None, :, :]
        distance = np.linalg.norm(delta, axis=-1)
        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(n)[None, :]
        mask = cols > rows
        if np.any((distance == 0) & mask):
            raise TrajectoryError("Coincident particle positions make pair potential singular")
        pair = np.zeros_like(distance, dtype=np.float64)
        numerator = masses[i0:i1, None] * masses[None, :]
        np.divide(numerator, distance, out=pair, where=mask)
        total += np.sum(pair, dtype=np.longdouble)
    return float(-G_SI * total)


def analyze_trajectory(
    trajectory: str | Path,
    *,
    metadata: str | Path | None = None,
    ledger: str | Path | None = None,
    chunk_frames: int = 64,
    precision: str = "auto",
    include_particle_statistics: bool | None = None,
    include_energy: bool = False,
    max_energy_particles: int = 256,
) -> dict[str, Any]:
    """Generate a JSON-serializable diagnostics report for a trajectory triplet.

    ``include_energy`` computes exact Newtonian point-mass potential energy in
    O(N²) work per frame. For populations above ``max_energy_particles`` it is
    omitted with an explicit reason unless the caller raises that limit.
    """
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be >= 1")
    source = TrajectorySource(trajectory, metadata=metadata, ledger=ledger, precision=precision)
    if source.n_frames < 1:
        raise TrajectoryError("Trajectory contains no frames")
    times = np.arange(source.n_frames, dtype=np.float64) * source.dt_frame
    masses = _particle_masses(source)
    if include_particle_statistics is None:
        include_particle_statistics = source.n_particles <= 32
    kinetic_energy_enabled = bool(
        include_energy and masses is not None and np.sum(masses) > 0
    )
    energy_enabled = bool(
        kinetic_energy_enabled and source.n_particles <= max_energy_particles
    )
    energy_reason = None
    if not include_energy:
        energy_reason = "Energy diagnostics were not requested; pass include_energy=True to calculate them."
    elif masses is None:
        energy_reason = "Masses unavailable: neither TRJX mass field nor complete ledger mass_kg values were found."
    elif masses is not None and np.sum(masses) <= 0:
        energy_reason = "Total system mass is zero; physical energy diagnostics are undefined."
    elif source.n_particles > max_energy_particles:
        energy_reason = (f"Exact pair potential omitted for {source.n_particles} particles; "
                         f"configured limit is {max_energy_particles}.")

    # One-dimensional system-level histories are small (O(number of frames)).
    histories: dict[str, list[float]] = {}
    particle_accumulators = (
        {name: _VectorMomentAccumulator(source.n_particles)
         for name in ("position_radius_m", "speed_m_s", "acceleration_m_s2")}
        if include_particle_statistics else None
    )
    previous_velocity = None
    previous_time = None
    first_com = None

    for batch in source.iter_batches(chunk_frames):
        p = np.asarray(batch.positions_m, dtype=np.float64)
        v = batch.velocities_m_s
        if v is None:
            # Estimate velocity from the memory-mapped position field with a
            # one-frame overlap so chunk boundaries use central differences.
            idx = np.arange(batch.frame_start, batch.frame_stop)
            lo, hi = max(0, int(idx[0]) - 1), min(source.n_frames, int(idx[-1]) + 2)
            extended = np.asarray(source.positions[lo:hi], dtype=np.float64)
            ext_t = np.arange(lo, hi, dtype=np.float64) * source.dt_frame
            if len(ext_t) >= 2:
                ext_v = np.gradient(extended, ext_t, axis=0, edge_order=2 if len(ext_t) >= 3 else 1)
                v = ext_v[idx - lo]
            else:
                v = np.full_like(p, np.nan)
        else:
            v = np.asarray(v, dtype=np.float64)

        radius = np.linalg.norm(p, axis=-1)
        speed = np.linalg.norm(v, axis=-1)
        if particle_accumulators is not None:
            particle_accumulators["position_radius_m"].update(radius, batch.time_s)
            particle_accumulators["speed_m_s"].update(speed, batch.time_s)

        acceleration = np.full_like(v, np.nan)
        if previous_velocity is not None:
            acceleration[0] = (v[0] - previous_velocity) / source.dt_frame
        if len(v) > 1:
            acceleration[1:] = np.diff(v, axis=0) / source.dt_frame
        acceleration_magnitude = np.linalg.norm(acceleration, axis=-1)
        if particle_accumulators is not None:
            particle_accumulators["acceleration_m_s2"].update(acceleration_magnitude, batch.time_s)

        def frame_reduce(values, operation):
            result = []
            for row in np.asarray(values):
                finite = row[np.isfinite(row)]
                if not finite.size:
                    result.append(float("nan"))
                elif operation == "mean":
                    result.append(float(np.mean(finite)))
                elif operation == "max":
                    result.append(float(np.max(finite)))
                elif operation == "rms":
                    result.append(float(np.sqrt(np.mean(finite * finite))))
            return result

        for metric_name, data, operation in (
            ("mean_particle_position_radius_m", radius, "mean"),
            ("max_particle_position_radius_m", radius, "max"),
            ("mean_particle_speed_m_s", speed, "mean"),
            ("max_particle_speed_m_s", speed, "max"),
            ("rms_particle_speed_m_s", speed, "rms"),
            ("mean_particle_acceleration_m_s2", acceleration_magnitude, "mean"),
            ("max_particle_acceleration_m_s2", acceleration_magnitude, "max"),
        ):
            histories.setdefault(metric_name, []).extend(frame_reduce(data, operation))
        previous_velocity = v[-1].copy()

        if masses is not None and np.sum(masses) > 0:
            msum = float(np.sum(masses))
            com = np.sum(p * masses[None, :, None], axis=1) / msum
            comv = np.sum(v * masses[None, :, None], axis=1) / msum
            momentum = np.sum(v * masses[None, :, None], axis=1)
            angular = np.sum(np.cross(p, v * masses[None, :, None]), axis=1)
            kinetic = (0.5 * np.sum(masses[None, :] * np.sum(v * v, axis=-1), axis=1)
                       if kinetic_energy_enabled else None)
            vector_metrics = (
                ("center_of_mass_position", com, "m"),
                ("center_of_mass_velocity", comv, "m_s"),
                ("linear_momentum", momentum, "kg_m_s"),
                ("angular_momentum", angular, "kg_m2_s"),
            )
            for prefix, vector, unit in vector_metrics:
                for axis, component in zip("xyz", range(3)):
                    histories.setdefault(f"{prefix}_{axis}_{unit}", []).extend(
                        np.asarray(vector[:, component], dtype=float).tolist()
                    )
            for key, values in (
                ("center_of_mass_radius_m", np.linalg.norm(com, axis=1)),
                ("center_of_mass_speed_m_s", np.linalg.norm(comv, axis=1)),
                ("linear_momentum_kg_m_s", np.linalg.norm(momentum, axis=1)),
                ("angular_momentum_kg_m2_s", np.linalg.norm(angular, axis=1)),
            ):
                histories.setdefault(key, []).extend(np.asarray(values, dtype=float).tolist())
            if kinetic_energy_enabled:
                histories.setdefault("kinetic_energy_j", []).extend(kinetic.tolist())
            if energy_enabled:
                potential = np.asarray([_potential_energy(pf, masses) for pf in p], dtype=np.float64)
                histories.setdefault("potential_energy_j", []).extend(potential.tolist())
                histories.setdefault("total_energy_j", []).extend((kinetic + potential).tolist())
        else:
            # Mass-independent centre and bulk kinematics remain meaningful.
            com = np.mean(p, axis=1)
            histories.setdefault("geometric_centroid_radius_m", []).extend(np.linalg.norm(com, axis=1).tolist())

    # System-level histories are O(frame count); per-particle moments are
    # accumulated online and do not retain the full frame x particle matrix.
    metric_reports: dict[str, Any] = {}
    for key, values in histories.items():
        arr = np.asarray(values, dtype=np.float64)
        metric_reports[key] = {
            **_finite_stats(arr),
            "running_mean": _running_mean_diagnostics(times[:len(arr)], arr),
            "aggregation": "time series of per-frame population statistic" if key.startswith(("mean_particle_", "max_particle_", "rms_particle_")) else "system-level time series",
        }
    particle_reports = {}
    if particle_accumulators is not None:
        for key, accumulator in particle_accumulators.items():
            per_particle = accumulator.reports()
            for i, particle in enumerate(source.particles):
                ident = str(particle.get("name", particle.get("id", i)))
                particle_reports.setdefault(ident, {})[key] = per_particle[i]

    # Parent-relative orbital geometry is useful when topology is present.
    parent_links = source.ledger.get("interaction_ledger", {}).get("satellite_parent_links", [])
    orbital_pairs = []
    for link in parent_links:
        parent_idx = int(link.get("parent_index", source.particle_index(str(link["parent_name"]))))
        for sat_idx in link.get("satellite_indices", []):
            orbital_pairs.append((int(sat_idx), parent_idx))
    orbital_report = {}
    if orbital_pairs:
        orbital_series = {"relative_distance_m": [], "relative_speed_m_s": [],
                          "relative_radial_velocity_m_s": [],
                          "specific_angular_momentum_m2_s": [],
                          "specific_orbital_energy_j_kg": []}
        for start in range(0, source.n_frames, chunk_frames):
            stop = min(start + chunk_frames, source.n_frames)
            p = np.asarray(source.positions[start:stop], dtype=np.float64)
            if source.velocities is not None:
                v = np.asarray(source.velocities[start:stop], dtype=np.float64)
            else:
                lo, hi = max(0, start - 1), min(source.n_frames, stop + 1)
                ext = np.asarray(source.positions[lo:hi], dtype=np.float64)
                et = np.arange(lo, hi, dtype=np.float64) * source.dt_frame
                ev = np.gradient(ext, et, axis=0, edge_order=2 if len(et) >= 3 else 1)
                v = ev[start-lo:stop-lo]
            chunk_values = {key: [] for key in orbital_series}
            for sat, parent in orbital_pairs:
                dr = p[:, sat] - p[:, parent]
                dv = v[:, sat] - v[:, parent]
                distance = np.linalg.norm(dr, axis=1)
                relative_speed = np.linalg.norm(dv, axis=1)
                chunk_values["relative_distance_m"].append(distance)
                chunk_values["relative_speed_m_s"].append(relative_speed)
                chunk_values["relative_radial_velocity_m_s"].append(
                    np.sum(dr * dv, axis=1) / distance
                )
                chunk_values["specific_angular_momentum_m2_s"].append(
                    np.linalg.norm(np.cross(dr, dv), axis=1)
                )
                if kinetic_energy_enabled and np.all(distance > 0):
                    mu_pair = G_SI * (masses[sat] + masses[parent])
                    chunk_values["specific_orbital_energy_j_kg"].append(
                        0.5 * relative_speed**2 - mu_pair / distance
                    )
            for key, columns in chunk_values.items():
                if columns:
                    orbital_series[key].append(np.stack(columns, axis=1))
        for key, chunks in orbital_series.items():
            if not chunks:
                continue
            matrix = np.concatenate(chunks, axis=0)
            orbital_report[key] = {
                **_finite_stats(matrix),
                "running_mean": _running_mean_diagnostics(times, np.nanmean(matrix, axis=1)),
                "aggregation": "statistics pooled across all frames and parent-satellite pairs; running mean uses per-frame pair mean",
            }

    report = {
        "schema": "satellitic.trajectory_diagnostics",
        "schema_version": 1,
        "trajectory": {
            "path": str(source.path), "format": "TRJ1" if source.version == 1 else "TRJX",
            "format_version": source.version, "frames": source.n_frames,
            "particles": source.n_particles, "frame_interval_s": source.dt_frame,
            "duration_s": float(times[-1] - times[0]) if len(times) > 1 else 0.0,
            "storage_precision": source.position_dtype.name,
            "execution_precision": source.execution_precision,
            "velocities": "stored" if source.velocities is not None else "estimated_from_positions",
            "masses": "stored" if source.masses is not None else ("ledger" if masses is not None else "unavailable"),
            "coordinate_frame": source.metadata.get("coordinate_frame", "unspecified"),
            "coordinate_frame_status": source.metadata.get("coordinate_frame_status"),
            "position_unit": source.metadata.get("position_unit", "m"),
            "metadata_sidecar": str(source.metadata_path) if source.metadata_path.is_file() else None,
            "ledger_sidecar": str(source.ledger_path) if source.ledger_path.is_file() else None,
            "simulation": source.metadata.get("simulation", {}),
        },
        "statistics_convention": {
            "standard_deviation": "population (ddof=0)",
            "skewness": "Fisher-Pearson population moment",
            "kurtosis": "Fisher excess kurtosis (normal distribution = 0)",
            "running_average": "unweighted cumulative frame average; linear trend fitted against elapsed seconds",
        },
        "metrics": metric_reports,
        "orbital_pairs": orbital_report,
        "energy": {
            "model": "Newtonian point-mass kinetic + pair potential; not a conserved-energy claim for runs with non-conservative or unmodelled forces",
            "enabled": energy_enabled,
            "kinetic_energy_available": kinetic_energy_enabled,
            "pair_potential_and_total_energy_enabled": energy_enabled,
            "omission_reason": energy_reason,
        },
        "notes": [
            "Position magnitudes use the stored global coordinate origin; they are not automatically geocentric.",
            "Acceleration is a finite-difference estimate from stored or reconstructed velocities.",
            "Energy is reported only when complete masses are available and the configured particle limit is respected.",
            "Running-average slope is descriptive and is not by itself a numerical-integrator error estimate.",
        ],
    }
    if include_particle_statistics:
        report["particles"] = particle_reports
    return report


def write_report(report: dict, output: str | Path) -> Path:
    path = Path(output).expanduser().resolve()
    trajectory_info = report.get("trajectory", {})
    protected = {
        Path(value).expanduser().resolve()
        for value in (trajectory_info.get("path"),
                      trajectory_info.get("metadata_sidecar"),
                      trajectory_info.get("ledger_sidecar"))
        if value
    }
    if path in protected:
        raise ValueError("Diagnostics output must not overwrite the trajectory or either sidecar")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _format_metric(name: str, metric: dict) -> str:
    mean = metric.get("mean")
    std = metric.get("std")
    return f"{name}: mean={mean:.6g}, std={std:.6g}" if mean is not None else f"{name}: unavailable"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calculate read-only statistics for a satellitic trajectory triplet.")
    parser.add_argument("trajectory", type=Path, help="TRJ1/TRJX trajectory file")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--output", type=Path, help="JSON report path (default: <trajectory>.diagnostics.json)")
    parser.add_argument("--chunk-frames", type=int, default=64)
    parser.add_argument("--precision", choices=("auto", "float32", "float64"), default="auto")
    particle_group = parser.add_mutually_exclusive_group()
    particle_group.add_argument("--include-particles", dest="include_particles", action="store_true", help="include per-particle statistics in JSON")
    particle_group.add_argument("--no-particles", dest="include_particles", action="store_false", help="omit per-particle statistics")
    parser.set_defaults(include_particles=None)
    energy_group = parser.add_mutually_exclusive_group()
    energy_group.add_argument("--energy", dest="include_energy", action="store_true",
                              help="calculate kinetic, potential and orbital energy diagnostics (opt-in)")
    energy_group.add_argument("--no-energy", dest="include_energy", action="store_false",
                              help="explicitly disable energy diagnostics (the default)")
    parser.set_defaults(include_energy=False)
    parser.add_argument("--max-energy-particles", type=int, default=256)
    args = parser.parse_args(argv)
    report = analyze_trajectory(
        args.trajectory, metadata=args.metadata, ledger=args.ledger,
        chunk_frames=args.chunk_frames, precision=args.precision,
        include_particle_statistics=args.include_particles,
        include_energy=args.include_energy,
        max_energy_particles=args.max_energy_particles,
    )
    output = args.output or args.trajectory.with_suffix(args.trajectory.suffix + ".diagnostics.json")
    write_report(report, output)
    print(f"Trajectory: {report['trajectory']['frames']} frames, {report['trajectory']['particles']} particles")
    for key, value in report["metrics"].items():
        print(_format_metric(key, value))
    print(f"Diagnostics written to: {Path(output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
