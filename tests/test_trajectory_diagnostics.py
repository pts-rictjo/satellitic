import json
import numpy as np
import pytest

from satellitic.iotools import TrajectoryManager
from satellitic.analysis.trajectory_diagnostics import analyze_trajectory, write_report


def _write_triplet(tmp_path, *, include_velocity=True, include_mass=True):
    path = tmp_path / "triplet.trjx"
    n_frames = 9
    t = np.arange(n_frames, dtype=np.float64)
    # Three bodies in a simple translating configuration.  Body 1 has a
    # constant 2 m/s velocity; body 2 has a varying speed.
    positions = np.zeros((n_frames, 3, 3), dtype=np.float64)
    positions[:, 0, 0] = 0.5 * t
    positions[:, 1, 0] = 10.0 + 2.0 * t
    positions[:, 2, 1] = 20.0 + t**2 * 0.1
    velocities = np.zeros_like(positions)
    velocities[:, 0, 0] = 0.5
    velocities[:, 1, 0] = 2.0
    velocities[:, 2, 1] = 0.2 * t
    masses = np.array([5.0e10, 100.0, 200.0])
    flags = TrajectoryManager.FLAG_POS
    if include_velocity:
        flags |= TrajectoryManager.FLAG_VEL
    if include_mass:
        flags |= TrajectoryManager.FLAG_MASS
    writer = TrajectoryManager(
        str(path), particle_types=np.array([1, 3, 3], dtype=np.uint8),
        particle_names=["Earth", "SAT-A", "SAT-B"], dt_frame=2.0,
        version=3, precision="float64", flags=flags,
    )
    for i in range(n_frames):
        writer.write_step(
            positions[i], velocities[i] if include_velocity else None,
            masses if include_mass else None,
        )
    writer.close()
    ledger = {
        "particle_count": 3,
        "units": {"position": "m"},
        "particles": [
            {"index": 0, "name": "Earth", "type": "Planet", "mass_kg": float(masses[0])},
            {"index": 1, "name": "SAT-A", "type": "Satellite", "mass_kg": float(masses[1])},
            {"index": 2, "name": "SAT-B", "type": "Satellite", "mass_kg": float(masses[2])},
        ],
        "interaction_ledger": {"satellite_parent_links": [
            {"parent_name": "Earth", "parent_index": 0, "satellite_indices": [1, 2]}
        ]},
    }
    path.with_suffix(".ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
    return path, positions, velocities, masses


def test_triplet_diagnostics_reports_kinematics_energy_orbits_and_running_mean(tmp_path):
    path, positions, velocities, masses = _write_triplet(tmp_path)
    report = analyze_trajectory(path, chunk_frames=3, include_particle_statistics=True, include_energy=True)
    assert report["schema"] == "satellitic.trajectory_diagnostics"
    assert report["trajectory"]["frames"] == 9
    assert report["trajectory"]["particles"] == 3
    assert report["trajectory"]["velocities"] == "stored"
    assert report["energy"]["enabled"] is True
    assert report["metrics"]["kinetic_energy_j"]["mean"] > 0
    assert report["metrics"]["total_energy_j"]["running_mean"]["linear_slope_per_s"] is not None
    assert report["orbital_pairs"]["relative_distance_m"]["count"] == 18
    assert "SAT-A" in report["particles"]
    assert report["particles"]["SAT-A"]["speed_m_s"]["mean"] == pytest.approx(2.0)
    assert report["particles"]["SAT-A"]["speed_m_s"]["running_mean"]["change"] == pytest.approx(0.0)


def test_energy_diagnostics_are_disabled_by_default(tmp_path):
    path, *_ = _write_triplet(tmp_path)
    report = analyze_trajectory(path)
    assert report["energy"]["enabled"] is False
    assert report["energy"]["kinetic_energy_available"] is False
    assert "not requested" in report["energy"]["omission_reason"]
    assert "kinetic_energy_j" not in report["metrics"]
    assert "potential_energy_j" not in report["metrics"]
    assert "total_energy_j" not in report["metrics"]
    assert "specific_orbital_energy_j_kg" not in report["orbital_pairs"]


def test_position_only_trajectory_estimates_velocity_and_acceleration(tmp_path):
    path, *_ = _write_triplet(tmp_path, include_velocity=False)
    report = analyze_trajectory(path, chunk_frames=2, include_energy=False)
    assert report["trajectory"]["velocities"] == "estimated_from_positions"
    assert report["trajectory"]["particles"] == 3
    assert report["metrics"]["center_of_mass_radius_m"]["count"] == 9


def test_energy_is_explicitly_omitted_without_complete_mass_information(tmp_path):
    path, *_ = _write_triplet(tmp_path, include_mass=False)
    ledger_path = path.with_suffix(".ledger.json")
    ledger_path.unlink()
    report = analyze_trajectory(path, include_energy=True)
    assert report["energy"]["enabled"] is False
    assert "Masses unavailable" in report["energy"]["omission_reason"]


def test_energy_limit_prevents_unexpected_quadratic_work(tmp_path):
    path, *_ = _write_triplet(tmp_path)
    report = analyze_trajectory(path, max_energy_particles=2, include_energy=True)
    assert report["energy"]["enabled"] is False
    assert report["energy"]["kinetic_energy_available"] is True
    assert "configured limit" in report["energy"]["omission_reason"]
    assert "kinetic_energy_j" in report["metrics"]
    assert "potential_energy_j" not in report["metrics"]


def test_diagnostics_report_serializes_to_json_without_nonstandard_nan(tmp_path):
    path, *_ = _write_triplet(tmp_path)
    report = analyze_trajectory(path, include_energy=True)
    output = write_report(report, tmp_path / "report.json")
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 1


def test_diagnostics_are_independent_of_chunk_size_and_do_not_modify_triplet(tmp_path):
    path, *_ = _write_triplet(tmp_path)
    before = path.read_bytes()
    small = analyze_trajectory(path, chunk_frames=1, include_energy=True)
    large = analyze_trajectory(path, chunk_frames=7, include_energy=True)
    assert path.read_bytes() == before
    for key in ("kinetic_energy_j", "potential_energy_j", "total_energy_j",
                "mean_particle_speed_m_s", "max_particle_speed_m_s"):
        assert small["metrics"][key]["mean"] == pytest.approx(large["metrics"][key]["mean"])
        assert small["metrics"][key]["std"] == pytest.approx(large["metrics"][key]["std"])


def test_report_writer_refuses_to_overwrite_trajectory_or_sidecars(tmp_path):
    path, *_ = _write_triplet(tmp_path)
    report = analyze_trajectory(path)
    with pytest.raises(ValueError, match="must not overwrite"):
        write_report(report, path)
    with pytest.raises(ValueError, match="must not overwrite"):
        write_report(report, path.with_suffix(".ledger.json"))
