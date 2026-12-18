"""Public-path Earth J2 regression and timestep-refinement tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from satellitic.validation.validate_earth_j2 import _run_case, validate_earth_j2


def _earth_parameters():
    constants_path = (
        Path(__file__).resolve().parents[1]
        / "src" / "satellitic" / "planets" / "earth_constants.json"
    )
    document = json.loads(constants_path.read_text(encoding="utf-8"))
    earth = document["bodies"]["Earth"]
    mu = float(earth["mu_m3_s2"])
    radius = float(earth["radius_m"])
    j2 = float(earth["zonal_harmonics"]["2"])
    gravitational_constant = float(document.get("G_m3_kg_s2", 6.67430e-11))
    return mu, radius, j2, mu / gravitational_constant


def test_public_simulator_j2_on_off_matches_expected_nodal_precession(tmp_path):
    report = validate_earth_j2(
        output_dir=tmp_path,
        duration_days=5.0,
        dt_s=60.0,
        output_interval_s=600.0,
        inclinations_deg=(30.0, 90.0, 120.0),
        b_verbose=False,
    )
    prograde = report["cases"]["30.0"]
    polar = report["cases"]["90.0"]
    retrograde = report["cases"]["120.0"]

    assert prograde["analytical_j2_raan_rate_deg_day"] < 0
    assert retrograde["analytical_j2_raan_rate_deg_day"] > 0
    assert abs(polar["analytical_j2_raan_rate_deg_day"]) < 1e-10
    assert prograde["measured_j2_on_raan_rate_deg_day"] == pytest.approx(
        prograde["analytical_j2_raan_rate_deg_day"], rel=0.01
    )
    assert retrograde["measured_j2_on_raan_rate_deg_day"] == pytest.approx(
        retrograde["analytical_j2_raan_rate_deg_day"], rel=0.01
    )
    assert abs(prograde["measured_j2_off_raan_rate_deg_day"]) < 1e-8
    assert abs(retrograde["measured_j2_off_raan_rate_deg_day"]) < 1e-8
    assert abs(prograde["final_raan_change_j2_on_deg"]) > 1.0
    assert (tmp_path / "earth_j2_report.json").is_file()
    assert (tmp_path / "earth_j2_timeseries.csv").is_file()
    assert (tmp_path / "j2_on" / "earth_j2.trjx").is_file()
    assert (tmp_path / "j2_off" / "earth_j2.trjx").is_file()


def test_public_simulator_j2_trajectory_converges_with_timestep_refinement(tmp_path):
    mu, radius, j2, mass = _earth_parameters()
    common = dict(
        duration_days=1.0,
        output_interval_s=600.0,
        altitude_km=700.0,
        mu=mu,
        radius=radius,
        mass=mass,
        j2=j2,
        spin_axis=np.asarray([0.0, 0.0, 1.0]),
        inclinations_deg=(30.0,),
        b_verbose=False,
    )
    final_relative_positions = []
    for dt in (60.0, 30.0, 15.0):
        result = _run_case(
            **common,
            j2_enabled=True,
            dt_s=dt,
            output_dir=tmp_path / f"dt_{int(dt)}",
        )
        satellite_index = result["names"].index("inc300")
        earth_index = result["names"].index("Earth")
        final_relative_positions.append(
            result["positions"][-1, satellite_index]
            - result["positions"][-1, earth_index]
        )

    coarse_difference = np.linalg.norm(
        final_relative_positions[0] - final_relative_positions[1]
    )
    fine_difference = np.linalg.norm(
        final_relative_positions[1] - final_relative_positions[2]
    )
    # Velocity-Verlet is second order: halving dt should reduce the leading
    # global discretisation error by approximately four for this smooth case.
    assert coarse_difference / fine_difference == pytest.approx(4.0, rel=0.12)
