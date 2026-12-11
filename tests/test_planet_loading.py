import json
from pathlib import Path

import pytest

from satellitic import load_planet_profile


class _FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "result": (
                "$$SOE\n X = 1.0E+08 Y = 2.0E+08 Z = 3.0E+08\n"
                " VX = 1.0E+00 VY = 2.0E+00 VZ = 3.0E+00\n$$EOE"
            ),
            "signature": {"source": "unit-test"},
        }


class _FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, *, params, timeout):
        self.calls.append((url, params, timeout))
        return _FakeResponse()


def test_load_packaged_earth_profile_and_analysis_environment():
    session = _FakeSession()
    earth = load_planet_profile("Earth", session=session)

    assert list(earth.system_topology) == ["Earth"]
    assert list(earth.initial_conditions) == ["Earth"]
    assert len(session.calls) == 1
    assert earth.initial_conditions["Earth"]["position_m"] == [1e11, 2e11, 3e11]

    environment = earth.analysis_environment()
    assert environment["primary_body"] == "Earth"
    assert environment["reference_radius_m"] == pytest.approx(6378136.6)
    assert environment["body_orientation"]["model"] == "uniform_rotation"
    assert environment["body_orientation"]["angular_rate_rad_s"] == pytest.approx(7.292115024135738e-5)
    assert environment["body_orientation"]["spin_axis_inertial"] == pytest.approx([0.0, 0.0, 1.0])


def test_profile_directory_can_be_overridden(tmp_path):
    source = Path(__file__).parents[1] / "src" / "satellitic" / "planets"
    for suffix in ("topology", "constants"):
        (tmp_path / f"earth_{suffix}.json").write_text(
            (source / f"earth_{suffix}.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    result = load_planet_profile("Earth", profile_dir=tmp_path, session=_FakeSession())
    assert result.metadata["targets"][0]["body"] == "Earth"


def test_unknown_or_incomplete_profile_reports_available_profiles(tmp_path):
    (tmp_path / "mars_topology.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"available: \[\]"):
        load_planet_profile("Mars", profile_dir=tmp_path, session=_FakeSession())


def test_analysis_environment_requires_body_when_definition_is_multibody():
    from satellitic.ephemeris import SolarSystemDefinition

    definition = SolarSystemDefinition(
        system_topology={"A": {}, "B": {}},
        celestial_constants={"A": {}, "B": {}},
        initial_conditions={},
        universe_constants={"G": 1.0},
        metadata={},
    )
    with pytest.raises(ValueError, match="primary_body is required"):
        definition.analysis_environment()



def test_analysis_scenario_can_take_body_environment_from_planet_profile():
    from satellitic.analysis import AnalysisScenario

    profile = load_planet_profile("Earth", session=_FakeSession())
    scenario = AnalysisScenario.from_json(
        {
            "schema": "satellitic.scenario",
            "schema_version": 1,
            "scenario": {"name": "profile-backed"},
            "simulation": {"trajectory": "sample.trj"},
            "environment": {"primary_body": "Earth"},
            "selection": {},
            "ground_points": [],
            "stations": {},
        },
        planet_definition=profile,
    )
    assert scenario.primary_body == "Earth"
    assert scenario.reference_radius_m == pytest.approx(6378136.6)
    assert scenario.orientation.angular_rate_rad_s == pytest.approx(7.292115024135738e-5)
    assert scenario.orientation.spin_axis_inertial == pytest.approx((0.0, 0.0, 1.0))
