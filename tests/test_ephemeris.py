"""Offline regression tests for Horizons initial-state and validation queries."""
from __future__ import annotations

import json

import numpy as np
import pytest
import requests

from satellitic.ephemeris import (
    HORIZONS_API,
    _extract_vector_result,
    _query_horizons_state,
    compare_states_to_horizons,
    load_solar_system,
)
from satellitic.validation import solar_system as solar_validation


def _vector_record(index: int) -> str:
    return (
        f"X = {1 + index:.6f} Y = {2 + index:.6f} Z = {3 + index:.6f}\n"
        f"VX = {4 + index:.6f} VY = {5 + index:.6f} VZ = {6 + index:.6f}\n"
    )


class FakeHorizonsResponse:
    def __init__(self, result: str, *, error: str | None = None):
        self._payload = {"result": result, "signature": "test-signature"}
        if error:
            self._payload["error"] = error

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeHorizonsSession:
    def __init__(self):
        self.calls = []
        self.next_record = 0

    def get(self, url, *, params, timeout):
        self.calls.append((url, dict(params), timeout))
        if "TLIST" in params:
            count = len(params["TLIST"].strip("'").split(","))
        elif "STEP_SIZE" in params:
            count = int(params["STEP_SIZE"]) + 1
        else:
            count = 1
        records = [_vector_record(i) for i in range(self.next_record, self.next_record + count)]
        self.next_record += count
        return FakeHorizonsResponse("header\n$$SOE\n" + "".join(records) + "$$EOE\nfooter")


def test_extract_vector_result_converts_km_and_km_s_to_si():
    text = "header\n$$SOE\n" + _vector_record(0) + "$$EOE\nfooter"
    position, velocity = _extract_vector_result(text)
    assert position == [1000.0, 2000.0, 3000.0]
    assert velocity == [4000.0, 5000.0, 6000.0]


@pytest.mark.parametrize("text", ["no table", "$$SOE\n$$EOE", "$$SOE\nX = 1 Y = 2 Z = 3\n$$EOE"])
def test_extract_vector_result_rejects_incomplete_vectors(text):
    with pytest.raises(ValueError):
        _extract_vector_result(text)


def test_single_epoch_horizons_query_uses_geometric_ssb_icrf_tdb_contract():
    session = FakeHorizonsSession()
    position, velocity, record = _query_horizons_state("399", 2460000.5, session=session)
    assert position == [1000.0, 2000.0, 3000.0]
    assert velocity == [4000.0, 5000.0, 6000.0]
    params = session.calls[0][1]
    assert params["CENTER"] == "'@0'"
    assert params["TIME_TYPE"] == "TDB"
    assert params["REF_SYSTEM"] == "ICRF"
    assert params["REF_PLANE"] == "FRAME"
    assert params["OUT_UNITS"] == "KM-S"
    assert params["VEC_CORR"] == "NONE"
    assert params["TLIST_TYPE"] == "JD"
    assert record["signature"] == "test-signature"


def test_load_solar_system_preserves_ephemeris_provenance_and_si_states():
    session = FakeHorizonsSession()
    topology = {
        "bodies": {
            "Earth": {
                "type": "Planet",
                "parent": None,
                "gravity_source": True,
                "ephemeris": {"target": "399"},
            }
        }
    }
    constants = {
        "G_m3_kg_s2": 6.67430e-11,
        "source": "test constants",
        "bodies": {"Earth": {"mu_m3_s2": 3.986e14}},
    }
    definition = load_solar_system(
        2460000.5, topology=topology, celestial_constants=constants, session=session
    )
    assert definition.initial_conditions["Earth"]["position_m"] == [1000.0, 2000.0, 3000.0]
    assert definition.initial_conditions["Earth"]["velocity_m_s"] == [4000.0, 5000.0, 6000.0]
    assert definition.metadata["frame"] == "ICRF"
    assert definition.metadata["origin"].startswith("Solar System Barycenter")
    assert definition.metadata["time_scale"] == "TDB"
    assert definition.metadata["vector_correction"].startswith("NONE")
    assert definition.build_kwargs()["universe_constants"]["G"] == pytest.approx(6.67430e-11)


def test_compare_states_to_horizons_reports_signed_si_residuals():
    session = FakeHorizonsSession()
    result = compare_states_to_horizons(
        {"Earth": {"position_m": [1100, 2000, 3000], "velocity_m_s": [4000, 5000, 6000]}},
        2460000.5,
        topology={"bodies": {"Earth": {"ephemeris": {"target": "399"}}}},
        session=session,
    )
    comparison = result["comparisons"]["Earth"]
    assert comparison["position_delta_m"] == [100.0, 0.0, 0.0]
    assert comparison["position_error_m"] == pytest.approx(100.0)
    assert comparison["velocity_error_m_s"] == pytest.approx(0.0)


def test_uniform_long_horizons_series_uses_compact_time_span_not_tlist():
    session = FakeHorizonsSession()
    epochs = 2460000.5 + np.arange(1001, dtype=float) * (600.0 / 86400.0)
    positions, velocities, record = solar_validation._query_horizons_series(
        "399", epochs, session=session
    )
    assert len(session.calls) == 1
    params = session.calls[0][1]
    assert "TLIST" not in params
    assert params["START_TIME"].startswith("JD ")
    assert params["STOP_TIME"].startswith("JD ")
    assert params["STEP_SIZE"] == "1000"
    assert params["TIME_TYPE"] == "TDB"
    assert params["VEC_CORR"] == "NONE"
    assert positions.shape == velocities.shape == (1001, 3)
    assert positions[0, 0] == 1000.0
    assert positions[-1, 0] == 1_001_000.0
    assert record["target"] == "399"


def test_irregular_long_tlist_is_split_into_url_safe_requests(monkeypatch):
    # Force small chunks so this test exercises splitting without a huge input.
    monkeypatch.setattr(solar_validation, "HORIZONS_MAX_URL_LENGTH", 1150)
    session = FakeHorizonsSession()
    epochs = 2460000.5 + np.arange(73, dtype=float) ** 1.03 * 0.0007
    positions, velocities, record = solar_validation._query_horizons_series(
        "399", epochs, session=session
    )
    assert len(session.calls) > 1
    assert positions.shape == velocities.shape == (len(epochs), 3)
    assert positions[:, 0].tolist() == [1000.0 * (i + 1) for i in range(len(epochs))]
    assert "chunks" in record["query_parameters"]
    for url, params, _timeout in session.calls:
        prepared = requests.Request("GET", url, params=params).prepare()
        assert len(prepared.url) <= solar_validation.HORIZONS_MAX_URL_LENGTH
        assert "TLIST" in params
        assert params["VEC_CORR"] == "NONE"


def test_irregular_horizons_series_rejects_non_increasing_epochs():
    with pytest.raises(ValueError, match="strictly increasing"):
        solar_validation._query_horizons_series(
            "399", [2460000.5, 2460000.6, 2460000.6], session=FakeHorizonsSession()
        )


def test_horizons_series_rejects_incomplete_response():
    class ShortSession(FakeHorizonsSession):
        def get(self, url, *, params, timeout):
            return FakeHorizonsResponse("$$SOE\n" + _vector_record(0) + "$$EOE")

    epochs = [2460000.5, 2460000.6, 2460000.7]
    with pytest.raises(ValueError, match="returned 1 positions"):
        solar_validation._query_horizons_series("399", epochs, session=ShortSession())
