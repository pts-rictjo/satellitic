import copy
import json
from pathlib import Path

import pytest

from satellitic.analysis.scenario import AnalysisScenario, ScenarioError


EXAMPLE = Path(__file__).parents[1] / "examples" / "analysis_station_groups_scenario.json"


def _scenario_payload():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_radio_configuration_records_leaf_level_inheritance_provenance():
    scenario = AnalysisScenario.from_json(_scenario_payload())

    tx = scenario.configuration_provenance["SYSTEM_A_TX"]
    assert tx["transmitter.frequency_hz"] == "global.radio_defaults.transmitter"
    assert tx["transmitter.power_dbw"] == "station_groups.system_A.radio_defaults.transmitter"
    assert tx["antenna.gain_dbi"] == "radio_systems.SYSTEM_A_TX.antenna"

    rx = scenario.configuration_provenance["FS_RX"]
    assert rx["receiver.noise_figure_db"] == "station_groups.fs_network.radio_defaults.receiver"
    assert rx["receiver.bandwidth_hz"] == "global.radio_defaults.receiver"


def test_global_and_individual_station_configuration_work_without_groups():
    raw = _scenario_payload()
    raw.pop("station_groups")
    raw["stations"] = {
        "TX": {"transmitter": {"power_dbw": 25.0}},
        "RX": {"receiver": {"noise_figure_db": 4.0}},
    }
    raw["radio_systems"] = {
        "TX_SYSTEM": {"role": "transmitter", "station_id": "TX"},
        "RX_SYSTEM": {
            "role": "receiver", "station_id": "RX", "point_ids": ["FS_001"]
        },
    }

    scenario = AnalysisScenario.from_json(raw)
    tx_id = scenario.radio_systems["TX_SYSTEM"]["station_id"]
    rx_id = scenario.radio_systems["RX_SYSTEM"]["station_id"]
    assert scenario.stations[tx_id]["transmitter"]["power_dbw"] == 25.0
    assert scenario.stations[rx_id]["receiver"]["noise_figure_db"] == 4.0
    assert scenario.configuration_provenance["TX_SYSTEM"]["transmitter.frequency_hz"] == "global.radio_defaults.transmitter"
    assert scenario.configuration_provenance["TX_SYSTEM"]["transmitter.power_dbw"] == "stations.TX.transmitter"
    assert scenario.configuration_provenance["RX_SYSTEM"]["receiver.noise_figure_db"] == "stations.RX.receiver"


def test_explicit_null_is_not_silently_treated_as_inheritance():
    raw = _scenario_payload()
    raw["station_groups"]["system_A"]["radio_defaults"]["transmitter"]["power_dbw"] = None
    with pytest.raises(ScenarioError, match="explicitly null"):
        AnalysisScenario.from_json(raw)


def test_null_radio_system_object_is_rejected_instead_of_inheriting():
    raw = _scenario_payload()
    raw["radio_systems"]["SYSTEM_A_TX"]["transmitter"] = None
    with pytest.raises(ScenarioError, match="cannot be null"):
        AnalysisScenario.from_json(raw)


def test_configuration_report_exposes_resolved_values_and_sources():
    scenario = AnalysisScenario.from_json(_scenario_payload())
    report = scenario.configuration_report()
    tx = report["SYSTEM_A_TX"]
    assert tx["radio"]["power_dbw"] == 23.0
    assert tx["antenna"]["gain_dbi"] == 31.0
    assert tx["provenance"]["transmitter.power_dbw"] == "station_groups.system_A.radio_defaults.transmitter"
