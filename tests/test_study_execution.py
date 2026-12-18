from dataclasses import dataclass

import numpy as np
import pytest

from satellitic.analysis.study import (
    PropagationOutput, RadioStudyRunner, StudyPlan, StudyPlanError, StudyResult,
    make_pyitu_p676_batch_adapter,
)


@dataclass
class Scenario:
    name: str = "test-scenario"
    source_path: object = None
    links: tuple = ({"id": "ngso_fs", "type": "satellite_to_ground"},)


@dataclass
class Study:
    name: str = "test-study"
    source_path: object = None
    raw: dict = None
    execution_precision: str = "float64"

    def __post_init__(self):
        if self.raw is None:
            self.raw = {"propagation": {}}


@pytest.mark.pyitu
def test_study_plan_resolves_pyitu_registry_and_link_profile():
    pytest.importorskip("pyitu")
    study = Study(raw={
        "propagation": {
            "profiles": {
                "gas": {
                    "model": "itu-r-p.676-13-annex-1",
                    "mode": "deterministic",
                    "backend": "numpy",
                    "environmental_data": {"source": "p835_reference"},
                }
            },
            "assignments": {"ngso_fs": "gas"},
        }
    })
    adapter = lambda **kwargs: np.zeros_like(kwargs["elevation_deg"])
    plan = StudyPlan.compile(Scenario(), study, propagation_adapters={"gas": adapter})
    assert plan.link_profile_assignments == {"ngso_fs": "gas"}
    assert plan.propagation_context.adapter_for("gas").profile.model == "itu-r-p.676-13-annex-1"
    report = plan.preflight_report()
    assert report["propagation"]["profiles"]["gas"]["adapter_available"] is True
    assert report["propagation"]["profiles"]["gas"]["model_metadata"]["revision"] == "13"


def test_plan_rejects_unknown_profile_reference():
    study = Study(raw={"propagation": {"profiles": {}, "assignments": {"ngso_fs": "missing"}}})
    with pytest.raises(StudyPlanError, match="unknown profile"):
        StudyPlan.compile(Scenario(), study)


def test_plan_fails_early_when_adapter_missing():
    study = Study(raw={
        "propagation": {
            "profiles": {"gas": {"model": "itu-r-p.676-13-annex-1"}},
            "assignments": {"ngso_fs": "gas"},
        }
    })
    with pytest.raises(StudyPlanError, match="has no registered adapter"):
        StudyPlan.compile(Scenario(), study)


def test_link_level_profile_reference_and_structured_result():
    profile = {"profiles": {"gas": {"model": "custom.gas", "mode": "deterministic"}}}
    scenario = Scenario(links=({"id": "ngso_fs", "propagation_profile": "gas"},))
    study = Study(raw={"propagation": profile})
    fn = lambda profile, context, **kwargs: PropagationOutput(
        attenuation_db=np.full_like(kwargs["elevation_deg"], 2.5),
        model=profile.model, mode=profile.mode,
    )
    plan = StudyPlan.compile(scenario, study, propagation_adapters={"custom.gas": fn},
                             model_registry=lambda _: (_ for _ in ()).throw(KeyError()))
    adapter = plan.propagation_models_for_links()["ngso_fs"]
    result = adapter(elevation_deg=np.array([10.0, 20.0]))
    np.testing.assert_allclose(result.attenuation_db, [2.5, 2.5])


def test_study_result_json_roundtrip(tmp_path):
    result = StudyResult("complete", {"frames": 10}, {"precision": "float64"})
    path = result.write_json(tmp_path / "result.json")
    import json
    data = json.loads(path.read_text())
    assert data["analysis"]["frames"] == 10
    assert data["manifest"]["precision"] == "float64"


def test_radio_study_runner_compiles_before_execution():
    study = Study(raw={"propagation": {"profiles": {}, "assignments": {}}})
    runner = RadioStudyRunner(Scenario(), study)
    assert runner.plan.scenario.name == "test-scenario"
    assert runner.plan.preflight_report()["unassigned_links"] == ["ngso_fs"]


@pytest.mark.pyitu
def test_pyitu_p676_batch_adapter_numpy_path():
    pytest.importorskip("pyitu")
    from satellitic.analysis.study import PropagationProfile
    profile = PropagationProfile("gas", "itu-r-p.676-13-annex-1", backend="numpy")
    context = type("Context", (), {})()
    provider = lambda **kwargs: {
        "pressure_dry_hpa": np.full((2, 3, 2), 900.0),
        "vapour_pressure_hpa": np.full((2, 3, 2), 5.0),
        "temperature_k": np.full((2, 3, 2), 280.0),
        "segment_length_km": np.full((2, 3, 2), 0.5),
        "valid_segment_mask": np.ones((2, 3, 2), dtype=bool),
    }
    adapter = make_pyitu_p676_batch_adapter(provider)
    result = adapter(profile=profile, context=context, frequency_hz=20e9,
                     elevation_deg=np.full((2, 3), 30.0))
    assert result.model == profile.model
    assert result.mode == "deterministic"
    assert np.asarray(result.attenuation_db).shape == (2, 3)
    assert np.all(np.asarray(result.attenuation_db) > 0)
    assert np.all(np.asarray(result.diagnostics["path_length_km"]) == 1.0)


@pytest.mark.pyitu
def test_pyitu_p676_batch_adapter_jax_path():
    pytest.importorskip("jax")
    pytest.importorskip("pyitu")
    from satellitic.analysis.study import PropagationContext, PropagationProfile
    profile = PropagationProfile("gas", "itu-r-p.676-13-annex-1", backend="jax")
    context = PropagationContext({"gas": profile}, {}, precision="float64")
    provider = lambda **kwargs: {
        "pressure_dry_hpa": np.full((1, 2, 2), 900.0),
        "vapour_pressure_hpa": np.full((1, 2, 2), 5.0),
        "temperature_k": np.full((1, 2, 2), 280.0),
        "segment_length_km": np.full((1, 2, 2), 0.5),
        "valid_segment_mask": np.ones((1, 2, 2), dtype=bool),
    }
    adapter = make_pyitu_p676_batch_adapter(provider)
    result = adapter(profile=profile, context=context, frequency_hz=20e9,
                     elevation_deg=np.full((1, 2), 30.0))
    assert np.asarray(result.attenuation_db).shape == (1, 2)
    assert np.all(np.asarray(result.attenuation_db) > 0)


def test_statistical_profile_is_described_but_not_misused_as_frame_fading():
    study = Study(raw={
        "propagation": {
            "profiles": {"rain": {"model": "custom.p618", "mode": "statistical"}},
            "assignments": {"ngso_fs": "rain"},
        }
    })
    runner = RadioStudyRunner(Scenario(), study,
                              propagation_adapters={"custom.p618": lambda **kwargs: 1.0},
                              model_registry=lambda _: (_ for _ in ()).throw(KeyError()))
    assert runner.plan.preflight_report()["execution_capabilities"]["statistical"] is False
    with pytest.raises(StudyPlanError, match="statistical/stochastic study operators"):
        runner.run()  # must fail before attempting trajectory I/O


@pytest.mark.pyitu
def test_auto_precision_is_resolved_after_trajectory_precision_is_known():
    from satellitic.analysis.study import PropagationContext, PropagationProfile
    context = PropagationContext(
        {"gas": PropagationProfile("gas", "custom.gas", backend="jax")},
        {"gas": lambda **kwargs: 0.0}, precision="auto",
    )
    assert context.precision is None
    assert context._jax_precision_pending is True
    context.configure_precision("float64")
    assert context.precision == "float64"
    assert context._jax_precision_configured is True


@pytest.mark.pyitu
def test_pyitu_p676_adapter_batches_spectral_frequencies_with_one_ray_sample():
    pytest.importorskip('pyitu')
    from satellitic.analysis.study import (
        PropagationProfile, PropagationAdapter, PyITUP676BatchAdapter,
    )

    calls = []
    def provider(**kwargs):
        calls.append(kwargs)
        return {
            'pressure_dry_hpa': np.asarray([[[800.0, 500.0], [800.0, 500.0]]]),
            'vapour_pressure_hpa': np.asarray([[[10.0, 1.0], [10.0, 1.0]]]),
            'temperature_k': np.asarray([[[280.0, 250.0], [280.0, 250.0]]]),
            'segment_length_km': np.asarray([[[1.0, 1.0], [1.0, 1.0]]]),
        }

    profile = PropagationProfile(
        id='p676', model='itu-r-p.676-13-annex-1', edition='13', backend='numpy'
    )
    function = PyITUP676BatchAdapter(provider)
    adapter = PropagationAdapter(profile, function)
    results = adapter.evaluate_spectrum(
        np.asarray([10e9, 60e9]), geometry=object(),
        elevation_deg=np.asarray([[30.0, 30.0]])
    )
    assert len(calls) == 1
    assert len(results) == 2
    assert results[0].attenuation_db.shape == (1, 2)
    assert results[1].attenuation_db.shape == (1, 2)
    assert not np.allclose(results[0].attenuation_db, results[1].attenuation_db)

    pytest.importorskip('jax')
    jax_calls = []
    def jax_provider(**kwargs):
        jax_calls.append(kwargs)
        return provider(**kwargs)
    jax_profile = PropagationProfile(
        id='p676-jax', model='itu-r-p.676-13-annex-1', edition='13', backend='jax'
    )
    jax_adapter = PropagationAdapter(jax_profile, PyITUP676BatchAdapter(jax_provider))
    jax_results = jax_adapter.evaluate_spectrum(
        np.asarray([10e9, 60e9]), geometry=object(),
        elevation_deg=np.asarray([[30.0, 30.0]])
    )
    assert len(jax_calls) == 1
    assert jax_results[0].attenuation_db.shape == (1, 2)
    assert jax_results[1].attenuation_db.shape == (1, 2)
    assert not np.allclose(jax_results[0].attenuation_db, jax_results[1].attenuation_db)
    np.testing.assert_allclose(jax_results[0].attenuation_db, results[0].attenuation_db, rtol=2e-5)
    np.testing.assert_allclose(jax_results[1].attenuation_db, results[1].attenuation_db, rtol=2e-5)


@pytest.mark.pyitu
def test_pyitu_p619_gaseous_adapter_scalar_and_spectrum(tmp_path):
    import numpy as np
    from pyitu.p835 import atmosphere_environment, water_vapour_density
    from satellitic.analysis import (PropagationProfile, PropagationContext,
        make_pyitu_p619_gas_adapter)

    z = np.linspace(0.0, 100.0, 1001)
    pressure, _, temperature, _ = atmosphere_environment(Z=z)
    rho = water_vapour_density(z, pressure, temperature)

    def provider(**kwargs):
        return {
            "profile_height_km_amsl": z,
            "pressure_total_hpa": pressure,
            "temperature_k": temperature,
            "water_vapour_density_g_m3": rho,
            "earth_elevation_deg": np.array([[30.0, 45.0], [60.0, 90.0]]),
            "space_station_altitude_km": 1200.0,
            "earth_station_altitude_km": 0.0,
        }

    profile = PropagationProfile(id="p619", model="itu-r-p.619-6-attachment-c-gases", edition="6")
    adapter = make_pyitu_p619_gas_adapter(provider)
    context = PropagationContext({"p619": profile}, {"p619": adapter})
    result = context.adapters["p619"](frequency_hz=83.5e9)
    assert result.attenuation_db.shape == (2, 2)
    assert np.all(np.isfinite(result.attenuation_db))
    spectrum = context.adapters["p619"].evaluate_spectrum([71e9, 83.5e9], )
    assert len(spectrum) == 2
    assert spectrum[0].attenuation_db.shape == (2, 2)
    assert spectrum[0].components_db["gaseous"].shape == (2, 2)


@pytest.mark.pyitu
def test_pyitu_terrain_diffraction_adapter_delta_bullington_contract_and_spectrum():
    import numpy as np
    from satellitic.analysis import (PropagationProfile, PropagationContext,
        make_pyitu_terrain_diffraction_adapter)

    distance = np.linspace(0.0, 50.0, 251)
    terrain = np.full_like(distance, 100.0)
    terrain += 60.0*np.exp(-0.5*((distance-25.0)/0.7)**2)

    def provider(**kwargs):
        return {"profile_distance_km": distance,
                "terrain_height_m_amsl": terrain,
                "tx_antenna_height_agl_m": 30.0,
                "rx_antenna_height_agl_m": 30.0,
                "data_quality": {"dem_resolution_m": 30.0, "vertical_datum": "EGM2008"}}

    profile = PropagationProfile(id="terrain", model="itu-r-p.526-16-delta-bullington", edition="16")
    adapter = make_pyitu_terrain_diffraction_adapter(provider)
    context = PropagationContext({"terrain": profile}, {"terrain": adapter})
    result = context.adapters["terrain"](frequency_hz=1e9)
    assert np.isfinite(float(result.attenuation_db))
    assert result.terrain_diffraction["contract_version"] == "1.0"
    assert result.terrain_diffraction["mechanism"] == "general_terrestrial_delta_bullington"
    assert result.terrain_diffraction["data_quality"]["dem_resolution_m"] == 30.0
    spectrum = context.adapters["terrain"].evaluate_spectrum([1e9, 2e9])
    assert len(spectrum) == 2
    assert all(r.terrain_diffraction["contract_version"] == "1.0" for r in spectrum)
    assert [r.terrain_diffraction["frequency_ghz"] for r in spectrum] == [1.0, 2.0]
    assert all(np.isfinite(float(r.attenuation_db)) for r in spectrum)


@pytest.mark.pyitu
def test_pyitu_terrain_diffraction_adapter_negative_elevation_is_explicit():
    import numpy as np
    import pytest
    from satellitic.analysis import (PropagationProfile, PropagationContext,
        make_pyitu_terrain_diffraction_adapter, StudyPlanError)

    distance = np.linspace(0.0, 12.0, 121)
    ray = 0.20 - 0.00055*distance + 0.000015*distance**2
    terrain = ray*1000.0 - 20.0
    terrain[(distance >= 4.0) & (distance <= 5.0)] += 75.0

    def provider(**kwargs):
        return {"terrain_distance_km": distance,
                "terrain_height_m_amsl": terrain,
                "ray_height_km_amsl": ray,
                "apparent_elevation_deg": -0.5,
                "slant_path_length_km": 1500.0}

    profile = PropagationProfile(id="slant", model="itu-r-p.619-6-p.526-16-slant-path-diffraction",
                                 edition="P.619-6/P.526-16")
    context = PropagationContext({"slant": profile},
                                 {"slant": make_pyitu_terrain_diffraction_adapter(provider)})
    with pytest.raises(StudyPlanError, match="allow_negative_elevation"):
        context.adapters["slant"](frequency_hz=20e9)

    enabled = PropagationProfile(id="slant", model=profile.model, edition=profile.edition,
                                 parameters={"allow_negative_elevation": True})
    context = PropagationContext({"slant": enabled},
                                 {"slant": make_pyitu_terrain_diffraction_adapter(provider)})
    result = context.adapters["slant"](frequency_hz=20e9)
    assert result.terrain_diffraction["contract_version"] == "1.0"
    assert result.terrain_diffraction["geometry"]["apparent_elevation_deg"] == -0.5


def test_study_result_rejects_non_finite_json_values(tmp_path):
    result = StudyResult("complete", {"metric": float("nan")}, {})
    with pytest.raises(ValueError, match="Out of range float values"):
        result.write_json(tmp_path / "invalid.json")


def test_execution_manifest_records_configuration_and_input_fingerprints(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import satellitic.analysis.link_pipeline as pipeline

    trajectory = tmp_path / "run.trjx"
    trajectory.write_bytes(b"trajectory-data")
    scenario = SimpleNamespace(
        name="manifest-scenario", source_path=None, raw={"scenario": {"name": "manifest-scenario"}},
        trajectory_path=trajectory, metadata_path=tmp_path / "run.meta.json",
        ledger_path=tmp_path / "run.ledger.json", links=(),
        configuration_provenance={"TX": {"transmitter.power_dbw": "global.radio_defaults.transmitter"}},
    )
    study = Study(raw={"propagation": {}})

    class FakeAnalyzer:
        execution_dtype = np.dtype("float64")

        def __init__(self, *args, **kwargs):
            pass

        def preflight_report(self):
            return {"ready": True}

        def run(self):
            return {"status": "complete", "frames": 3}

    monkeypatch.setattr(pipeline, "RadioLinkAnalyzer", FakeAnalyzer)
    result = RadioStudyRunner(scenario, study).run()
    manifest = result.manifest
    assert manifest["schema"] == "satellitic.execution_manifest"
    assert manifest["inputs"]["trajectory"]["size_bytes"] == len(b"trajectory-data")
    assert len(manifest["inputs"]["scenario"]["sha256"]) == 64
    assert manifest["configuration_provenance"]["TX"]["transmitter.power_dbw"] == "global.radio_defaults.transmitter"
