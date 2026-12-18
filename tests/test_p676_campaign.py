import numpy as np
import pytest

from satellitic.analysis import (
    CampaignStation, P676CampaignConfig, build_campaign_geometry,
    analytic_spherical_shell_path_km, build_spherical_atmospheric_rays,
    run_homogeneous_azimuth_invariance_check,
)


def test_default_campaign_is_432_geometry_frequency_cases():
    cfg = P676CampaignConfig()
    cfg.validate()
    assert len(cfg.stations) * len(cfg.azimuths_deg) * len(cfg.elevations_deg) == 72
    assert len(cfg.stations) * len(cfg.frequencies_ghz) == 18


def test_campaign_config_rejects_bad_segment_sequence_and_coordinates():
    with pytest.raises(ValueError, match="strictly increasing"):
        P676CampaignConfig.from_dict({"segment_counts": [16, 16, 32]})
    with pytest.raises(ValueError, match="latitude/longitude"):
        P676CampaignConfig.from_dict({"stations": [{"id": "bad", "latitude_deg": 91, "longitude_deg": 0}]})


def test_campaign_config_lower_boundary_extension_is_opt_in_and_validated():
    strict = P676CampaignConfig.from_dict({})
    assert strict.lower_boundary_extension_max_m is None
    enabled = P676CampaignConfig.from_dict({"lower_boundary_extension_max_m": 20.0})
    assert enabled.lower_boundary_extension_max_m == 20.0
    with pytest.raises(ValueError, match="non-negative"):
        P676CampaignConfig.from_dict({"lower_boundary_extension_max_m": -1.0})


def test_virtual_geometry_matches_analytic_spherical_shell_intersection():
    cfg = P676CampaignConfig(
        azimuths_deg=(0, 90, 180, 270), elevations_deg=(5, 10, 30, 90),
        frequencies_ghz=(10,), segment_counts=(16, 32), atmosphere_top_km=100.0,
        stations=(CampaignStation("test", 59.33, 18.07),),
    )
    geometry = build_campaign_geometry(cfg.stations[0], cfg)
    rays = build_spherical_atmospheric_rays(
        geometry, reference_radius_m=cfg.reference_radius_m,
        atmosphere_top_km=cfg.atmosphere_top_km, segment_count=32,
    )
    expected = [analytic_spherical_shell_path_km(
        float(e), cfg.reference_radius_m, cfg.atmosphere_top_km
    ) for e in geometry.elevation_deg.ravel()]
    np.testing.assert_allclose(rays.path_length_km.ravel(), expected, rtol=0, atol=1e-8)
    assert rays.valid_segment_mask.all()


def _homogeneous_field():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    lat = np.linspace(-10, 10, 21)
    lon = np.linspace(-10, 10, 21)
    z_axis = np.array([0.0, 20.0, 50.0, 80.0, 100.0])
    shape = (lat.size, lon.size, z_axis.size)
    z = np.broadcast_to(z_axis, shape).copy()
    p = np.broadcast_to(np.array([1013.25, 55.0, 1.0, 0.01, 0.0001]), shape).copy()
    t = np.broadcast_to(np.array([288.15, 216.7, 270.0, 195.0, 190.0]), shape).copy()
    rho = np.broadcast_to(np.array([7.5, 0.8, 0.02, 0.0001, 0.0]), shape).copy()
    return AtmosphericField(lat, lon, z, p, t, rho,
        AtmosphereMetadata("homogeneous-test", "synthetic horizontally uniform field", "test", None))


@pytest.mark.pyitu
def test_homogeneous_field_is_azimuth_invariant():
    field = _homogeneous_field()
    result = run_homogeneous_azimuth_invariance_check(
        field, CampaignStation("equator", 0, 0), reference_radius_m=6_371_000,
        atmosphere_top_km=100, frequency_ghz=22.235,
        elevation_deg=20, segment_count=64, tolerance_db=1e-7,
    )
    assert result["passed"], result
    assert result["max_azimuth_spread_db"] < 1e-7


@pytest.mark.pyitu
def test_campaign_runner_writes_a_machine_readable_report(tmp_path):
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import run_p676_clear_sky_campaign

    class SyntheticSource:
        def metadata(self):
            return AtmosphereMetadata("synthetic", "uniform test atmosphere", "test", None,
                                      latitude_resolution_deg=0.25,
                                      longitude_resolution_deg=0.25,
                                      provenance={"source_fingerprint": "synthetic-source-id"})

        def load_region(self, latitude_bounds, longitude_bounds, *, margin_deg=0.25):
            lat = np.arange(max(-90, latitude_bounds[0] - margin_deg),
                            min(90, latitude_bounds[1] + margin_deg) + 0.125, 0.25)
            lon = np.arange(max(-180, longitude_bounds[0] - margin_deg),
                            min(180, longitude_bounds[1] + margin_deg) + 0.125, 0.25)
            if lat.size < 2:
                lat = np.array([latitude_bounds[0] - 0.25, latitude_bounds[0] + 0.25])
            if lon.size < 2:
                lon = np.array([longitude_bounds[0] - 0.25, longitude_bounds[0] + 0.25])
            z_axis = np.array([0.0, 20.0, 40.0, 60.0, 80.0])
            shape = (lat.size, lon.size, z_axis.size)
            z = np.broadcast_to(z_axis, shape).copy()
            p = np.broadcast_to([1013.25, 55.0, 1.0, 0.01, 0.0001], shape).copy()
            t = np.broadcast_to([288.15, 216.7, 250.0, 220.0, 190.0], shape).copy()
            rho = np.broadcast_to([7.5, 0.8, 0.02, 0.0001, 0.0], shape).copy()
            return AtmosphericField(lat, lon, z, p, t, rho, self.metadata())

    cfg = P676CampaignConfig(
        name="smoke", azimuths_deg=(0.0, 90.0), elevations_deg=(30.0, 90.0),
        frequencies_ghz=(10.0,), segment_counts=(8, 16),
        lower_boundary_extension_max_m=20.0,
        stations=(CampaignStation("equator", 0.0, 0.0),),
    )
    output = tmp_path / "campaign.json"
    report = run_p676_clear_sky_campaign(cfg, SyntheticSource(), output_path=output)
    import json
    saved = json.loads(output.read_text())
    assert saved["schema"] == "satellitic.p676-validation-campaign.v1"
    assert report["summary"]["geometry_passed"] is True
    assert report["summary"]["path_case_count"] == 4
    assert report["cases"][0]["resolved_atmosphere_top_km"] == 80.0
    extension_runs = report["cases"][0]["near_surface_extension"]
    assert [x["segment_count"] for x in extension_runs] == [8, 16]
    assert all(x["tiles"][0]["already_covered_column_count"] > 0 for x in extension_runs)
    provenance = extension_runs[-1]["sample_provenance"]
    assert provenance["valid_ray_sample_count"] > 0
    assert provenance["extension_dependent_sample_count"] >= 0
    assert len(provenance["extension_dependent_samples_by_ray"]) == 4
    assert report["summary"]["overall_status"] == "incomplete_independent_reference_not_run"
    assert report["atmosphere"]["source_fingerprint"] == "synthetic-source-id"
    assert report["calculation_method"] == "p676_13_spatial_straight_ray_specific_attenuation"
    assert report["normative_layered_slant_path_method"] is False

    from satellitic.analysis import run_lower_boundary_sensitivity
    sensitivity = run_lower_boundary_sensitivity(
        cfg, SyntheticSource(), station_id="equator", frequency_ghz=10.0,
        rays=((0.0, 30.0),), backend="numpy",
    )
    modes = sensitivity["rays"][0]["modes"]
    assert modes["strict_native_coverage"]["status"] == "completed"
    assert modes["extended_boundary"]["status"] == "completed"
    assert modes["comparison"]["status"] == "compared"
    assert modes["comparison"]["max_abs_difference_db"] == pytest.approx(0.0, abs=1e-10)


@pytest.mark.pyitu
def test_standard_profile_reference_suite_builds_representative_p835_cases(monkeypatch):
    pytest.importorskip("pyitu")
    import satellitic.analysis.p676_campaign as campaign

    monkeypatch.setattr(campaign, "compare_standard_profile_with_itur", lambda *a, **k: {
        "status": "passed", "difference_db": 0.0,
    })
    report = campaign.run_p835_standard_profile_reference_suite()
    assert report["profile"] == "ITU-R P.835-7 Annex 1 global standard atmosphere"
    assert len(report["cases"]) == 6
    assert report["all_passed"] is True


@pytest.mark.pyitu
def test_lower_boundary_sensitivity_identifies_strict_gap_and_extended_samples():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import run_lower_boundary_sensitivity

    class LowBoundarySource:
        def metadata(self):
            return AtmosphereMetadata("low-boundary-test", "test profile", "test", None,
                                      latitude_resolution_deg=0.25,
                                      longitude_resolution_deg=0.25)

        def load_region(self, latitude_bounds, longitude_bounds, *, margin_deg=0.25):
            lat = np.array([-0.25, 0.25])
            lon = np.array([-0.25, 0.25])
            levels = np.array([0.02, 20.0, 40.0, 60.0, 80.0])
            shape = (2, 2, levels.size)
            z = np.broadcast_to(levels, shape).copy()
            p = np.broadcast_to([1010.0, 55.0, 1.0, 0.01, 0.0001], shape).copy()
            t = np.broadcast_to([288.0, 216.7, 250.0, 220.0, 190.0], shape).copy()
            rho = np.broadcast_to([7.5, 0.8, 0.02, 0.0001, 0.0], shape).copy()
            return AtmosphericField(lat, lon, z, p, t, rho, self.metadata())

    cfg = P676CampaignConfig(
        name="lower-boundary-sensitivity-test", atmosphere_top_km=80.0,
        azimuths_deg=(0.0,), elevations_deg=(90.0,), frequencies_ghz=(60.0,),
        segment_counts=(16, 2048), lower_boundary_extension_max_m=25.0,
        stations=(CampaignStation("test", 0.0, 0.0),),
    )
    result = run_lower_boundary_sensitivity(
        cfg, LowBoundarySource(), station_id="test", frequency_ghz=60.0,
        rays=((0.0, 90.0),),
    )
    modes = result["rays"][0]["modes"]
    assert modes["strict_native_coverage"]["status"] == "not_available"
    assert modes["extended_boundary"]["status"] == "completed"
    provenance = modes["extended_boundary"]["sample_provenance_by_segment_count"]
    assert provenance[0]["extension_dependent_sample_count"] == 0
    assert provenance[1]["extension_dependent_sample_count"] == 1
    assert modes["comparison"]["status"] == "not_comparable"
