import numpy as np
import pytest

from satellitic.analysis import (
    LinkGeometryBatch,
    build_spherical_atmospheric_rays,
    PyITUAtmosphereRayProvider,
)

R_EARTH = 6_371_000.0


def geometry(satellite_position, *, valid=True, ground=(R_EARTH, 0.0, 0.0),
             times=(0.0,), spin=(0.0, 0.0, 1.0), rate=0.0, prime=0.0):
    sat = np.asarray(satellite_position, dtype=float)
    if sat.ndim == 1:
        sat = np.broadcast_to(sat, (len(times), 1, 3)).copy()
    return LinkGeometryBatch(
        time_s=np.asarray(times, dtype=float),
        distance_m=np.linalg.norm(sat - np.asarray(ground), axis=-1),
        azimuth_deg=np.zeros(sat.shape[:2]),
        elevation_deg=np.full(sat.shape[:2], 90.0),
        line_of_sight_sat_to_ground=np.zeros_like(sat),
        satellite_position_relative_m=sat,
        satellite_position_inertial_m=sat,
        ground_position_inertial_m=np.broadcast_to(ground, (len(times), 3)),
        ground_position_body_fixed_m=np.asarray(ground, dtype=float),
        planet_center_inertial_m=np.zeros((len(times), 3)),
        ground_latitude_deg=0.0,
        ground_longitude_deg=0.0,
        ground_height_m=0.0,
        spin_axis_inertial=spin,
        angular_rate_rad_s=rate,
        prime_meridian_angle_rad=prime,
        valid_mask=np.full(sat.shape[:2], valid, dtype=bool),
    )


def test_vertical_ray_clips_at_atmosphere_top_and_has_expected_midpoints():
    g = geometry((R_EARTH + 500_000.0, 0.0, 0.0))
    rays = build_spherical_atmospheric_rays(
        g, reference_radius_m=R_EARTH, atmosphere_top_km=100.0, segment_count=4
    )
    np.testing.assert_allclose(rays.path_length_km, [[100.0]], atol=1e-10)
    np.testing.assert_allclose(rays.segment_length_km, [[[25.0] * 4]])
    np.testing.assert_allclose(rays.altitude_km_amsl[0, 0], [12.5, 37.5, 62.5, 87.5], atol=1e-10)
    np.testing.assert_allclose(rays.latitude_deg, 0.0, atol=1e-12)
    np.testing.assert_allclose(rays.longitude_deg, 0.0, atol=1e-12)
    assert rays.valid_segment_mask.all()


def test_oblique_ray_intersects_shell_and_segments_sum_to_clipped_path():
    elevation = np.deg2rad(10.0)
    direction = np.array([np.sin(elevation), np.cos(elevation), 0.0])
    sat = np.array([R_EARTH, 0.0, 0.0]) + direction * 2_000_000.0
    rays = build_spherical_atmospheric_rays(
        geometry(sat), reference_radius_m=R_EARTH,
        atmosphere_top_km=100.0, segment_count=80,
    )
    assert rays.path_length_km[0, 0] > 100.0
    assert rays.path_length_km[0, 0] < 2_000.0
    np.testing.assert_allclose(
        rays.segment_length_km.sum(axis=-1), rays.path_length_km, rtol=1e-13, atol=1e-12
    )
    # The final midpoint is below the 100 km shell and all points are within it.
    assert np.max(rays.altitude_km_amsl) < 100.0
    assert np.min(rays.altitude_km_amsl) >= 0.0


def test_invalid_geometry_is_masked_without_nonzero_path():
    g = geometry((R_EARTH + 500_000.0, 0.0, 0.0), valid=False)
    rays = build_spherical_atmospheric_rays(g, reference_radius_m=R_EARTH, segment_count=8)
    assert not rays.valid_segment_mask.any()
    assert rays.path_length_km[0, 0] == 0.0
    assert not rays.segment_length_km.any()


def test_rotating_frame_is_applied_before_ray_coordinates():
    angle = 0.4
    c, s = np.cos(angle), np.sin(angle)
    # Inertial position is the body-fixed radial position rotated +angle around z.
    sat_body = np.array([R_EARTH + 500_000.0, 0.0, 0.0])
    sat_inertial = np.array([c * sat_body[0], s * sat_body[0], 0.0])
    g = geometry(sat_inertial, rate=0.0, prime=angle)
    rays = build_spherical_atmospheric_rays(g, reference_radius_m=R_EARTH, segment_count=4)
    np.testing.assert_allclose(rays.longitude_deg, 0.0, atol=1e-10)


@pytest.mark.pyitu
def test_pyitu_provider_samples_preloaded_field():
    pyitu = pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField

    lat = np.array([-1.0, 1.0])
    lon = np.array([-1.0, 1.0])
    alt = np.broadcast_to(np.array([0.0, 50.0, 100.0]), (2, 2, 3)).copy()
    pressure = np.broadcast_to(np.array([1000.0, 500.0, 200.0]), (2, 2, 3)).copy()
    temperature = np.broadcast_to(np.array([290.0, 250.0, 210.0]), (2, 2, 3)).copy()
    rho = np.broadcast_to(np.array([7.0, 1.0, 0.1]), (2, 2, 3)).copy()
    field = AtmosphericField(
        lat, lon, alt, pressure, temperature, rho,
        AtmosphereMetadata("test", "synthetic test field", "test", None),
    )
    provider = PyITUAtmosphereRayProvider(
        field, reference_radius_m=R_EARTH, segment_count=4
    )
    assert provider.atmosphere_top_km == 100.0
    g = geometry((R_EARTH + 500_000.0, 0.0, 0.0))
    rays = provider(profile=None, context=None, geometry=g)
    assert rays["pressure_dry_hpa"].shape == (1, 1, 4)
    assert rays["valid_segment_mask"].all()
    assert np.all(rays["temperature_k"] > 0)
    assert np.all(rays["segment_length_km"] > 0)


@pytest.mark.pyitu
def test_pyitu_provider_rejects_top_above_prepared_field_coverage():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import StudyPlanError

    axis = np.array([-1.0, 1.0])
    alt = np.broadcast_to(np.array([0.0, 30.0, 70.0]), (2, 2, 3)).copy()
    field = AtmosphericField(
        axis, axis, alt,
        np.full((2, 2, 3), 500.0),
        np.full((2, 2, 3), 250.0),
        np.full((2, 2, 3), 1.0),
        AtmosphereMetadata("test", "synthetic", "test", None),
    )
    with pytest.raises(ValueError, match="common vertical coverage"):
        PyITUAtmosphereRayProvider(
            field, reference_radius_m=R_EARTH, atmosphere_top_km=100.0
        )


@pytest.mark.pyitu
def test_pyitu_p676_adapter_executes_geometry_to_path_integration():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import PropagationProfile, make_pyitu_p676_batch_adapter

    axis = np.array([-1.0, 1.0])
    alt = np.broadcast_to(np.array([0.0, 50.0, 100.0]), (2, 2, 3)).copy()
    pressure = np.broadcast_to(np.array([1013.0, 500.0, 1.0]), (2, 2, 3)).copy()
    temperature = np.broadcast_to(np.array([288.0, 250.0, 200.0]), (2, 2, 3)).copy()
    rho = np.broadcast_to(np.array([7.5, 1.0, 0.001]), (2, 2, 3)).copy()
    field = AtmosphericField(
        axis, axis, alt, pressure, temperature, rho,
        AtmosphereMetadata("test", "synthetic", "test", None),
    )
    provider = PyITUAtmosphereRayProvider(
        field, reference_radius_m=R_EARTH, segment_count=16
    )
    profile = PropagationProfile(
        id="p676-test", model="itu-r-p.676-13-annex-1", edition="13",
        mode="deterministic", backend="numpy",
    )
    adapter = make_pyitu_p676_batch_adapter(provider)
    result = adapter(
        profile=profile, context=None, frequency_hz=10e9,
        geometry=geometry((R_EARTH + 500_000.0, 0.0, 0.0)),
    )
    assert result.model == profile.model
    assert result.mode == "deterministic"
    assert result.attenuation_db.shape == (1, 1)
    assert np.isfinite(result.attenuation_db).all()
    assert result.attenuation_db[0, 0] > 0.0
    assert result.diagnostics["ray_segment_count"] == 16

    pytest.importorskip("jax")
    from pyitu import configure_jax_precision
    configure_jax_precision("float64")
    jax_profile = PropagationProfile(
        id="p676-test-jax", model="itu-r-p.676-13-annex-1", edition="13",
        mode="deterministic", backend="jax",
    )
    jax_result = make_pyitu_p676_batch_adapter(provider)(
        profile=jax_profile, context=None, frequency_hz=10e9,
        geometry=geometry((R_EARTH + 500_000.0, 0.0, 0.0)),
    )
    np.testing.assert_allclose(
        jax_result.attenuation_db, result.attenuation_db, rtol=2e-8, atol=2e-9
    )


def test_downward_ray_is_not_integrated_through_the_body():
    # Satellite is slightly below the local horizon from the ground point.
    elevation = np.deg2rad(-5.0)
    direction = np.array([np.sin(elevation), np.cos(elevation), 0.0])
    sat = np.array([R_EARTH, 0.0, 0.0]) + direction * 500_000.0
    rays = build_spherical_atmospheric_rays(
        geometry(sat), reference_radius_m=R_EARTH, segment_count=16
    )
    assert not rays.valid_segment_mask.any()
    assert rays.path_length_km[0, 0] == 0.0


@pytest.mark.pyitu
def test_region_manager_plans_antimeridian_as_two_tiles():
    pytest.importorskip("pyitu")
    from satellitic.analysis import AtmosphereRegionManager

    class Source:
        def metadata(self):
            from pyitu.atmosphere import AtmosphereMetadata
            return AtmosphereMetadata("fake", "fake", "test", None,
                                      latitude_resolution_deg=0.25,
                                      longitude_resolution_deg=0.25)
        def load_region(self, latitude_bounds, longitude_bounds, *, margin_deg=0.25):
            raise AssertionError("tile loading is not needed for this planner-only test")

    manager = AtmosphereRegionManager(Source(), max_longitude_span_deg=90.0)
    regions = manager._longitude_regions(np.array([179.2, 179.8, -179.7, -179.1]))
    assert regions == [(179.2, 180.0), (-180.0, -179.1)]
    with pytest.raises(Exception, match="reduce trajectory chunk size"):
        manager._longitude_regions(np.array([-150.0, 0.0, 150.0]))


@pytest.mark.pyitu
def test_region_manager_and_provider_load_a_local_tile():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import AtmosphereRegionManager

    class Source:
        def metadata(self):
            return AtmosphereMetadata("fake", "synthetic", "test", None,
                                      latitude_resolution_deg=0.25,
                                      longitude_resolution_deg=0.25)
        def load_region(self, latitude_bounds, longitude_bounds, *, margin_deg=0.25):
            lat = np.linspace(max(-90, latitude_bounds[0] - margin_deg),
                              min(90, latitude_bounds[1] + margin_deg), 3)
            lon = np.linspace(max(-180, longitude_bounds[0] - margin_deg),
                              min(180, longitude_bounds[1] + margin_deg), 3)
            alt_axis = np.array([0.0, 50.0, 100.0])
            shape = (lat.size, lon.size, alt_axis.size)
            alt = np.broadcast_to(alt_axis, shape).copy()
            p = np.broadcast_to(np.array([1013.0, 500.0, 1.0]), shape).copy()
            t = np.broadcast_to(np.array([288.0, 250.0, 200.0]), shape).copy()
            rho = np.broadcast_to(np.array([7.5, 1.0, 0.001]), shape).copy()
            return AtmosphericField(lat, lon, alt, p, t, rho, self.metadata())

    manager = AtmosphereRegionManager(Source(), margin_deg=0.5)
    provider = PyITUAtmosphereRayProvider(manager, reference_radius_m=R_EARTH,
                                          segment_count=8)
    g = geometry((R_EARTH + 500_000.0, 0.0, 0.0))
    rays = provider(profile=None, context=None, geometry=g)
    assert rays["valid_segment_mask"].all()
    assert rays["atmosphere_top_km"] == 100.0
    assert len(manager._tiles) == 1
    # A repeated call should use the in-memory tile cache.
    provider(profile=None, context=None, geometry=g)
    assert len(manager._tiles) == 1


@pytest.mark.pyitu
def test_p676_segment_convergence_reports_successive_differences():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import run_p676_segment_convergence

    axis = np.array([-1.0, 1.0])
    alt = np.broadcast_to(np.array([0.0, 50.0, 100.0]), (2, 2, 3)).copy()
    pressure = np.broadcast_to(np.array([1013.0, 500.0, 1.0]), (2, 2, 3)).copy()
    temperature = np.broadcast_to(np.array([288.0, 250.0, 200.0]), (2, 2, 3)).copy()
    rho = np.broadcast_to(np.array([7.5, 1.0, 0.001]), (2, 2, 3)).copy()
    field = AtmosphericField(axis, axis, alt, pressure, temperature, rho,
                             AtmosphereMetadata("test", "synthetic", "test", None))
    provider = PyITUAtmosphereRayProvider(field, reference_radius_m=R_EARTH)
    result = run_p676_segment_convergence(
        geometry((R_EARTH + 500_000.0, 0.0, 0.0)), provider,
        frequency_hz=10e9, segment_counts=(8, 16, 32), tolerance_db=1.0)
    assert result.segment_counts == (8, 16, 32)
    assert len(result.max_abs_delta_db) == 2
    assert result.converged
    assert len(result.max_relative_delta) == 2
    assert result.attenuation_db[-1].shape == (1, 1)
    relative_strict = run_p676_segment_convergence(
        geometry((R_EARTH + 500_000.0, 0.0, 0.0)), provider,
        frequency_hz=10e9, segment_counts=(8, 16, 32),
        tolerance_db=1.0, relative_tolerance=1e-20)
    assert not relative_strict.converged


@pytest.mark.pyitu
def test_region_manager_samples_real_ray_crossing_antimeridian():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import AtmosphereRegionManager

    class Source:
        def metadata(self):
            return AtmosphereMetadata("fake", "synthetic", "test", None,
                                      latitude_resolution_deg=0.25,
                                      longitude_resolution_deg=0.25)
        def load_region(self, latitude_bounds, longitude_bounds, *, margin_deg=0.25):
            lat = np.linspace(max(-90, latitude_bounds[0] - margin_deg),
                              min(90, latitude_bounds[1] + margin_deg), 3)
            lon = np.linspace(max(-180, longitude_bounds[0] - margin_deg),
                              min(180, longitude_bounds[1] + margin_deg), 3)
            alt_axis = np.array([0.0, 50.0, 100.0])
            shape = (lat.size, lon.size, alt_axis.size)
            return AtmosphericField(
                lat, lon, np.broadcast_to(alt_axis, shape).copy(),
                np.broadcast_to(np.array([1013.0, 500.0, 1.0]), shape).copy(),
                np.broadcast_to(np.array([288.0, 250.0, 200.0]), shape).copy(),
                np.broadcast_to(np.array([7.5, 1.0, 0.001]), shape).copy(),
                self.metadata())

    lon_ground = np.deg2rad(179.0)
    lon_sat = np.deg2rad(-161.0)
    ground = R_EARTH * np.array([np.cos(lon_ground), np.sin(lon_ground), 0.0])
    sat = (R_EARTH + 500_000.0) * np.array([np.cos(lon_sat), np.sin(lon_sat), 0.0])
    sat = sat.reshape(1, 1, 3)
    g = LinkGeometryBatch(
        time_s=np.array([0.0]), distance_m=np.array([[np.linalg.norm(sat[0, 0] - ground)]]),
        azimuth_deg=np.zeros((1, 1)), elevation_deg=np.full((1, 1), 60.0),
        line_of_sight_sat_to_ground=np.zeros_like(sat),
        satellite_position_relative_m=sat, satellite_position_inertial_m=sat,
        ground_position_inertial_m=ground.reshape(1, 3),
        ground_position_body_fixed_m=ground, planet_center_inertial_m=np.zeros((1, 3)),
        ground_latitude_deg=0.0, ground_longitude_deg=179.0, ground_height_m=0.0,
        spin_axis_inertial=(0.0, 0.0, 1.0), angular_rate_rad_s=0.0,
        prime_meridian_angle_rad=0.0, valid_mask=np.ones((1, 1), dtype=bool))
    manager = AtmosphereRegionManager(Source(), margin_deg=0.5,
                                      max_longitude_span_deg=90.0)
    provider = PyITUAtmosphereRayProvider(manager, reference_radius_m=R_EARTH,
                                          segment_count=16)
    result = provider(profile=None, context=None, geometry=g)
    assert result["valid_segment_mask"].all()
    assert len(manager._tiles) == 2


@pytest.mark.pyitu
def test_provider_coverage_failure_includes_pyitu_corner_diagnostics():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis.atmosphere import PyITUAtmosphereRayProvider

    axis = np.array([59.25, 59.50])
    lon = np.array([18.00, 18.25])
    alt_axis = np.array([0.030, 50.0, 100.0])
    shape = (2, 2, 3)
    field = AtmosphericField(
        axis, lon, np.broadcast_to(alt_axis, shape).copy(),
        np.broadcast_to(np.array([1000.0, 500.0, 1.0]), shape).copy(),
        np.broadcast_to(np.array([280.0, 250.0, 200.0]), shape).copy(),
        np.broadcast_to(np.array([5.0, 1.0, 0.001]), shape).copy(),
        AtmosphereMetadata("test", "synthetic", "test", None),
    )
    uncovered = np.array([[[True]]])
    details = PyITUAtmosphereRayProvider._diagnose_uncovered_samples(
        [field], np.array([[[59.33257]]]), np.array([[[18.07]]]),
        np.array([[[0.025]]]), uncovered,
    )
    assert details[0]["inside_horizontal_tile"]
    assert "pressure_total_hpa_below_range" in details[0]["reasons"]
    assert len(details[0]["corners"]) == 4


@pytest.mark.pyitu
def test_provider_opt_in_lower_boundary_extension_reports_per_column():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import StudyPlanError

    axis = np.array([-1.0, 1.0])
    alt_axis = np.array([0.030, 0.060, 0.100])
    shape = (2, 2, 3)
    field = AtmosphericField(
        axis, axis, np.broadcast_to(alt_axis, shape).copy(),
        np.broadcast_to(np.array([1008.0, 700.0, 300.0]), shape).copy(),
        np.broadcast_to(np.array([280.0, 260.0, 220.0]), shape).copy(),
        np.broadcast_to(np.array([6.7, 3.0, 0.1]), shape).copy(),
        AtmosphereMetadata("test", "synthetic", "test", None),
    )
    g = geometry((R_EARTH + 500_000.0, 0.0, 0.0))
    strict = PyITUAtmosphereRayProvider(
        field, reference_radius_m=R_EARTH, atmosphere_top_km=0.1, segment_count=4)
    with pytest.raises(StudyPlanError, match="does not extrapolate"):
        strict(profile=None, context=None, geometry=g)

    provider = PyITUAtmosphereRayProvider(
        field, reference_radius_m=R_EARTH, atmosphere_top_km=0.1,
        segment_count=4, lower_boundary_extension_max_m=20.0)
    result = provider(profile=None, context=None, geometry=g)
    assert result["valid_segment_mask"].all()
    report = result["near_surface_extension"]
    assert report["target_minimum_ray_altitude_km_amsl"] == pytest.approx(0.0125)
    assert report["is_itu_r_p835_extrapolation"] is False
    assert report["tiles"][0]["extended_column_count"] == 4
    assert report["tiles"][0]["max_applied_extension_m"] == pytest.approx(17.5)
    assert provider.extension_reports[0]["segment_count"] == 4


@pytest.mark.pyitu
def test_provider_lower_boundary_extension_rejects_excessive_gap():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import StudyPlanError
    axis = np.array([-1.0, 1.0])
    alt_axis = np.array([0.030, 0.060, 0.100])
    shape = (2, 2, 3)
    field = AtmosphericField(
        axis, axis, np.broadcast_to(alt_axis, shape).copy(),
        np.broadcast_to(np.array([1008.0, 700.0, 300.0]), shape).copy(),
        np.broadcast_to(np.array([280.0, 260.0, 220.0]), shape).copy(),
        np.broadcast_to(np.array([6.7, 3.0, 0.1]), shape).copy(),
        AtmosphereMetadata("test", "synthetic", "test", None),
    )
    provider = PyITUAtmosphereRayProvider(
        field, reference_radius_m=R_EARTH, atmosphere_top_km=0.1,
        segment_count=4, lower_boundary_extension_max_m=10.0)
    with pytest.raises(StudyPlanError, match="does not extrapolate"):
        provider(profile=None, context=None, geometry=geometry((R_EARTH + 500_000.0, 0.0, 0.0)))


@pytest.mark.pyitu
def test_region_manager_common_top_uses_jointly_valid_atmospheric_levels():
    pytest.importorskip("pyitu")
    from pyitu.atmosphere import AtmosphereMetadata, AtmosphericField
    from satellitic.analysis import AtmosphereRegionManager

    axis = np.array([0.0, 1.0])
    z_axis = np.array([0.0, 50.0, 100.0])
    shape = (2, 2, 3)
    z = np.broadcast_to(z_axis, shape).copy()
    p = np.broadcast_to(np.array([1000.0, 500.0, 1.0]), shape).copy()
    t = np.broadcast_to(np.array([288.0, 250.0, 200.0]), shape).copy()
    rho = np.broadcast_to(np.array([7.0, 1.0, 0.001]), shape).copy()
    p[1, 1, 2] = np.nan  # altitude exists, but the state is not jointly valid
    field = AtmosphericField(axis, axis, z, p, t, rho,
        AtmosphereMetadata("test", "joint coverage", "annual", None))
    assert AtmosphereRegionManager._common_top([field]) == 50.0

    p[1, 1, 2] = 1.0
    p[1, 1, 1] = np.nan  # an internal hole must not be silently bridged
    with pytest.raises(Exception, match="missing atmospheric states inside"):
        AtmosphereRegionManager._common_top([field])
