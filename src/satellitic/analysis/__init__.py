"""Scenario-driven analysis tools; no SGP4/TLE dependency in this package."""
from .scenario import AnalysisScenario, StudyRecipe, ScenarioError
from .trajectory import TrajectorySource, TrajectoryBatch, TrajectoryError
from .frames import TrajectoryFrameAdapter, FrameDescription, FrameAdapterError
from .earth_orientation import (EarthOrientationError, Iau2006EarthOrientationProvider,
                                StationGeometry, station_geometry_wgs84, itrf_los_to_az_el)
from .visibility import (
    VisibilityAnalyzer, VisibilityBatchResult, BaselineAnalyzer, BaselineBatchResult,
)
from .pointing import PointingSample, PointingError, resolve_pointing
from .pointing_sweep import PointingSweepResult, PointingSweepError, sweep_receiver_pointing
from .link_pipeline import RadioLinkAnalyzer, RadioLinkBatchResult, RadioLinkError
from .pfd_mask import ElevationPFDMask, PFDMaskError
from .statistics import TemporalStatisticsOperator, TemporalStatisticsResult, TemporalStatisticsError
from .study import (StudyPlan, StudyPlanError, RadioStudyRunner, StudyResult,
                    PropagationProfile, PropagationOutput, PropagationContext, PropagationAdapter,
                    PyITUP676BatchAdapter, make_pyitu_p676_batch_adapter,
                    PyITUP619GasAdapter, make_pyitu_p619_gas_adapter,
                    PyITUTerrainDiffractionAdapter, make_pyitu_terrain_diffraction_adapter,
                    LinkGeometryBatch)
from .ray_geometry import AtmosphericRayBatch, build_spherical_atmospheric_rays
from .atmosphere import PyITUAtmosphereRayProvider, AtmosphereRegionManager
from .convergence import P676ConvergenceResult, run_p676_segment_convergence, benchmark_p676_backends
from .p676_campaign import (CampaignStation, P676CampaignConfig, build_campaign_geometry,
                            analytic_spherical_shell_path_km, run_p676_clear_sky_campaign,
                            run_homogeneous_azimuth_invariance_check, compare_standard_profile_with_itur,
                            run_p835_standard_profile_reference_suite,
                            run_lower_boundary_sensitivity)
from .avoidance import (AvoidanceError, AngularAvoidanceResult, angular_avoidance_keep_mask, combine_eligibility_mask)
from .radio import (
    RadioError, LinkGeometry, enu_basis, ecef_los_to_az_el,
    antenna_gain_dbi, spectral_overlap_hz, spectral_coupling_bins, free_space_path_loss_db,
    received_power_dbw, pfd_dbw_m2, thermal_noise_dbw,
    aggregate_interference_dbw, interference_ratios,
    apply_pyitu_attenuation, pyitu_p676_batch, pyitu_p838_rain_specific_attenuation,
    ground_link_geometry, satellite_ground_geometry, inertial_to_body_fixed,
    apply_ngso_gso_avoidance,
)

__all__ = [
    'AnalysisScenario', 'StudyRecipe', 'ScenarioError',
    'TrajectorySource', 'TrajectoryBatch', 'TrajectoryError',
    'analyze_trajectory', 'write_trajectory_diagnostics_report',
    'TrajectoryFrameAdapter', 'FrameDescription', 'FrameAdapterError',
    'EarthOrientationError', 'Iau2006EarthOrientationProvider', 'StationGeometry',
    'station_geometry_wgs84', 'itrf_los_to_az_el',
    'VisibilityAnalyzer', 'VisibilityBatchResult', 'BaselineAnalyzer', 'BaselineBatchResult',
    'PointingSample', 'PointingError', 'resolve_pointing',
    'PointingSweepResult', 'PointingSweepError', 'sweep_receiver_pointing',
    'RadioLinkAnalyzer', 'RadioLinkBatchResult', 'RadioLinkError',
    'ElevationPFDMask', 'PFDMaskError',
    'TemporalStatisticsOperator', 'TemporalStatisticsResult', 'TemporalStatisticsError',
    'StudyPlan', 'StudyPlanError', 'RadioStudyRunner', 'StudyResult',
    'PropagationProfile', 'PropagationOutput', 'PropagationContext', 'PropagationAdapter',
    'PyITUP676BatchAdapter', 'make_pyitu_p676_batch_adapter',
    'PyITUP619GasAdapter', 'make_pyitu_p619_gas_adapter',
    'PyITUTerrainDiffractionAdapter', 'make_pyitu_terrain_diffraction_adapter', 'LinkGeometryBatch',
    'AtmosphericRayBatch', 'build_spherical_atmospheric_rays', 'PyITUAtmosphereRayProvider',
    'AtmosphereRegionManager', 'P676ConvergenceResult', 'run_p676_segment_convergence',
    'benchmark_p676_backends',
    'CampaignStation', 'P676CampaignConfig', 'build_campaign_geometry',
    'analytic_spherical_shell_path_km', 'run_p676_clear_sky_campaign',
    'run_homogeneous_azimuth_invariance_check', 'compare_standard_profile_with_itur',
    'run_p835_standard_profile_reference_suite', 'run_lower_boundary_sensitivity',
    'AvoidanceError', 'AngularAvoidanceResult', 'angular_avoidance_keep_mask', 'combine_eligibility_mask',
    'RadioError', 'LinkGeometry', 'enu_basis', 'ecef_los_to_az_el',
    'antenna_gain_dbi', 'spectral_overlap_hz', 'spectral_coupling_bins', 'free_space_path_loss_db',
    'received_power_dbw', 'pfd_dbw_m2', 'thermal_noise_dbw',
    'aggregate_interference_dbw', 'interference_ratios',
    'apply_pyitu_attenuation', 'pyitu_p676_batch', 'pyitu_p838_rain_specific_attenuation',
    'ground_link_geometry', 'satellite_ground_geometry', 'inertial_to_body_fixed',
    'apply_ngso_gso_avoidance',
]


def __getattr__(name):
    """Load trajectory diagnostics lazily so their module CLI stays clean."""
    if name in {"analyze_trajectory", "write_trajectory_diagnostics_report"}:
        from . import trajectory_diagnostics
        if name == "analyze_trajectory":
            return trajectory_diagnostics.analyze_trajectory
        return trajectory_diagnostics.write_report
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
