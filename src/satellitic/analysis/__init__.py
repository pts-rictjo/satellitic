"""Scenario-driven analysis tools; no SGP4/TLE dependency in this package."""
from .scenario import AnalysisScenario, StudyRecipe, ScenarioError
from .trajectory import TrajectorySource, TrajectoryBatch, TrajectoryError
from .visibility import (
    VisibilityAnalyzer, VisibilityBatchResult, BaselineAnalyzer, BaselineBatchResult,
)
from .pointing import PointingSample, PointingError, resolve_pointing
from .link_pipeline import RadioLinkAnalyzer, RadioLinkBatchResult, RadioLinkError
from .avoidance import (AvoidanceError, AngularAvoidanceResult, angular_avoidance_keep_mask, combine_eligibility_mask)
from .radio import (
    RadioError, LinkGeometry, enu_basis, ecef_los_to_az_el,
    antenna_gain_dbi, spectral_overlap_hz, free_space_path_loss_db,
    received_power_dbw, pfd_dbw_m2, thermal_noise_dbw,
    aggregate_interference_dbw, interference_ratios,
    apply_pyitu_attenuation, pyitu_p676_batch, pyitu_p838_rain_specific_attenuation,
    ground_link_geometry, satellite_ground_geometry, inertial_to_body_fixed,
    apply_ngso_gso_avoidance,
)

__all__ = [
    'AnalysisScenario', 'StudyRecipe', 'ScenarioError',
    'TrajectorySource', 'TrajectoryBatch', 'TrajectoryError',
    'VisibilityAnalyzer', 'VisibilityBatchResult', 'BaselineAnalyzer', 'BaselineBatchResult',
    'PointingSample', 'PointingError', 'resolve_pointing',
    'RadioLinkAnalyzer', 'RadioLinkBatchResult', 'RadioLinkError',
    'AvoidanceError', 'AngularAvoidanceResult', 'angular_avoidance_keep_mask', 'combine_eligibility_mask',
    'RadioError', 'LinkGeometry', 'enu_basis', 'ecef_los_to_az_el',
    'antenna_gain_dbi', 'spectral_overlap_hz', 'free_space_path_loss_db',
    'received_power_dbw', 'pfd_dbw_m2', 'thermal_noise_dbw',
    'aggregate_interference_dbw', 'interference_ratios',
    'apply_pyitu_attenuation', 'pyitu_p676_batch', 'pyitu_p838_rain_specific_attenuation',
    'ground_link_geometry', 'satellite_ground_geometry', 'inertial_to_body_fixed',
    'apply_ngso_gso_avoidance',
]
