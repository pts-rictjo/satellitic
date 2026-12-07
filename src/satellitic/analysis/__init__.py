"""Scenario-driven analysis tools; no SGP4/TLE dependency in this package."""
from .scenario import AnalysisScenario, StudyRecipe, ScenarioError
from .trajectory import TrajectorySource, TrajectoryBatch, TrajectoryError
from .visibility import VisibilityAnalyzer, VisibilityBatchResult
from .pointing import PointingSample, PointingError, resolve_pointing

__all__ = [
    'AnalysisScenario', 'StudyRecipe', 'ScenarioError',
    'TrajectorySource', 'TrajectoryBatch', 'TrajectoryError',
    'VisibilityAnalyzer', 'VisibilityBatchResult',
    'PointingSample', 'PointingError', 'resolve_pointing',
]
