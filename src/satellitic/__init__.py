"""Public package interface for Satellitic."""

name = "satellitic"
__version__ = "0.1.42"

from .ephemeris import (
    SolarSystemDefinition,
    compare_states_to_horizons,
    load_solar_system,
)
from .planetprofiler import load_planet_profile
from .validation import validate_solar_system

__all__ = [
    "SolarSystemDefinition",
    "compare_states_to_horizons",
    "load_solar_system",
    "load_planet_profile",
    "validate_solar_system",
]
