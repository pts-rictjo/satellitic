"""Public package interface for Satellitic."""

# The simulation and analysis geometry use SI coordinates at planetary and
# astronomical scales.  Enable JAX float64 once, before importing modules that
# create JAX arrays or compile kernels.  Individual workflows still select
# float32/float64 explicitly through array dtypes.
try:
    import jax as _jax
    _jax.config.update("jax_enable_x64", True)
except (ImportError, OSError):
    _jax = None

name = "satellitic"
__version__ = "0.3.27"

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
