"""Compatibility exports for the current Earth J2 orbital validator.

The former pointwise NumPy/JAX comparison API was removed.  New callers
should use :mod:`satellitic.validation.validate_earth_j2` directly.
"""
from .validate_earth_j2 import (
    analytical_raan_rate_rad_s,
    orbital_plane_elements,
    validate_earth_j2,
)

__all__ = [
    "analytical_raan_rate_rad_s",
    "orbital_plane_elements",
    "validate_earth_j2",
]
