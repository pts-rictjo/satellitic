"""Elevation-dependent PFD mask loading and evaluation.

Mask levels are dB(W/m²)/MHz at the receiving location. Elevation is the
arrival elevation above the local horizon. Linear interpolation is used
between explicitly supplied knots; endpoint values are held outside the
knot range. No mask is inferred or modified by this module.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np


class PFDMaskError(ValueError):
    """Invalid elevation-dependent PFD mask."""


@dataclass(frozen=True)
class ElevationPFDMask:
    elevation_deg: np.ndarray
    pfd_dbw_m2_mhz: np.ndarray
    interpolation: str = "linear"

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ElevationPFDMask":
        if not isinstance(config, Mapping):
            raise PFDMaskError("pfd_mask must be an object")
        knots = config.get("points")
        if not isinstance(knots, list) or len(knots) < 2:
            raise PFDMaskError("pfd_mask.points must contain at least two elevation/PFD knots")
        try:
            elevation = np.asarray([x["elevation_deg"] for x in knots], dtype=np.float64)
            levels = np.asarray([x["pfd_dbw_m2_mhz"] for x in knots], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise PFDMaskError("each pfd_mask point requires numeric elevation_deg and pfd_dbw_m2_mhz") from exc
        if elevation.ndim != 1 or levels.shape != elevation.shape or np.any(~np.isfinite(elevation)) or np.any(~np.isfinite(levels)):
            raise PFDMaskError("PFD mask knots must be finite one-dimensional arrays")
        if np.any((elevation < 0) | (elevation > 90)) or np.any(np.diff(elevation) <= 0):
            raise PFDMaskError("PFD mask elevations must be strictly increasing within [0, 90] degrees")
        interpolation = str(config.get("interpolation", "linear")).casefold()
        if interpolation != "linear":
            raise PFDMaskError("only linear PFD-mask interpolation is currently supported")
        return cls(elevation, levels, interpolation)

    def evaluate(self, elevation_deg):
        elevation = np.asarray(elevation_deg, dtype=np.float64)
        if np.any(~np.isfinite(elevation)):
            raise PFDMaskError("arrival elevations supplied to PFD mask must be finite")
        return np.interp(elevation, self.elevation_deg, self.pfd_dbw_m2_mhz)

    def to_manifest(self):
        return {"source": "user_supplied", "quantity": "PFD", "unit": "dBW/m2/MHz",
                "angle": "arrival_elevation_above_local_horizon_deg",
                "interpolation": self.interpolation,
                "points": [{"elevation_deg": float(e), "pfd_dbw_m2_mhz": float(p)}
                           for e, p in zip(self.elevation_deg, self.pfd_dbw_m2_mhz)]}
