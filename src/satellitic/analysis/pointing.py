"""Antenna boresight models and deterministic random pointing overrides.

Vectors are expressed in the configured frame; this module does not silently
rotate between ENU, body-fixed, and inertial frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


class PointingError(ValueError):
    pass


@dataclass(frozen=True)
class PointingSample:
    direction: np.ndarray | None  # (..., 3), unit vectors; None for geometry-dependent models
    frame: str | None
    model: str
    sampling: str
    seed: int | None


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(~np.isfinite(n)) or np.any(n <= 0):
        raise PointingError("Pointing vector must be finite and non-zero")
    return v / n


def _az_el_vector(az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
    """Azimuth clockwise from north, elevation above local horizon; ENU output."""
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    east = np.cos(el) * np.sin(az)
    north = np.cos(el) * np.cos(az)
    up = np.sin(el)
    return _unit(np.stack((east, north, up), axis=-1))


def resolve_pointing(config: dict[str, Any], *, seed: int = 0,
                     n_samples: int = 1, sampling: str | None = None) -> PointingSample:
    """Resolve one station's pointing config to unit vectors or a deferred model.

    Supported immediate models: fixed and random. Nadir/target/tracking require
    a geometry context and are intentionally returned as deferred descriptors.
    Random `uniform` samples uniformly in solid angle, not uniformly in elevation.
    """
    if n_samples < 1:
        raise PointingError("n_samples must be >= 1")
    model = str(config.get("type", "fixed")).lower()
    frame = config.get("frame")
    sample_mode = sampling or str(config.get("sampling", "per_run"))
    if sample_mode not in {"per_run", "per_frame", "per_realization"}:
        raise PointingError(f"Unsupported sampling mode: {sample_mode}")
    effective_n = 1 if sample_mode == "per_run" else n_samples

    if model in {"nadir", "target", "tracking"}:
        return PointingSample(None, frame, model, sample_mode, seed)

    if model == "fixed":
        if not frame:
            raise PointingError("fixed pointing requires an explicit frame")
        if "direction" in config:
            direction = _unit(np.asarray(config["direction"], dtype=np.float64))
            if direction.shape != (3,):
                raise PointingError("fixed.direction must have shape (3,)")
        elif "azimuth_deg" in config and "elevation_deg" in config:
            az = float(config["azimuth_deg"])
            el = float(config["elevation_deg"])
            if not -90 <= el <= 90:
                raise PointingError("fixed elevation_deg must be in [-90, 90]")
            direction = _az_el_vector(np.asarray(az), np.asarray(el))
        else:
            raise PointingError("fixed pointing requires direction or azimuth_deg/elevation_deg")
        return PointingSample(np.broadcast_to(direction, (effective_n, 3)).copy(), frame, model, sample_mode, seed)

    if model != "random":
        raise PointingError(f"Unsupported pointing type: {model}")

    if not frame:
        raise PointingError("random pointing requires an explicit frame")
    if frame != "local_enu":
        raise PointingError("azimuth/elevation random distributions currently require frame=local_enu")
    dist = config.get("distribution", {"type": "uniform"})
    dist_type = str(dist.get("type", "uniform")).lower()
    rng = np.random.default_rng(seed)
    if dist_type == "uniform":
        az0, az1 = dist.get("azimuth_range_deg", [0.0, 360.0])
        el0, el1 = dist.get("elevation_range_deg", [-90.0, 90.0])
        az0, az1, el0, el1 = map(float, (az0, az1, el0, el1))
        if not (az1 > az0 and -90 <= el0 < el1 <= 90):
            raise PointingError("Invalid uniform azimuth/elevation ranges")
        # Uniform azimuth and uniform sin(elevation) gives uniform solid angle.
        az = rng.uniform(az0, az1, effective_n)
        sin_el = rng.uniform(np.sin(np.deg2rad(el0)), np.sin(np.deg2rad(el1)), effective_n)
        el = np.rad2deg(np.arcsin(np.clip(sin_el, -1.0, 1.0)))
        vectors = _az_el_vector(az, el)
    elif dist_type == "gaussian":
        if "mean_azimuth_deg" not in dist or "mean_elevation_deg" not in dist:
            raise PointingError("gaussian distribution requires mean_azimuth_deg and mean_elevation_deg")
        az = rng.normal(float(dist["mean_azimuth_deg"]), float(dist.get("sigma_azimuth_deg", 0.0)), effective_n)
        el = rng.normal(float(dist["mean_elevation_deg"]), float(dist.get("sigma_elevation_deg", 0.0)), effective_n)
        if np.any((el < -90.0) | (el > 90.0)):
            raise PointingError("Gaussian elevation sample outside [-90, 90]; reduce sigma or use a spherical distribution")
        vectors = _az_el_vector(az, el)
    else:
        raise PointingError(f"Unsupported pointing distribution: {dist_type}")

    return PointingSample(np.asarray(vectors, dtype=np.float64), frame, model, sample_mode, int(seed))
