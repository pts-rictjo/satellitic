"""Straight-line atmospheric ray construction for spherical rotating bodies.

The module is intentionally independent of pyitu. It converts already-resolved
link geometry into fixed-size atmospheric segment coordinates and path lengths.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .radio import inertial_to_body_fixed
from .study import LinkGeometryBatch, StudyPlanError


@dataclass(frozen=True)
class AtmosphericRayBatch:
    """Atmospheric sample points for rays shaped ``(time, satellite, segment)``."""
    latitude_deg: np.ndarray
    longitude_deg: np.ndarray
    altitude_km_amsl: np.ndarray
    segment_length_km: np.ndarray
    valid_segment_mask: np.ndarray
    path_length_km: np.ndarray
    segment_count: int
    atmosphere_top_km: float


def build_spherical_atmospheric_rays(
    geometry: LinkGeometryBatch,
    *,
    reference_radius_m: float,
    atmosphere_top_km: float = 100.0,
    segment_count: int = 64,
) -> AtmosphericRayBatch:
    """Clip each ground-to-satellite LOS to a spherical atmospheric shell.

    The path is sampled at equal-length segment midpoints. Positions are
    transformed from the trajectory inertial frame into the body's rotating
    frame before deriving spherical latitude, longitude and altitude.

    Parameters
    ----------
    geometry:
        Resolved link geometry with satellite position relative to the planet
        centre in inertial coordinates and the ground point in body-fixed
        coordinates.
    reference_radius_m:
        Spherical reference radius used by the scenario (metres).
    atmosphere_top_km:
        Upper radial boundary of the atmosphere above the reference radius.
    segment_count:
        Fixed number of midpoint integration segments per ray. Increase this
        and check convergence for grazing paths / high-frequency studies.

    Notes
    -----
    This is a geometric straight-line path model. It does not bend rays through
    refractivity, model terrain/ellipsoidal geodesy, or infer an atmospheric
    top from a recommendation. Invalid/ineligible rays are fully masked.
    """
    radius = float(reference_radius_m)
    top_km = float(atmosphere_top_km)
    nseg = int(segment_count)
    if not np.isfinite(radius) or radius <= 0:
        raise StudyPlanError("reference_radius_m must be finite and positive")
    if not np.isfinite(top_km) or top_km <= 0:
        raise StudyPlanError("atmosphere_top_km must be finite and positive")
    if nseg < 1:
        raise StudyPlanError("segment_count must be >= 1")

    times = np.asarray(geometry.time_s, dtype=np.float64)
    sat_inertial = np.asarray(geometry.satellite_position_relative_m, dtype=np.float64)
    ground_bf = np.asarray(geometry.ground_position_body_fixed_m, dtype=np.float64)
    if sat_inertial.ndim != 3 or sat_inertial.shape[0] != times.size or sat_inertial.shape[-1] != 3:
        raise StudyPlanError("satellite_position_relative_m must have shape (time, satellite, 3)")
    if ground_bf.shape != (3,):
        raise StudyPlanError("ground_position_body_fixed_m must have shape (3,)")
    expected = sat_inertial.shape[:2]
    valid = np.asarray(geometry.valid_mask, dtype=bool)
    if valid.shape != expected:
        try:
            valid = np.broadcast_to(valid, expected).copy()
        except ValueError as exc:
            raise StudyPlanError("geometry.valid_mask must match (time, satellite)") from exc

    sat_body = inertial_to_body_fixed(
        sat_inertial, times,
        spin_axis_inertial=geometry.spin_axis_inertial,
        angular_rate_rad_s=geometry.angular_rate_rad_s,
        prime_meridian_angle_rad=geometry.prime_meridian_angle_rad,
    )
    g = np.broadcast_to(ground_bf, sat_body.shape)
    delta = sat_body - g
    distance = np.linalg.norm(delta, axis=-1)
    finite = np.all(np.isfinite(sat_body), axis=-1) & np.isfinite(distance)
    valid &= finite & (distance > 0.0)
    safe_distance = np.where(valid, distance, 1.0)
    direction = delta / safe_distance[..., None]

    r_ground = np.linalg.norm(ground_bf)
    r_top = radius + top_km * 1000.0
    if r_ground >= r_top:
        raise StudyPlanError("ground point must lie below atmosphere_top_km")

    # Positive intersection of g + s*u with the outer spherical shell.
    projection = np.sum(g * direction, axis=-1)
    # A non-outward ray would cross the solid body before reaching the far-side
    # atmospheric shell. Do not integrate such a path through the planet.
    valid &= projection >= -1e-10
    discriminant = projection * projection + r_top * r_top - r_ground * r_ground
    root = np.sqrt(np.maximum(discriminant, 0.0))
    shell_distance = -projection + root
    path_length_m = np.minimum(safe_distance, shell_distance)
    valid &= np.isfinite(path_length_m) & (path_length_m > 0.0)
    path_length_m = np.where(valid, path_length_m, 0.0)

    fractions = (np.arange(nseg, dtype=np.float64) + 0.5) / nseg
    ds_m = path_length_m[..., None] / nseg
    sample_distance = path_length_m[..., None] * fractions
    sample_xyz = g[..., None, :] + sample_distance[..., None] * direction[..., None, :]
    sample_radius = np.linalg.norm(sample_xyz, axis=-1)
    safe_radius = np.maximum(sample_radius, 1.0)
    lat = np.rad2deg(np.arcsin(np.clip(sample_xyz[..., 2] / safe_radius, -1.0, 1.0)))
    lon = np.rad2deg(np.arctan2(sample_xyz[..., 1], sample_xyz[..., 0]))
    altitude = (sample_radius - radius) / 1000.0

    mask = np.broadcast_to(valid[..., None], (expected[0], expected[1], nseg)).copy()
    # Invalid rays are represented by zero-length, masked segments.
    ds_km = np.where(mask, ds_m / 1000.0, 0.0)
    return AtmosphericRayBatch(
        latitude_deg=lat,
        longitude_deg=lon,
        altitude_km_amsl=altitude,
        segment_length_km=ds_km,
        valid_segment_mask=mask,
        path_length_km=path_length_m / 1000.0,
        segment_count=nseg,
        atmosphere_top_km=top_km,
    )
