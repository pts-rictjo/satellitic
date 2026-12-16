"""Reproducible clear-sky P.676-13 validation campaigns.

This is deliberately separate from StudyPlan: a validation campaign creates
controlled virtual LOS geometries and evaluates numerical/physical checks; it
does not model an operational satellite constellation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping
import hashlib
import json
import math

import numpy as np

from .atmosphere import PyITUAtmosphereRayProvider, AtmosphereRegionManager
from .study import LinkGeometryBatch, StudyPlanError
from .convergence import run_p676_segment_convergence


@dataclass(frozen=True)
class CampaignStation:
    id: str
    latitude_deg: float
    longitude_deg: float
    height_m: float = 0.0


@dataclass(frozen=True)
class P676CampaignConfig:
    name: str = "p676-clear-sky-baseline"
    reference_radius_m: float = 6_371_000.0
    atmosphere_top_km: float | None = None
    endpoint_distance_km: float = 10_000.0
    azimuths_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
    elevations_deg: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 45.0, 90.0)
    frequencies_ghz: tuple[float, ...] = (1.0, 10.0, 22.235, 30.0, 60.0, 80.0)
    segment_counts: tuple[int, ...] = (16, 32, 64, 128, 256, 512)
    absolute_tolerance_db: float = 0.01
    relative_tolerance: float = 0.001
    stations: tuple[CampaignStation, ...] = field(default_factory=lambda: (
        CampaignStation("stockholm", 59.33, 18.07),
        CampaignStation("singapore", 1.35, 103.82),
        CampaignStation("tromso", 69.65, 18.96),
    ))
    lower_boundary_extension_max_m: float | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "P676CampaignConfig":
        if not isinstance(raw, Mapping):
            raise ValueError("campaign configuration must be a mapping")
        station_values = raw.get("stations")
        stations = tuple(CampaignStation(**x) for x in station_values) if station_values is not None else cls().stations
        cfg = cls(
            name=str(raw.get("name", cls.name)),
            reference_radius_m=float(raw.get("reference_radius_m", cls.reference_radius_m)),
            atmosphere_top_km=(None if raw.get("atmosphere_top_km", cls.atmosphere_top_km) is None
                               else float(raw.get("atmosphere_top_km", cls.atmosphere_top_km))),
            lower_boundary_extension_max_m=(
                None if raw.get("lower_boundary_extension_max_m", cls.lower_boundary_extension_max_m) is None
                else float(raw.get("lower_boundary_extension_max_m", cls.lower_boundary_extension_max_m))),
            endpoint_distance_km=float(raw.get("endpoint_distance_km", cls.endpoint_distance_km)),
            azimuths_deg=tuple(map(float, raw.get("azimuths_deg", cls.azimuths_deg))),
            elevations_deg=tuple(map(float, raw.get("elevations_deg", cls.elevations_deg))),
            frequencies_ghz=tuple(map(float, raw.get("frequencies_ghz", cls.frequencies_ghz))),
            segment_counts=tuple(map(int, raw.get("segment_counts", cls.segment_counts))),
            absolute_tolerance_db=float(raw.get("absolute_tolerance_db", cls.absolute_tolerance_db)),
            relative_tolerance=float(raw.get("relative_tolerance", cls.relative_tolerance)),
            stations=stations,
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_json(cls, path: str | Path) -> "P676CampaignConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("campaign name must not be empty")
        for name, value in (("reference_radius_m", self.reference_radius_m),
                            ("endpoint_distance_km", self.endpoint_distance_km),
                            ("absolute_tolerance_db", self.absolute_tolerance_db),
                            ("relative_tolerance", self.relative_tolerance)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.atmosphere_top_km is not None and (not math.isfinite(self.atmosphere_top_km) or self.atmosphere_top_km <= 0):
            raise ValueError("atmosphere_top_km must be finite and positive when specified")
        if (self.lower_boundary_extension_max_m is not None and
                (not math.isfinite(self.lower_boundary_extension_max_m) or
                 self.lower_boundary_extension_max_m < 0)):
            raise ValueError("lower_boundary_extension_max_m must be finite and non-negative when specified")
        if len(self.segment_counts) < 2 or tuple(sorted(set(self.segment_counts))) != self.segment_counts or self.segment_counts[0] < 2:
            raise ValueError("segment_counts must be strictly increasing and contain at least two values >= 2")
        for name, values, lower, upper in (
            ("azimuths_deg", self.azimuths_deg, -360.0, 360.0),
            ("elevations_deg", self.elevations_deg, 0.0, 90.0),
            ("frequencies_ghz", self.frequencies_ghz, 0.1, 1000.0),
        ):
            if not values or any(not math.isfinite(x) or x < lower or x > upper for x in values):
                raise ValueError(f"{name} contains invalid values")
        if not self.stations:
            raise ValueError("at least one station is required")
        ids = [s.id for s in self.stations]
        if len(set(ids)) != len(ids) or any(not station_id for station_id in ids):
            raise ValueError("station IDs must be non-empty and unique")
        for s in self.stations:
            if not (-90 <= s.latitude_deg <= 90 and -180 <= s.longitude_deg <= 180):
                raise ValueError(f"station {s.id}: latitude/longitude out of range")
            if not math.isfinite(s.height_m) or s.height_m < 0:
                raise ValueError(f"station {s.id}: height_m must be finite and non-negative")
        requested_top = 100.0 if self.atmosphere_top_km is None else self.atmosphere_top_km
        if self.endpoint_distance_km <= requested_top * 2:
            raise ValueError("endpoint_distance_km must comfortably exceed the atmospheric shell")


def _station_basis(latitude_deg: float, longitude_deg: float):
    lat, lon = np.deg2rad([latitude_deg, longitude_deg])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    return east, north, up


def build_campaign_geometry(station: CampaignStation, config: P676CampaignConfig) -> LinkGeometryBatch:
    """Build a batch of fixed virtual LOS endpoints for one station.

    All endpoints are virtual; they exist only to define straight atmospheric
    rays. The endpoint is placed well beyond the outer shell, including at 5°.
    """
    config.validate()
    east, north, up = _station_basis(station.latitude_deg, station.longitude_deg)
    radius = config.reference_radius_m + station.height_m
    ground = radius * up
    az, el = np.meshgrid(np.asarray(config.azimuths_deg), np.asarray(config.elevations_deg), indexing="ij")
    azr, elr = np.deg2rad(az.ravel()), np.deg2rad(el.ravel())
    direction = (np.cos(elr)[:, None] * np.sin(azr)[:, None] * east
                 + np.cos(elr)[:, None] * np.cos(azr)[:, None] * north
                 + np.sin(elr)[:, None] * up)
    endpoint = ground[None, :] + config.endpoint_distance_km * 1000.0 * direction
    n = endpoint.shape[0]
    sat = endpoint[None, :, :]
    ground_batch = np.broadcast_to(ground, (1, 3)).copy()
    los = np.broadcast_to(-direction[None, :, :], (1, n, 3)).copy()
    return LinkGeometryBatch(
        time_s=np.array([0.0]),
        distance_m=np.full((1, n), config.endpoint_distance_km * 1000.0),
        azimuth_deg=az.reshape(1, n), elevation_deg=el.reshape(1, n),
        line_of_sight_sat_to_ground=los,
        satellite_position_relative_m=sat,
        satellite_position_inertial_m=sat.copy(),
        ground_position_inertial_m=ground_batch,
        ground_position_body_fixed_m=ground,
        planet_center_inertial_m=np.zeros((1, 3)),
        ground_latitude_deg=station.latitude_deg,
        ground_longitude_deg=station.longitude_deg,
        ground_height_m=station.height_m,
        spin_axis_inertial=(0.0, 0.0, 1.0), angular_rate_rad_s=0.0,
        prime_meridian_angle_rad=0.0,
        valid_mask=np.ones((1, n), dtype=bool),
    )


def analytic_spherical_shell_path_km(elevation_deg: float, radius_m: float, top_km: float,
                                     station_height_m: float = 0.0) -> float:
    """Exact straight-ray distance from station radius to outer shell."""
    r0 = float(radius_m) + float(station_height_m)
    r1 = float(radius_m) + float(top_km) * 1000.0
    e = math.radians(float(elevation_deg))
    discriminant = r1*r1 - r0*r0 * math.cos(e)**2
    if discriminant < 0:
        raise ValueError("ray does not intersect the outer atmospheric shell")
    return (-r0 * math.sin(e) + math.sqrt(discriminant)) / 1000.0


def run_p676_clear_sky_campaign(config: P676CampaignConfig, atmosphere_source, *,
                                output_path: str | Path | None = None,
                                backend: str = "numpy") -> dict[str, Any]:
    """Run geometry checks and P.676 segment convergence for every case.

    ``atmosphere_source`` must implement pyitu's AtmosphereSource contract.
    The report intentionally marks independent physical-reference comparison
    as not run: spatial ERA5 rays are not directly comparable to the standard
    atmosphere reference helper without matching its profile assumptions.
    """
    config.validate()
    try:
        metadata = atmosphere_source.metadata()
    except Exception as exc:
        raise StudyPlanError("atmosphere_source must provide metadata()") from exc
    report: dict[str, Any] = {
        "schema": "satellitic.p676-validation-campaign.v1",
        "campaign": config.name,
        "configuration": {
            "reference_radius_m": config.reference_radius_m,
            "atmosphere_top_km": config.atmosphere_top_km,
            "lower_boundary_extension_max_m": config.lower_boundary_extension_max_m,
            "endpoint_distance_km": config.endpoint_distance_km,
            "azimuths_deg": list(config.azimuths_deg),
            "elevations_deg": list(config.elevations_deg),
            "frequencies_ghz": list(config.frequencies_ghz),
            "segment_counts": list(config.segment_counts),
            "absolute_tolerance_db": config.absolute_tolerance_db,
            "relative_tolerance": config.relative_tolerance,
            "stations": [vars(s) for s in config.stations],
        },
        "atmosphere": {
            "source_id": getattr(metadata, "source_id", None),
            "description": getattr(metadata, "description", None),
            "period": getattr(metadata, "period", None),
            "reference": getattr(metadata, "reference", None),
            "temporal_kind": getattr(metadata, "temporal_kind", None),
            "latitude_resolution_deg": getattr(metadata, "latitude_resolution_deg", None),
            "longitude_resolution_deg": getattr(metadata, "longitude_resolution_deg", None),
            "provenance": getattr(metadata, "provenance", {}) or {},
            "source_fingerprint": (getattr(metadata, "provenance", {}) or {}).get("source_fingerprint"),
        },
        "backend": backend,
        "propagation_model": "itu-r-p.676-13-annex-1",
        "propagation_edition": "13",
        "calculation_method": "p676_13_spatial_straight_ray_specific_attenuation",
        "normative_layered_slant_path_method": False,
        "geometry": {"model": "spherical body; straight LOS; midpoint segments", "status": "pending"},
        "independent_reference": {"status": "not_run", "reason": "Spatial ray campaign is not equivalent to the P.835 standard-profile benchmark; configure a separate matched-profile comparison."},
        "cases": [],
    }
    geometry_errors = []
    for station in config.stations:
        geometry = build_campaign_geometry(station, config)
        manager = AtmosphereRegionManager(atmosphere_source)
        provider = PyITUAtmosphereRayProvider(
            manager, reference_radius_m=config.reference_radius_m,
            atmosphere_top_km=config.atmosphere_top_km,
            segment_count=config.segment_counts[0],
            lower_boundary_extension_max_m=config.lower_boundary_extension_max_m,
        )
        for frequency in config.frequencies_ghz:
            extension_report_start = len(provider.extension_reports)
            result = run_p676_segment_convergence(
                geometry, provider, frequency_hz=frequency * 1e9,
                segment_counts=config.segment_counts,
                tolerance_db=config.absolute_tolerance_db,
                relative_tolerance=config.relative_tolerance, backend=backend,
            )
            # With Annex 3, the highest common valid profile altitude can be
            # below 100 km. In auto mode, use the tile's common vertical top.
            resolved_top_km = (config.atmosphere_top_km if config.atmosphere_top_km is not None
                                else manager._common_top(manager._active_tiles))
            # Reconstruct the ray batch at the finest resolution to verify
            # clipping independently of the attenuation calculation.
            from .ray_geometry import build_spherical_atmospheric_rays
            finest = build_spherical_atmospheric_rays(
                geometry, reference_radius_m=config.reference_radius_m,
                atmosphere_top_km=resolved_top_km,
                segment_count=config.segment_counts[-1],
            )
            path_rows = []
            for i, (azimuth, elevation) in enumerate(zip(
                geometry.azimuth_deg.ravel(), geometry.elevation_deg.ravel())):
                expected = analytic_spherical_shell_path_km(
                    float(elevation), config.reference_radius_m,
                    resolved_top_km, station.height_m)
                actual = float(finest.path_length_km.ravel()[i])
                geom_error = abs(actual - expected)
                geometry_errors.append(geom_error)
                attenuation_by_count = [float(np.asarray(a).ravel()[i]) for a in result.attenuation_db]
                path_abs = abs(attenuation_by_count[-1] - attenuation_by_count[-2])
                path_rel = path_abs / max(abs(attenuation_by_count[-1]), 1e-6)
                path_rows.append({
                    "azimuth_deg": float(azimuth), "elevation_deg": float(elevation),
                    "path_length_km": actual, "analytic_path_length_km": expected,
                    "geometry_abs_error_km": geom_error,
                    "attenuation_db_by_segment_count": dict(zip(config.segment_counts, attenuation_by_count)),
                    "final_abs_delta_db": float(path_abs),
                    "final_relative_delta": float(path_rel),
                    "converged": bool(path_abs <= config.absolute_tolerance_db and path_rel <= config.relative_tolerance),
                })
            report["cases"].append({
                "station_id": station.id, "frequency_ghz": float(frequency),
                "resolved_atmosphere_top_km": float(resolved_top_km),
                "segment_counts": list(config.segment_counts),
                "max_abs_delta_db_by_pair": list(result.max_abs_delta_db),
                "rms_delta_db_by_pair": list(result.rms_delta_db),
                "max_relative_delta_by_pair": list(result.max_relative_delta),
                "absolute_tolerance_db": config.absolute_tolerance_db,
                "relative_tolerance": config.relative_tolerance,
                "converged": all(x["converged"] for x in path_rows),
                "paths": path_rows,
                "near_surface_extension": list(provider.extension_reports[extension_report_start:]),
            })
    max_geom_error = max(geometry_errors, default=0.0)
    report["geometry"] = {
        "model": "spherical body; straight LOS; midpoint segments",
        "max_abs_shell_path_error_km": max_geom_error,
        "passed": bool(max_geom_error <= 1e-8),
    }
    report["summary"] = {
        "station_count": len(config.stations),
        "geometry_count": len(config.stations) * len(config.azimuths_deg) * len(config.elevations_deg),
        "frequency_case_count": len(report["cases"]),
        "path_case_count": sum(len(x["paths"]) for x in report["cases"]),
        "converged_frequency_cases": sum(bool(x["converged"]) for x in report["cases"]),
        "total_frequency_cases": len(report["cases"]),
        "all_converged": all(bool(x["converged"]) for x in report["cases"]),
        "geometry_passed": report["geometry"]["passed"],
    }
    report["summary"]["engineering_checks_passed"] = (
        report["summary"]["all_converged"] and report["summary"]["geometry_passed"]
    )
    report["summary"]["overall_status"] = "incomplete_independent_reference_not_run"
    canonical = json.dumps(report["configuration"], sort_keys=True, separators=(",", ":")).encode()
    report["provenance"] = {"configuration_sha256": hashlib.sha256(canonical).hexdigest()}
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        report["output_path"] = str(path)
    return report



def run_lower_boundary_sensitivity(
    config: P676CampaignConfig, atmosphere_source, *,
    station_id: str, frequency_ghz: float,
    rays: tuple[tuple[float, float], ...] = ((0.0, 5.0), (0.0, 90.0)),
    backend: str = "numpy",
) -> dict[str, Any]:
    """Compare strict native coverage with the configured lower-boundary bridge.

    Each (azimuth, elevation) ray is run independently so a strict-coverage
    failure on one ray cannot hide rays that are fully covered natively.
    Both modes use identical geometry, segment counts, atmosphere source and
    propagation backend. This is a sensitivity diagnostic, not an ITU-R
    prescribed extrapolation or an independent physical reference.
    """
    config.validate()
    if config.lower_boundary_extension_max_m is None:
        raise ValueError("lower_boundary_extension_max_m must be configured for a strict-versus-extended comparison")
    stations = [station for station in config.stations if station.id == station_id]
    if len(stations) != 1:
        raise ValueError(f"unknown station_id {station_id!r}")
    if not math.isfinite(frequency_ghz) or frequency_ghz <= 0:
        raise ValueError("frequency_ghz must be finite and positive")
    if frequency_ghz not in config.frequencies_ghz:
        raise ValueError("frequency_ghz must be included in config.frequencies_ghz")
    if not rays:
        raise ValueError("at least one (azimuth_deg, elevation_deg) ray is required")
    station = stations[0]
    rows = []
    for azimuth, elevation in rays:
        azimuth, elevation = float(azimuth), float(elevation)
        if not math.isfinite(azimuth) or not math.isfinite(elevation) or not 0 <= elevation <= 90:
            raise ValueError("each ray must have finite azimuth and elevation in [0, 90]")
        ray_config = replace(config, azimuths_deg=(azimuth,), elevations_deg=(elevation,),
                             frequencies_ghz=(float(frequency_ghz),), stations=(station,))
        geometry = build_campaign_geometry(station, ray_config)
        row = {"azimuth_deg": azimuth, "elevation_deg": elevation,
               "segment_counts": list(config.segment_counts)}
        modes = {}
        for mode, extension_limit in (
            ("strict_native_coverage", None),
            ("extended_boundary", config.lower_boundary_extension_max_m),
        ):
            manager = AtmosphereRegionManager(atmosphere_source)
            provider = PyITUAtmosphereRayProvider(
                manager, reference_radius_m=config.reference_radius_m,
                atmosphere_top_km=config.atmosphere_top_km,
                segment_count=config.segment_counts[0],
                lower_boundary_extension_max_m=extension_limit,
            )
            try:
                result = run_p676_segment_convergence(
                    geometry, provider, frequency_hz=frequency_ghz * 1e9,
                    segment_counts=config.segment_counts,
                    tolerance_db=config.absolute_tolerance_db,
                relative_tolerance=config.relative_tolerance, backend=backend,
                )
                modes[mode] = {
                    "status": "completed",
                    "attenuation_db_by_segment_count": [
                        float(np.asarray(value).ravel()[0]) for value in result.attenuation_db
                    ],
                    "max_abs_delta_db_by_pair": list(result.max_abs_delta_db),
                    "max_relative_delta_by_pair": list(result.max_relative_delta),
                    "converged": bool(result.converged),
                }
                if provider.extension_reports:
                    modes[mode]["sample_provenance_by_segment_count"] = [
                        item.get("sample_provenance") for item in provider.extension_reports
                    ]
            except StudyPlanError as exc:
                modes[mode] = {"status": "not_available", "reason": str(exc)}
        strict = modes["strict_native_coverage"]
        extended = modes["extended_boundary"]
        if strict.get("status") == "completed" and extended.get("status") == "completed":
            strict_values = np.asarray(strict["attenuation_db_by_segment_count"])
            extended_values = np.asarray(extended["attenuation_db_by_segment_count"])
            modes["comparison"] = {
                "status": "compared",
                "extended_minus_strict_db_by_segment_count": (
                    extended_values - strict_values).tolist(),
                "max_abs_difference_db": float(np.max(np.abs(extended_values - strict_values))),
            }
        else:
            modes["comparison"] = {
                "status": "not_comparable",
                "reason": "Both modes must complete; strict-mode failures identify rays without full native coverage.",
            }
        row["modes"] = modes
        rows.append(row)
    return {
        "schema": "satellitic.p676-lower-boundary-sensitivity.v1",
        "station_id": station_id,
        "frequency_ghz": float(frequency_ghz),
        "segment_counts": list(config.segment_counts),
        "lower_boundary_extension_max_m": config.lower_boundary_extension_max_m,
        "backend": backend,
        "rays": rows,
        "interpretation": (
            "Strict-versus-extended differences are reported only where both runs "
            "complete. A strict failure means at least one requested sample lacks "
            "native coverage; it is not replaced by a fabricated attenuation value."
        ),
    }


def run_homogeneous_azimuth_invariance_check(field, station: CampaignStation, *,
                                              reference_radius_m: float,
                                              atmosphere_top_km: float,
                                              frequency_ghz: float,
                                              elevation_deg: float = 20.0,
                                              azimuths_deg=(0.0, 90.0, 180.0, 270.0),
                                              segment_count: int = 128,
                                              tolerance_db: float = 1e-8) -> dict[str, Any]:
    """Check azimuth invariance for a horizontally homogeneous field.

    This is an experiment helper: ``field`` must be horizontally uniform.
    It intentionally does not classify an ERA5 tile as homogeneous.
    """
    if int(segment_count) < 4:
        raise ValueError("segment_count must be >= 4 for a two-level convergence check")
    cfg = P676CampaignConfig(
        name="homogeneous-azimuth-check", reference_radius_m=reference_radius_m,
        atmosphere_top_km=atmosphere_top_km, azimuths_deg=tuple(azimuths_deg),
        elevations_deg=(float(elevation_deg),), frequencies_ghz=(float(frequency_ghz),),
        segment_counts=(max(2, segment_count // 2), segment_count), stations=(station,),
    )
    geometry = build_campaign_geometry(station, cfg)
    provider = PyITUAtmosphereRayProvider(
        field, reference_radius_m=reference_radius_m,
        atmosphere_top_km=atmosphere_top_km, segment_count=segment_count,
    )
    result = run_p676_segment_convergence(
        geometry, provider, frequency_hz=frequency_ghz * 1e9,
        segment_counts=cfg.segment_counts, tolerance_db=max(tolerance_db, 1e-12),
    )
    values = np.asarray(result.attenuation_db[-1], dtype=np.float64).ravel()
    spread = float(np.max(values) - np.min(values)) if values.size else 0.0
    return {
        "frequency_ghz": float(frequency_ghz), "elevation_deg": float(elevation_deg),
        "azimuths_deg": list(map(float, azimuths_deg)),
        "attenuation_db": values.tolist(), "max_azimuth_spread_db": spread,
        "tolerance_db": float(tolerance_db), "passed": bool(spread <= tolerance_db),
        "assumption": "input atmospheric field is horizontally homogeneous",
    }


def compare_standard_profile_with_itur(frequency_ghz: float, elevation_deg: float,
                                        profile_height_km_amsl, pressure_total_hpa,
                                        temperature_k, water_vapour_density_g_m3, *,
                                        rtol: float = 2e-6, atol_db: float = 2e-5) -> dict[str, Any]:
    """Optional independent comparison against ITU-Rpy P.676-13.

    Inputs must be a matched P.835 standard-atmosphere profile beginning at
    sea level. This deliberately rejects arbitrary spatial ERA5 path samples.
    """
    try:
        from pyitu.atmosphere import compare_slant_path_with_itur
    except ImportError as exc:
        raise ImportError("pyitu is required for the matched-profile comparison") from exc
    result = compare_slant_path_with_itur(
        frequency_ghz, elevation_deg, profile_height_km_amsl,
        pressure_total_hpa, temperature_k, water_vapour_density_g_m3,
        rtol=rtol, atol_db=atol_db,
    )
    return {
        "status": "passed" if result.passed else "failed",
        "implementation_attenuation_db": float(result.pyitu_attenuation_db),
        "reference_attenuation_db": float(result.itur_attenuation_db),
        "difference_db": float(result.difference_db),
        "relative_difference": float(result.relative_difference),
        "rtol": float(rtol), "atol_db": float(atol_db),
        "reference": "ITU-Rpy P.676-13 exact slant path",
    }


def run_p835_standard_profile_reference_suite(*, frequencies_elevations=((10.0, 90.0),
        (22.235, 90.0), (60.0, 90.0), (22.235, 10.0), (60.0, 5.0), (80.0, 30.0),
        ), altitude_step_km: float = 0.1, rtol: float = 2e-6,
        atol_db: float = 2e-5) -> dict[str, Any]:
    """Run representative P.835-7 Annex 1 profiles against ITU-Rpy P.676-13.

    This is the independent physical-reference suite for matched standard
    atmosphere cases. It requires the optional ``itur`` dependency.
    """
    if not math.isfinite(altitude_step_km) or altitude_step_km <= 0:
        raise ValueError("altitude_step_km must be finite and positive")
    try:
        from pyitu import p835
    except ImportError as exc:
        raise ImportError("pyitu is required to construct the P.835-7 standard profile") from exc
    heights = np.arange(0.0, 100.0 + altitude_step_km * 0.5, altitude_step_km)
    pressure, vapour_pressure, temperature, _ = p835.atmosphere_environment(Z=heights)
    density = p835.water_vapour_density(heights, pressure, temperature)
    cases = []
    for frequency, elevation in frequencies_elevations:
        result = compare_standard_profile_with_itur(
            float(frequency), float(elevation), heights, pressure, temperature,
            density, rtol=rtol, atol_db=atol_db,
        )
        cases.append({"frequency_ghz": float(frequency), "elevation_deg": float(elevation), **result})
    return {
        "profile": "ITU-R P.835-7 Annex 1 global standard atmosphere",
        "profile_altitude_step_km": float(altitude_step_km),
        "reference": "ITU-Rpy P.676-13 exact slant path",
        "cases": cases,
        "all_passed": all(x["status"] == "passed" for x in cases),
        "rtol": float(rtol), "atol_db": float(atol_db),
    }
