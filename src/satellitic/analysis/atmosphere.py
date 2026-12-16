"""Optional pyitu atmosphere sampling bridge for atmospheric ray batches."""
from __future__ import annotations
from typing import Any
import numpy as np

from .ray_geometry import build_spherical_atmospheric_rays
from .study import StudyPlanError


class PyITUAtmosphereRayProvider:
    """Construct atmospheric rays and sample either a field or region manager.

    Pass a prepared ``AtmosphericField`` for a fixed region, or an
    ``AtmosphereRegionManager`` for chunk-wise regional tile planning. The
    latter handles antimeridian footprints and bounded in-memory tile reuse.
    """

    def __init__(self, field, *, reference_radius_m: float,
                 atmosphere_top_km: float | None = None, segment_count: int = 64,
                 lower_boundary_extension_max_m: float | None = None,
                 _extension_reports=None):
        self.field = field
        self.reference_radius_m = float(reference_radius_m)
        self.segment_count = int(segment_count)
        self._requested_top_km = atmosphere_top_km
        self.lower_boundary_extension_max_m = (None if lower_boundary_extension_max_m is None
                                               else float(lower_boundary_extension_max_m))
        self.extension_reports = [] if _extension_reports is None else _extension_reports
        if (self.lower_boundary_extension_max_m is not None and
                (not np.isfinite(self.lower_boundary_extension_max_m) or
                 self.lower_boundary_extension_max_m < 0)):
            raise ValueError("lower_boundary_extension_max_m must be finite and non-negative")
        if self.reference_radius_m <= 0 or self.segment_count < 1:
            raise ValueError("reference radius and segment count must be positive")
        self._is_manager = isinstance(field, AtmosphereRegionManager)
        if self._is_manager:
            self.atmosphere_top_km = None if atmosphere_top_km is None else float(atmosphere_top_km)
        else:
            z = np.asarray(field.altitude_km_amsl, dtype=np.float64)
            with np.errstate(all="ignore"):
                column_tops = np.nanmax(np.where(np.isfinite(z), z, np.nan), axis=-1)
            common_top = float(np.nanmin(column_tops))
            if not np.isfinite(common_top) or common_top <= 0:
                raise ValueError("prepared atmosphere field has no positive common upper altitude")
            self.atmosphere_top_km = common_top if atmosphere_top_km is None else float(atmosphere_top_km)
            if not np.isfinite(self.atmosphere_top_km) or self.atmosphere_top_km <= 0:
                raise ValueError("atmosphere_top_km must be finite and positive")
            if self.atmosphere_top_km > common_top:
                raise ValueError(
                    f"atmosphere_top_km={self.atmosphere_top_km:g} exceeds the prepared field's "
                    f"common vertical coverage ({common_top:g} km); choose a lower top or a wider/higher-coverage source"
                )

    def with_segment_count(self, segment_count: int):
        return PyITUAtmosphereRayProvider(
            self.field, reference_radius_m=self.reference_radius_m,
            atmosphere_top_km=self._requested_top_km, segment_count=segment_count,
            lower_boundary_extension_max_m=self.lower_boundary_extension_max_m,
            _extension_reports=self.extension_reports)

    @staticmethod
    def _diagnose_uncovered_samples(fields, latitude_deg, longitude_deg,
                                    altitude_km_amsl, uncovered, limit=8):
        """Explain failed samples using pyitu's observational coverage diagnostic."""
        lat = np.asarray(latitude_deg, dtype=np.float64)
        lon = np.asarray(longitude_deg, dtype=np.float64)
        alt = np.asarray(altitude_km_amsl, dtype=np.float64)
        mask = np.asarray(uncovered, dtype=bool)
        indices = np.argwhere(mask)
        try:
            from pyitu.atmosphere import diagnose_field_coverage
        except ImportError:
            diagnose_field_coverage = None

        rows = []
        for index in indices[:limit]:
            key = tuple(int(x) for x in index)
            la, lo, z = float(lat[key]), float(lon[key]), float(alt[key])
            row = {"index": key, "latitude_deg": la, "longitude_deg": lo,
                   "altitude_km": z}
            if diagnose_field_coverage is not None:
                candidates = []
                for field in fields:
                    try:
                        result = diagnose_field_coverage(field, la, lo, z)
                        sample = result["samples"][0]
                        candidates.append(sample)
                    except (ValueError, IndexError, KeyError, TypeError):
                        continue
                # Prefer a tile that horizontally contains the sample; among
                # those, prefer the one with the fewest coverage failures.
                if candidates:
                    candidates.sort(key=lambda x: (
                        not x.get("inside_horizontal_tile", False),
                        len(x.get("reasons", ())),
                    ))
                    best = candidates[0]
                    row["inside_horizontal_tile"] = best.get("inside_horizontal_tile")
                    row["reasons"] = best.get("reasons", [])
                    row["corners"] = best.get("corners", [])
            rows.append(row)
        if indices.shape[0] > limit:
            rows.append({"additional_uncovered_sample_count": int(indices.shape[0] - limit)})
        return rows

    def __call__(self, *, profile, context, geometry, **link_inputs) -> dict[str, Any]:
        try:
            from pyitu.atmosphere import sample_field
        except ImportError as exc:
            raise StudyPlanError("PyITUAtmosphereRayProvider requires pyitu") from exc
        if self._is_manager:
            rays, fields, top_km = self.field.prepare_for_geometry(
                geometry, reference_radius_m=self.reference_radius_m,
                atmosphere_top_km=self._requested_top_km,
                segment_count=self.segment_count)
        else:
            rays = build_spherical_atmospheric_rays(
                geometry, reference_radius_m=self.reference_radius_m,
                atmosphere_top_km=self.atmosphere_top_km,
                segment_count=self.segment_count)
            top_km = self.atmosphere_top_km
            fields = [self.field]

        extension_report = None
        diagnostic_fields = fields
        if self.lower_boundary_extension_max_m is not None:
            try:
                from pyitu.atmosphere import extend_field_lower_boundary
            except ImportError as exc:
                raise StudyPlanError(
                    "Near-surface extension requires pyitu >= 0.12.5; the strict sampler remains available"
                ) from exc
            valid_altitudes = np.asarray(rays.altitude_km_amsl)[rays.valid_segment_mask]
            if valid_altitudes.size:
                target_altitude = float(np.min(valid_altitudes))
                extended_fields = []
                per_field = []
                for field in fields:
                    extended, detail = extend_field_lower_boundary(
                        field, target_altitude,
                        max_extension_m=self.lower_boundary_extension_max_m)
                    extended_fields.append(extended)
                    per_field.append(detail)
                fields = extended_fields
                diagnostic_fields = fields
                extension_report = {
                    "target_minimum_ray_altitude_km_amsl": target_altitude,
                    "max_extension_m": self.lower_boundary_extension_max_m,
                    "method": "constant_temperature_constant_water_vapour_density_hydrostatic_pressure",
                    "is_itu_r_p835_extrapolation": False,
                    "tiles": per_field,
                }
            else:
                extension_report = {"target_minimum_ray_altitude_km_amsl": None,
                                    "max_extension_m": self.lower_boundary_extension_max_m,
                                    "tiles": []}
            self.extension_reports.append({"segment_count": self.segment_count,
                                           **extension_report})

        if self._is_manager:
            state = self.field.sample(fields, rays.latitude_deg, rays.longitude_deg,
                                      rays.altitude_km_amsl)
        else:
            state = sample_field(fields[0], rays.latitude_deg, rays.longitude_deg,
                                 rays.altitude_km_amsl)
        uncovered = rays.valid_segment_mask & ~np.asarray(state.valid, dtype=bool)
        if np.any(uncovered):
            count = int(np.count_nonzero(uncovered))
            details = self._diagnose_uncovered_samples(
                diagnostic_fields,
                rays.latitude_deg, rays.longitude_deg, rays.altitude_km_amsl,
                uncovered,
            )
            raise StudyPlanError(
                f"Atmospheric field sampling failed for {count} valid ray segment(s). "
                f"First uncovered samples: {details}. "
                "Check horizontal tile coverage and the finite pressure, temperature "
                "and water-vapour altitude ranges. The sampler intentionally does not extrapolate."
            )
        mask = rays.valid_segment_mask & np.asarray(state.valid, dtype=bool)
        extension_used = getattr(state, "lower_boundary_extension_used", None)
        if extension_report is not None and extension_used is not None:
            used = np.asarray(extension_used, dtype=bool) & mask
            per_ray = np.count_nonzero(used, axis=-1)
            extension_report["sample_provenance"] = {
                "valid_ray_sample_count": int(np.count_nonzero(mask)),
                "extension_dependent_sample_count": int(np.count_nonzero(used)),
                "extension_dependent_sample_fraction": (
                    float(np.count_nonzero(used) / np.count_nonzero(mask))
                    if np.count_nonzero(mask) else 0.0),
                "extension_dependent_samples_by_ray": per_ray.astype(int).ravel().tolist(),
                "extension_dependent_ray_count": int(np.count_nonzero(per_ray)),
                "ray_count": int(per_ray.size),
                "definition": (
                    "A valid sample is extension-dependent when at least one "
                    "positive-weight horizontal interpolation corner uses the "
                    "synthetic lower-boundary level for vertical interpolation."
                ),
            }
            if self.extension_reports:
                self.extension_reports[-1]["sample_provenance"] = extension_report["sample_provenance"]
        elif extension_report is not None:
            extension_report["sample_provenance"] = {
                "status": "unavailable",
                "reason": "AtmosphericState did not expose lower-boundary provenance",
            }
            if self.extension_reports:
                self.extension_reports[-1]["sample_provenance"] = extension_report["sample_provenance"]
        return {
            "pressure_dry_hpa": np.asarray(state.pressure_dry_hpa),
            "vapour_pressure_hpa": np.asarray(state.water_vapour_pressure_hpa),
            "temperature_k": np.asarray(state.temperature_k),
            "segment_length_km": rays.segment_length_km,
            "valid_segment_mask": mask,
            "latitude_deg": rays.latitude_deg,
            "longitude_deg": rays.longitude_deg,
            "altitude_km_amsl": rays.altitude_km_amsl,
            "path_length_km": rays.path_length_km,
            "ray_segment_count": rays.segment_count,
            "atmosphere_top_km": top_km,
            "near_surface_extension": extension_report,
        }


class AtmosphereRegionManager:
    """Chunk-local regional tile planner with antimeridian-aware LRU caching.

    ``source`` follows the pyitu AtmosphereSource contract. The manager keeps
    a small in-memory LRU and delegates persistent caching to
    ``load_cached_region`` when the source provides it.
    """

    def __init__(self, source, *, margin_deg: float = 0.5,
                 max_cached_tiles: int = 8, max_longitude_span_deg: float = 180.0):
        from collections import OrderedDict
        self.source = source
        self.margin_deg = float(margin_deg)
        self.max_cached_tiles = int(max_cached_tiles)
        self.max_longitude_span_deg = float(max_longitude_span_deg)
        if self.margin_deg < 0 or self.max_cached_tiles < 1:
            raise ValueError("margin_deg must be non-negative and max_cached_tiles positive")
        if not 0 < self.max_longitude_span_deg <= 360:
            raise ValueError("max_longitude_span_deg must lie in (0, 360]")
        self._tiles = OrderedDict()
        self._active_tiles = []

    @staticmethod
    def _normalise_longitude(lon):
        out = (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0
        # Preserve positive 180 at the source's eastern boundary.
        return np.where(np.isclose(out, -180.0) & (np.asarray(lon) > 0), 180.0, out)

    def _longitude_regions(self, lon):
        values = self._normalise_longitude(lon).ravel()
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise StudyPlanError("No finite ray longitudes available for atmosphere tile planning")
        lo, hi = float(values.min()), float(values.max())
        if hi - lo <= 180.0:
            if hi - lo > self.max_longitude_span_deg:
                raise StudyPlanError("Atmospheric longitude span exceeds configured tile limit; use smaller trajectory chunks")
            return [(lo, hi)]
        # A wide [-180,+180] range usually represents a compact region crossing
        # the antimeridian. Split it into the two source-grid edge tiles.
        neg = values[values < 0.0]
        pos = values[values >= 0.0]
        regions = []
        if pos.size:
            regions.append((float(pos.min()), 180.0))
        if neg.size:
            regions.append((-180.0, float(neg.max())))
        span = sum(b - a for a, b in regions)
        if span > self.max_longitude_span_deg:
            raise StudyPlanError(
                f"Ray footprint spans {span:.2f} degrees of longitude; reduce trajectory chunk size "
                "or explicitly increase max_longitude_span_deg"
            )
        return regions

    def _load_tile(self, lat_bounds, lon_bounds):
        # Stable grid-aligned bounds prevent tiny chunk-to-chunk differences
        # from defeating the LRU and pyitu's persistent tile cache.
        meta = self.source.metadata() if hasattr(self.source, "metadata") else None
        dlat = float(getattr(meta, "latitude_resolution_deg", None) or 0.25)
        dlon = float(getattr(meta, "longitude_resolution_deg", None) or 0.25)
        lat0 = max(-90.0, np.floor(lat_bounds[0] / dlat) * dlat)
        lat1 = min(90.0, np.ceil(lat_bounds[1] / dlat) * dlat)
        lon0 = max(-180.0, np.floor(lon_bounds[0] / dlon) * dlon)
        lon1 = min(180.0, np.ceil(lon_bounds[1] / dlon) * dlon)
        key = (round(float(lat0), 6), round(float(lat1), 6),
               round(float(lon0), 6), round(float(lon1), 6), self.margin_deg)
        if key in self._tiles:
            field = self._tiles.pop(key)
            self._tiles[key] = field
            return field
        loader = getattr(self.source, "load_cached_region", self.source.load_region)
        field = loader((float(lat0), float(lat1)), (float(lon0), float(lon1)),
                       margin_deg=self.margin_deg)
        self._tiles[key] = field
        while len(self._tiles) > self.max_cached_tiles:
            self._tiles.popitem(last=False)
        return field

    @staticmethod
    def _common_top(fields):
        """Find the common top supported by jointly valid atmospheric states.

        Altitude coordinates alone do not establish atmospheric coverage:
        pressure, temperature and water-vapour density must all be usable at
        the same level. Internal missing states are rejected because silently
        interpolating across them would turn a discontinuous data column into
        an apparently complete profile.
        """
        tops = []
        for field in fields:
            z = np.asarray(field.altitude_km_amsl, dtype=np.float64)
            p = np.asarray(field.pressure_total_hpa, dtype=np.float64)
            t = np.asarray(field.temperature_k, dtype=np.float64)
            rho = np.asarray(field.water_vapour_density_g_m3, dtype=np.float64)
            joint = (np.isfinite(z) & np.isfinite(p) & np.isfinite(t) &
                     np.isfinite(rho) & (p > 0) & (t > 0) & (rho >= 0))
            counts = np.sum(joint, axis=-1)
            if np.any(counts < 2):
                raise StudyPlanError("Prepared atmospheric tile contains a column with fewer than two jointly valid levels")
            column_bottom = np.min(np.where(joint, z, np.inf), axis=-1)
            column_top = np.max(np.where(joint, z, -np.inf), axis=-1)
            finite_z = np.isfinite(z)
            internal_missing = (finite_z & ~joint &
                                (z > column_bottom[..., None]) &
                                (z < column_top[..., None]))
            if np.any(internal_missing):
                raise StudyPlanError("Prepared atmospheric tile contains missing atmospheric states inside its joint vertical coverage")
            tops.append(float(np.min(column_top)))
        top = float(np.min(tops))
        if not np.isfinite(top) or top <= 0:
            raise StudyPlanError("Prepared atmospheric tiles have no positive common upper altitude")
        return top

    def prepare_for_geometry(self, geometry, *, reference_radius_m: float,
                             atmosphere_top_km: float | None, segment_count: int):
        # A preliminary 100-km ray gives a conservative horizontal footprint.
        # The actual path is rebuilt after the loaded tile's vertical coverage
        # has been inspected, so no extrapolated upper-atmosphere tail is used.
        requested = 100.0 if atmosphere_top_km is None else float(atmosphere_top_km)
        preliminary = build_spherical_atmospheric_rays(
            geometry, reference_radius_m=reference_radius_m,
            atmosphere_top_km=requested, segment_count=segment_count)
        lat = preliminary.latitude_deg[preliminary.valid_segment_mask]
        lon = preliminary.longitude_deg[preliminary.valid_segment_mask]
        if lat.size == 0:
            return preliminary, [], requested
        lat_bounds = (max(-90.0, float(np.min(lat))), min(90.0, float(np.max(lat))))
        regions = self._longitude_regions(lon)
        fields = [self._load_tile(lat_bounds, region) for region in regions]
        common_top = self._common_top(fields)
        if atmosphere_top_km is not None and requested > common_top:
            raise StudyPlanError(
                f"Requested atmosphere top {requested:g} km exceeds loaded tile coverage {common_top:g} km")
        actual_top = common_top if atmosphere_top_km is None else requested
        rays = build_spherical_atmospheric_rays(
            geometry, reference_radius_m=reference_radius_m,
            atmosphere_top_km=actual_top, segment_count=segment_count)
        # Re-evaluate the exact ray footprint in case the lower top changes it.
        lat2 = rays.latitude_deg[rays.valid_segment_mask]
        lon2 = rays.longitude_deg[rays.valid_segment_mask]
        if lat2.size:
            regions2 = self._longitude_regions(lon2)
            fields = [self._load_tile((max(-90.0, float(lat2.min())),
                                       min(90.0, float(lat2.max()))), r) for r in regions2]
        self._active_tiles = fields
        return rays, fields, actual_top

    def sample(self, fields, latitude_deg, longitude_deg, altitude_km_amsl):
        try:
            from pyitu.atmosphere import sample_field
        except ImportError as exc:
            raise StudyPlanError("AtmosphereRegionManager requires pyitu") from exc
        from pyitu.atmosphere import AtmosphericState
        lat, lon, alt = np.broadcast_arrays(np.asarray(latitude_deg, float),
                                             self._normalise_longitude(longitude_deg),
                                             np.asarray(altitude_km_amsl, float))
        shape = lat.shape
        outputs = {k: np.full(shape, np.nan, dtype=np.float64)
                   for k in ("pressure_total_hpa", "temperature_k", "water_vapour_density_g_m3")}
        valid = np.zeros(shape, dtype=bool)
        extension_used = np.zeros(shape, dtype=bool)
        for field in fields:
            state = sample_field(field, lat, lon, alt)
            state_valid = np.asarray(state.valid, dtype=bool)
            take = state_valid & ~valid
            for key in outputs:
                outputs[key][take] = np.asarray(getattr(state, key))[take]
            provenance = getattr(state, "lower_boundary_extension_used", None)
            if provenance is not None:
                extension_used[take] = np.asarray(provenance, dtype=bool)[take]
            valid |= state_valid
        p = outputs["pressure_total_hpa"]
        t = outputs["temperature_k"]
        rho = outputs["water_vapour_density_g_m3"]
        e = rho * t / 216.7
        valid &= np.isfinite(p) & np.isfinite(t) & np.isfinite(rho) & (p >= e) & (rho >= 0)
        return AtmosphericState(p, t, rho, alt, e, p - e, valid, extension_used)
