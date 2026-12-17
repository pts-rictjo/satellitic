"""IAU 2006/2000A Earth orientation and WGS-84 station geometry.

The high-accuracy inertial-to-ITRF rotation is delegated to ERFA/SOFA
(``pyerfa``).  Time-scale conversion and Earth-orientation parameters (EOP)
are deliberately explicit inputs: this module never treats TDB as UT1 or
silently substitutes a nominal spin axis for Earth orientation.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class EarthOrientationError(ValueError):
    """Invalid Earth-orientation epochs, EOP, or station geometry."""


@dataclass(frozen=True)
class StationGeometry:
    """WGS-84 station coordinates and local ENU basis in ITRF/ECEF."""
    ecef_m: np.ndarray
    east: np.ndarray
    north: np.ndarray
    up: np.ndarray


def _finite_scalar(value, name):
    value = float(value)
    if not np.isfinite(value):
        raise EarthOrientationError(f"{name} must be finite")
    return value


def _frame_values(value, nframe, name):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        a = np.full(nframe, float(a), dtype=np.float64)
    if a.shape != (nframe,) or not np.all(np.isfinite(a)):
        raise EarthOrientationError(f"{name} must be finite scalar or shape ({nframe},)")
    return a


class Iau2006EarthOrientationProvider:
    """Transform GCRS/ICRF-aligned inertial vectors into ITRF using ERFA.

    Parameters are specified at trajectory frame zero. ``epoch_tdb_jd`` must
    match the trajectory metadata. ``epoch_tt_jd`` and ``epoch_ut1_jd`` are
    independently converted epochs for the same instant; supplying them
    explicitly prevents an accidental TDB/UTC/UT1 conflation. ``xp_arcsec``
    and ``yp_arcsec`` are polar-motion coordinates at each requested frame,
    either scalars (constant over a short run) or arrays matching the frames.

    For long runs, provide per-frame EOP arrays and frame-specific TT/UT1
    Julian dates from a trusted IERS/EOP source. The provider does not fetch or
    interpolate EOP tables itself.
    """

    def __init__(self, *, epoch_tdb_jd, epoch_tt_jd, epoch_ut1_jd,
                 xp_arcsec=0.0, yp_arcsec=0.0,
                 frame_tt_jd=None, frame_ut1_jd=None):
        self.epoch_tdb_jd = _finite_scalar(epoch_tdb_jd, "epoch_tdb_jd")
        self.epoch_tt_jd = _finite_scalar(epoch_tt_jd, "epoch_tt_jd")
        self.epoch_ut1_jd = _finite_scalar(epoch_ut1_jd, "epoch_ut1_jd")
        self.xp_arcsec = xp_arcsec
        self.yp_arcsec = yp_arcsec
        self.frame_tt_jd = frame_tt_jd
        self.frame_ut1_jd = frame_ut1_jd

    def inertial_to_itrf(self, vectors_inertial, times_s):
        """Rotate ``(time, ..., 3)`` GCRS vectors into ITRF/ECEF metres.

        ``times_s`` is elapsed SI seconds from frame zero. ERFA's c2t06a
        applies IAU 2006 precession, IAU 2000A nutation, Earth rotation angle,
        and polar motion in the standard celestial-to-terrestrial sequence.
        """
        try:
            import erfa
        except ImportError as exc:
            raise ImportError(
                "The IAU 2006/2000A Earth-orientation transform requires pyerfa; "
                "install satellitic[earth-orientation]."
            ) from exc
        vectors = np.asarray(vectors_inertial, dtype=np.float64)
        times = np.asarray(times_s, dtype=np.float64)
        if vectors.ndim < 2 or vectors.shape[0] != times.size or vectors.shape[-1] != 3:
            raise EarthOrientationError("vectors must have shape (time, ..., 3) matching times_s")
        if times.ndim != 1 or not np.all(np.isfinite(times)) or not np.all(np.isfinite(vectors)):
            raise EarthOrientationError("times_s and vectors must be finite")
        n = times.size
        xp = np.deg2rad(_frame_values(self.xp_arcsec, n, "xp_arcsec") / 3600.0)
        yp = np.deg2rad(_frame_values(self.yp_arcsec, n, "yp_arcsec") / 3600.0)
        days = times / 86400.0
        tt = (self.epoch_tt_jd + days if self.frame_tt_jd is None else
              _frame_values(self.frame_tt_jd, n, "frame_tt_jd"))
        ut1 = (self.epoch_ut1_jd + days if self.frame_ut1_jd is None else
               _frame_values(self.frame_ut1_jd, n, "frame_ut1_jd"))
        # Two-part Julian dates retain sub-millisecond precision for ERFA.
        date1 = np.full(n, 2451545.0, dtype=np.float64)
        tt2 = tt - date1
        ut12 = ut1 - date1
        matrices = np.asarray(erfa.c2t06a(date1, tt2, date1, ut12, xp, yp), dtype=np.float64)
        if matrices.shape != (n, 3, 3) or not np.all(np.isfinite(matrices)):
            raise EarthOrientationError("ERFA returned invalid celestial-to-terrestrial matrices")
        return np.einsum("tij,t...j->t...i", matrices, vectors)


def station_geometry_wgs84(longitude_deg, latitude_deg, height_m=0.0) -> StationGeometry:
    """Return geodetic station ECEF position and east/north/up unit vectors.

    Longitude is positive east; latitude is geodetic; height is metres above
    the WGS-84 ellipsoid. Output axes are ITRF/ECEF-compatible.
    """
    lon = np.deg2rad(_finite_scalar(longitude_deg, "longitude_deg"))
    lat = np.deg2rad(_finite_scalar(latitude_deg, "latitude_deg"))
    h = _finite_scalar(height_m, "height_m")
    if not -90.0 <= float(latitude_deg) <= 90.0:
        raise EarthOrientationError("latitude_deg must be in [-90, 90]")
    a = 6378137.0
    inv_f = 298.257223563
    f = 1.0 / inv_f
    e2 = f * (2.0 - f)
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    nrad = a / np.sqrt(1.0 - e2 * sl * sl)
    ecef = np.array([(nrad + h) * cl * co,
                     (nrad + h) * cl * so,
                     (nrad * (1.0 - e2) + h) * sl], dtype=np.float64)
    east = np.array([-so, co, 0.0], dtype=np.float64)
    north = np.array([-sl * co, -sl * so, cl], dtype=np.float64)
    up = np.array([cl * co, cl * so, sl], dtype=np.float64)
    return StationGeometry(ecef, east, north, up)


def itrf_los_to_az_el(los_itrf, station: StationGeometry):
    """Convert ITRF line-of-sight vectors to azimuth (north through east) and elevation."""
    los = np.asarray(los_itrf, dtype=np.float64)
    if los.shape[-1] != 3 or not np.all(np.isfinite(los)):
        raise EarthOrientationError("los_itrf must be finite with final dimension 3")
    norm = np.linalg.norm(los, axis=-1, keepdims=True)
    if np.any(norm <= 0.0):
        raise EarthOrientationError("line-of-sight vectors must be non-zero")
    u = los / norm
    e = np.sum(u * station.east, axis=-1)
    n = np.sum(u * station.north, axis=-1)
    z = np.sum(u * station.up, axis=-1)
    az = np.mod(np.rad2deg(np.arctan2(e, n)), 360.0)
    el = np.rad2deg(np.arcsin(np.clip(z, -1.0, 1.0)))
    return az, el
