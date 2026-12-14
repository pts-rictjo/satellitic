"""Reusable radio/link calculations for trajectory-driven studies.

All geometry uses explicit frames. Power aggregation is linear; dB conversion
is confined to reporting boundaries. The pyitu adapter accepts a callable so
satellitic does not impose a pyitu version or import it at package import time.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Any
import numpy as np

from .avoidance import (
    AvoidanceError, AngularAvoidanceResult, angular_avoidance_keep_mask,
    combine_eligibility_mask,
)

C0 = 299_792_458.0
K_B = 1.380649e-23


class RadioError(ValueError):
    """Invalid radio model, units, frame, or link geometry."""


def apply_ngso_gso_avoidance(link_eligibility, candidate_positions,
                             comparison_positions, observer_positions, angle_deg, *,
                             candidate_chunk_size=8192, backend="auto"):
    """Apply apparent NGSO-GSO angular exclusion to an existing link mask.

    Position arrays use the common ``(frame, object, 3)`` Cartesian convention;
    ``link_eligibility`` must broadcast to the resulting ``(frame, observer, candidate)``
    avoidance mask. Returns ``(filtered_mask, diagnostics)``. This function is
    intentionally independent of scenario parsing and trajectory indexing, so
    radio-link engines can use the same operator as the visibility/baseline tools.
    """
    result = angular_avoidance_keep_mask(
        candidate_positions, comparison_positions, observer_positions, angle_deg,
        candidate_chunk_size=candidate_chunk_size, backend=backend,
    )
    try:
        filtered = combine_eligibility_mask(link_eligibility, result.keep_mask)
    except AvoidanceError as exc:
        raise RadioError(str(exc)) from exc
    return filtered, result


def db_to_linear(db):
    return np.power(10.0, np.asarray(db, dtype=np.float64) / 10.0)


def linear_to_db(value):
    value = np.asarray(value, dtype=np.float64)
    if np.any(value < 0):
        raise RadioError("Linear power/ratio cannot be negative")
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(value)


def unit_vector(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(~np.isfinite(n)) or np.any(n <= 0):
        raise RadioError("Direction vectors must be finite and non-zero")
    return v / n


def enu_basis(longitude_deg, latitude_deg):
    """Return ECEF basis vectors (east, north, up), azimuth clockwise from north."""
    lon, lat = np.deg2rad(longitude_deg), np.deg2rad(latitude_deg)
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    north = np.stack((-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)), axis=-1)
    up = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=-1)
    return east, north, up


def ecef_los_to_az_el(los_ecef, longitude_deg, latitude_deg):
    """Convert ECEF LOS vectors to local azimuth/elevation in degrees."""
    los = unit_vector(los_ecef)
    east, north, up = enu_basis(longitude_deg, latitude_deg)
    e = np.sum(los * east, axis=-1); n = np.sum(los * north, axis=-1); u = np.sum(los * up, axis=-1)
    return np.mod(np.rad2deg(np.arctan2(e, n)), 360.0), np.rad2deg(np.arcsin(np.clip(u, -1, 1)))


def antenna_gain_dbi(pattern: dict[str, Any] | None, azimuth_deg, elevation_deg):
    """Evaluate isotropic, constant, or regular tabulated az/el antenna pattern.

    Tabulated form: {type:'grid', azimuth_deg:[...], elevation_deg:[...],
    gain_dbi:[[...], ...]}. Azimuth is periodic; elevation is clamped.
    """
    pattern = pattern or {"type": "isotropic"}
    kind = pattern.get("type", "isotropic")
    az, el = np.broadcast_arrays(np.asarray(azimuth_deg, float), np.asarray(elevation_deg, float))
    if kind == "isotropic":
        return np.zeros_like(az)
    if kind == "constant":
        return np.full_like(az, float(pattern.get("gain_dbi", 0.0)))
    if kind != "grid":
        raise RadioError(f"Unsupported antenna pattern type {kind!r}")
    aa = np.asarray(pattern["azimuth_deg"], float); ee = np.asarray(pattern["elevation_deg"], float)
    gg = np.asarray(pattern["gain_dbi"], float)
    if aa.ndim != 1 or ee.ndim != 1 or gg.shape != (ee.size, aa.size) or aa.size < 2 or ee.size < 2:
        raise RadioError("Grid pattern requires >=2 azimuth/elevation samples and gain shape (elevation, azimuth)")
    if np.any(np.diff(aa) <= 0) or np.any(np.diff(ee) <= 0) or not np.all(np.isfinite(gg)):
        raise RadioError("Antenna grid axes must increase and gains must be finite")
    # Periodically extend azimuth for wrap-safe interpolation.
    az0 = aa[0]; period = 360.0
    azq = (az - az0) % period + az0
    ax = np.concatenate((aa, [aa[0] + period])); gext = np.concatenate((gg, gg[:, :1]), axis=1)
    elq = np.clip(el, ee[0], ee[-1])
    i = np.clip(np.searchsorted(ee, elq, side="right") - 1, 0, ee.size-2)
    j = np.clip(np.searchsorted(ax, azq, side="right") - 1, 0, ax.size-2)
    fy = (elq-ee[i])/(ee[i+1]-ee[i]); fx = (azq-ax[j])/(ax[j+1]-ax[j])
    return ((1-fy)*((1-fx)*gext[i,j] + fx*gext[i,j+1]) + fy*((1-fx)*gext[i+1,j] + fx*gext[i+1,j+1]))


def spectral_overlap_hz(tx: dict, rx: dict) -> float:
    """Integrate piecewise-constant TX PSD through the RX filter mask.

    With both masks, the return value is integrated received spectral power
    in watts for the supplied TX PSD. Without either mask, it is rectangular
    occupied-band overlap in Hz. Supplying only one mask is an error: silently
    ignoring a configured emission or receive mask would be unsafe.

    TX `emission_mask` entries: {offset_hz, psd_dbw_per_hz}; RX
    `filter_mask` entries: {offset_hz, gain_db}. Offsets define bin centres;
    optional `bin_width_hz` defines each bin width. Without masks, use
    rectangular occupied bandwidth and unity receive filter.
    """
    ft = float(tx["frequency_hz"]); fr = float(rx["frequency_hz"])
    bt = float(tx.get("bandwidth_hz", 0.0)); br = float(rx.get("bandwidth_hz", 0.0))
    if min(ft, fr) <= 0 or min(bt, br) < 0:
        raise RadioError("Frequencies must be positive and bandwidths non-negative")
    has_tx_mask = "emission_mask" in tx
    has_rx_mask = "filter_mask" in rx
    if has_tx_mask != has_rx_mask:
        raise RadioError("emission_mask and filter_mask must be supplied together")
    if not has_tx_mask:
        return max(0.0, min(ft+bt/2, fr+br/2)-max(ft-bt/2, fr-br/2))
    tm, rm = tx["emission_mask"], rx["filter_mask"]
    total = 0.0
    for t in tm:
        tw = float(t["bin_width_hz"]); tc = ft + float(t["offset_hz"])
        for r in rm:
            rw = float(r["bin_width_hz"]); rc = fr + float(r["offset_hz"])
            overlap = max(0.0, min(tc+tw/2, rc+rw/2)-max(tc-tw/2, rc-rw/2))
            if overlap:
                total += overlap * float(db_to_linear(t["psd_dbw_per_hz"])) * float(db_to_linear(r.get("gain_db", 0.0)))
    return total


def free_space_path_loss_db(distance_m, frequency_hz):
    d, f = np.broadcast_arrays(np.asarray(distance_m, float), np.asarray(frequency_hz, float))
    if np.any(d <= 0) or np.any(f <= 0): raise RadioError("Distance and frequency must be positive")
    return 20*np.log10(4*np.pi*d*f/C0)


def received_power_dbw(tx_power_dbw, tx_gain_dbi, rx_gain_dbi, distance_m, frequency_hz,
                       *, tx_loss_db=0.0, rx_loss_db=0.0, additional_loss_db=0.0):
    return (np.asarray(tx_power_dbw) + np.asarray(tx_gain_dbi) + np.asarray(rx_gain_dbi)
            - free_space_path_loss_db(distance_m, frequency_hz) - tx_loss_db - rx_loss_db - additional_loss_db)


def pfd_dbw_m2(power_dbw, tx_gain_dbi, distance_m):
    """Far-field power flux density for EIRP (dBW/m²), before propagation loss."""
    d = np.asarray(distance_m, float)
    if np.any(d <= 0): raise RadioError("Distance must be positive")
    return np.asarray(power_dbw) + np.asarray(tx_gain_dbi) - 10*np.log10(4*np.pi*d*d)


def thermal_noise_dbw(bandwidth_hz, *, noise_figure_db=0.0, temperature_k=290.0):
    if bandwidth_hz <= 0 or temperature_k <= 0: raise RadioError("Bandwidth and temperature must be positive")
    return 10*np.log10(K_B*temperature_k*bandwidth_hz) + noise_figure_db


def aggregate_interference_dbw(power_dbw, axis=-1):
    """Aggregate simultaneous interferers in watts, then return dBW."""
    p = np.asarray(power_dbw, dtype=np.float64)
    return linear_to_db(np.sum(db_to_linear(p), axis=axis))


def interference_ratios(interference_dbw, noise_dbw, wanted_signal_dbw=None):
    """Return I/N and optionally I/S in dB; inputs must use same reference bandwidth."""
    result = {"in_db": np.asarray(interference_dbw)-np.asarray(noise_dbw)}
    if wanted_signal_dbw is not None:
        result["is_db"] = np.asarray(interference_dbw)-np.asarray(wanted_signal_dbw)
    return result


def apply_pyitu_attenuation(model: Callable[..., Any], *, frequency_hz, elevation_deg,
                             latitude_deg=0.0, longitude_deg=0.0, height_m=0.0, **kwargs):
    """Call a pyitu-backed attenuation adapter; returns non-negative dB loss.

    `model` is deliberately injected: pyitu APIs evolve and users may select
    P.676, P.618, P.840, etc. The adapter must return attenuation in dB and
    accept these named physical inputs. No silent fallback to zero loss.
    """
    loss = np.asarray(model(frequency_hz=frequency_hz, elevation_deg=elevation_deg,
                            latitude_deg=latitude_deg, longitude_deg=longitude_deg,
                            height_m=height_m, **kwargs), dtype=np.float64)
    if np.any(~np.isfinite(loss)) or np.any(loss < 0):
        raise RadioError("Propagation adapter must return finite non-negative attenuation in dB")
    return loss


@dataclass(frozen=True)
class LinkGeometry:
    distance_m: np.ndarray
    los_ecef: np.ndarray
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray


def ground_link_geometry(tx_ecef, rx_ecef, rx_longitude_deg, rx_latitude_deg):
    """Ground-to-ground LOS and receiver-local az/el; positions in common ECEF."""
    delta = np.asarray(tx_ecef, float)-np.asarray(rx_ecef, float)
    distance = np.linalg.norm(delta, axis=-1)
    if np.any(distance <= 0): raise RadioError("Coincident link endpoints")
    los = delta/distance[..., None]
    az, el = ecef_los_to_az_el(los, rx_longitude_deg, rx_latitude_deg)
    return LinkGeometry(distance, los, az, el)


def satellite_ground_geometry(satellite_ecef, ground_ecef, longitude_deg, latitude_deg):
    """Satellite-to-ground geometry in a common Earth-fixed frame.

    Inputs broadcast over leading dimensions; satellite is the transmitter-side
    endpoint and az/el are measured at the ground terminal towards the satellite.
    """
    return ground_link_geometry(satellite_ecef, ground_ecef, longitude_deg, latitude_deg)


def pyitu_p676_batch(frequency_ghz, pressure_dry_hpa, vapour_pressure_hpa,
                     temperature_k, segment_length_km, *, valid_segment_mask=None):
    """P.676-13 batch gaseous attenuation using pyitu's NumPy reference path.

    Inputs use pyitu units: GHz, hPa, K and km. Returns pyitu's PathBatchResult.
    Import is lazy so geometry-only satellitic use does not require pyitu.
    """
    try:
        from pyitu.atmosphere import integrate_path_batch
    except ImportError as exc:
        raise ImportError("pyitu>=0.12.0 is required for P.676 propagation") from exc
    return integrate_path_batch(frequency_ghz, pressure_dry_hpa, vapour_pressure_hpa,
                                temperature_k, segment_length_km,
                                valid_segment_mask=valid_segment_mask)


def pyitu_p838_rain_specific_attenuation(frequency_ghz, rain_rate_mm_h, *,
                                        elevation_deg=90.0, polarization="C",
                                        polarization_tilt_deg=None):
    """P.838-3 rain specific attenuation gamma_R in dB/km via pyitu."""
    try:
        from pyitu.p838 import rain_gamma
    except ImportError as exc:
        raise ImportError("pyitu>=0.12.0 is required for P.838 rain attenuation") from exc
    return rain_gamma(frequency_ghz, rain_rate_mm_h, pol=polarization,
                      elevation_deg=elevation_deg,
                      polarization_tilt_deg=polarization_tilt_deg)


def inertial_to_body_fixed(vectors_inertial, times_s, *, spin_axis_inertial,
                           angular_rate_rad_s, prime_meridian_angle_rad=0.0):
    """Rotate inertial vectors into the body-fixed frame defined by scenario orientation.

    This is the inverse of the Rodrigues body-fixed-to-inertial rotation used
    by the existing visibility engine. The leading vector axis must correspond
    to `times_s`; remaining dimensions (e.g. satellite) are broadcast.
    """
    v = np.asarray(vectors_inertial, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64)
    if v.ndim < 2 or v.shape[0] != t.size or v.shape[-1] != 3:
        raise RadioError("vectors must have shape (time, ..., 3) matching times_s")
    axis = unit_vector(np.asarray(spin_axis_inertial, dtype=np.float64))
    if axis.shape != (3,): raise RadioError("spin_axis_inertial must be a 3-vector")
    theta = prime_meridian_angle_rad + angular_rate_rad_s*t
    c = np.cos(theta).reshape((t.size,) + (1,)*(v.ndim-2) + (1,))
    s = np.sin(theta).reshape((t.size,) + (1,)*(v.ndim-2) + (1,))
    ax = axis.reshape((1,)*(v.ndim-1)+(3,))
    cross = np.cross(ax, v); dot = np.sum(ax*v, axis=-1, keepdims=True)
    # Inverse Rodrigues rotation: angle -theta.
    return v*c - cross*s + ax*dot*(1.0-c)
