"""Deterministic terrestrial receive-antenna pointing sweep and refinement.

The operator evaluates candidate boresights against a time series of incoming
satellite directions and received powers *before* receive-antenna gain. It is
independent of trajectory I/O so it can be used in a study preflight or on
cached link geometry without rerunning propagation.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .radio import antenna_gain_dbi, db_to_linear, linear_to_db
from .statistics import TemporalStatisticsOperator, TemporalStatisticsError


class PointingSweepError(ValueError):
    """Invalid angular sweep or link-power input."""


@dataclass(frozen=True)
class PointingSweepResult:
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    score_dbw: np.ndarray
    coarse_azimuth_deg: np.ndarray
    coarse_elevation_deg: np.ndarray
    coarse_score_dbw: np.ndarray
    objective_percentile: float
    refinement_levels: int
    diagnostics: dict


def _relative_angles(azimuth_deg, elevation_deg, boresight_azimuth_deg, boresight_elevation_deg):
    """Project ENU LOS onto a right-handed antenna frame whose z is boresight."""
    az, el = np.broadcast_arrays(np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg))
    az0, el0 = np.deg2rad(boresight_azimuth_deg), np.deg2rad(boresight_elevation_deg)
    los = np.stack((np.cos(el)*np.sin(az), np.cos(el)*np.cos(az), np.sin(el)), axis=-1)
    bore = np.asarray([np.cos(el0)*np.sin(az0), np.cos(el0)*np.cos(az0), np.sin(el0)])
    right = np.asarray([np.cos(az0), -np.sin(az0), 0.0])
    up = np.cross(right, bore)
    norm = np.linalg.norm(up)
    if norm < 1e-12:
        # At zenith/nadir azimuth is undefined; choose a deterministic roll.
        right = np.asarray([1.0, 0.0, 0.0])
        up = np.cross(right, bore)
        norm = np.linalg.norm(up)
    up /= norm
    x = np.sum(los*right, axis=-1)
    y = np.sum(los*up, axis=-1)
    z = np.sum(los*bore, axis=-1)
    return np.rad2deg(np.arctan2(x, z)), np.rad2deg(np.arctan2(y, np.sqrt(x*x+z*z)))


def _axis(start, stop, step, *, periodic=False):
    if not np.all(np.isfinite([start, stop, step])) or step <= 0 or stop <= start:
        raise PointingSweepError("Sweep bounds must be finite, increasing, with positive step")
    count = int(np.floor((stop-start)/step + 1e-10)) + 1
    values = start + np.arange(count, dtype=np.float64)*step
    if periodic and abs(values[-1]-stop) < 1e-9:
        values = values[:-1]
    elif not periodic and values[-1] < stop-1e-9:
        values = np.append(values, stop)
    return values


def sweep_receiver_pointing(pattern, incoming_azimuth_deg, incoming_elevation_deg,
                            received_power_without_rx_gain_dbw, *,
                            azimuth_range_deg=(0.0, 360.0), elevation_range_deg=(0.0, 90.0),
                            azimuth_step_deg=5.0, elevation_step_deg=2.0,
                            objective_percentile=100.0, refine_levels=2,
                            refine_factor=5, top_k=4, timestamps_s=None,
                            objective_time_basis="time", max_gap_s=None, gap_factor=3.0, time_chunk_size=4096, candidate_batch_size=8):
    """Find high-interference FS receive boresights by grid sweep + refinement.

    Inputs broadcast to ``(time, link)`` (or ``(link,)``). Power is dBW before
    RX antenna gain; NaN marks ineligible links. At each candidate boresight,
    directional gains are applied, simultaneous links are summed in watts, and
    the requested temporal percentile of aggregate dBW is scored. This is a
    deterministic orientation search, not a Monte Carlo model.
    """
    az, el, p = np.broadcast_arrays(np.asarray(incoming_azimuth_deg, float),
                                    np.asarray(incoming_elevation_deg, float),
                                    np.asarray(received_power_without_rx_gain_dbw, float))
    if az.ndim == 1:
        az, el, p = az[None, :], el[None, :], p[None, :]
    if az.ndim != 2:
        raise PointingSweepError("Incoming angles and powers must broadcast to (time, link)")
    if isinstance(time_chunk_size, bool) or int(time_chunk_size) != time_chunk_size or time_chunk_size < 1:
        raise PointingSweepError("time_chunk_size must be a positive integer")
    time_chunk_size = int(time_chunk_size)
    if isinstance(candidate_batch_size, bool) or int(candidate_batch_size) != candidate_batch_size or candidate_batch_size < 1:
        raise PointingSweepError('candidate_batch_size must be a positive integer')
    candidate_batch_size = int(candidate_batch_size)
    if timestamps_s is None:
        timestamps = np.arange(az.shape[0], dtype=np.float64)
        has_real_timestamps = False
    else:
        timestamps = np.asarray(timestamps_s, dtype=np.float64)
        has_real_timestamps = True
        if timestamps.ndim != 1 or len(timestamps) != az.shape[0] or not np.all(np.isfinite(timestamps)) or (len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0)):
            raise PointingSweepError("timestamps_s must be finite, strictly increasing and match the time axis")
    if objective_time_basis not in ("time", "frame"):
        raise PointingSweepError("objective_time_basis must be 'time' or 'frame'")
    try:
        temporal_operator = TemporalStatisticsOperator((objective_percentile,), max_gap_s=max_gap_s, gap_factor=gap_factor)
    except TemporalStatisticsError as exc:
        raise PointingSweepError(str(exc)) from exc
    valid_link_samples = 0
    for start in range(0, az.shape[0], time_chunk_size):
        stop = min(start + time_chunk_size, az.shape[0])
        chunk_valid = np.isfinite(az[start:stop]) & np.isfinite(el[start:stop]) & np.isfinite(p[start:stop])
        valid_link_samples += int(np.count_nonzero(chunk_valid))
        if np.any((el[start:stop][chunk_valid] < -90) | (el[start:stop][chunk_valid] > 90)):
            raise PointingSweepError("Incoming elevation must be in [-90, 90] degrees")
    if valid_link_samples == 0:
        raise PointingSweepError("No finite eligible link samples were supplied")
    if not 0 <= objective_percentile <= 100:
        raise PointingSweepError("objective_percentile must be in [0, 100]")
    if isinstance(refine_levels, bool) or int(refine_levels) != refine_levels or refine_levels < 0:
        raise PointingSweepError("refine_levels must be a non-negative integer")
    if isinstance(refine_factor, bool) or int(refine_factor) != refine_factor or refine_factor < 2:
        raise PointingSweepError("refine_factor must be an integer >= 2")
    if isinstance(top_k, bool) or int(top_k) != top_k or top_k < 1:
        raise PointingSweepError("top_k must be a positive integer")
    az0, az1 = map(float, azimuth_range_deg)
    el0, el1 = map(float, elevation_range_deg)
    if not (-90 <= el0 < el1 <= 90):
        raise PointingSweepError("elevation_range_deg must be increasing within [-90, 90]")
    if az1 <= az0 or az1-az0 > 360.0+1e-9:
        raise PointingSweepError("azimuth_range_deg must span >0 and at most 360 degrees")
    az_axis = _axis(az0, az1, float(azimuth_step_deg), periodic=abs(az1-az0-360.0)<1e-9)
    el_axis = _axis(el0, el1, float(elevation_step_deg))

    def aggregate_for_orientation(baz, bel):
        # Only one time chunk of link-level intermediates exists at a time.
        aggregate = np.full(az.shape[0], np.nan, dtype=np.float64)
        for start in range(0, az.shape[0], time_chunk_size):
            stop = min(start + time_chunk_size, az.shape[0])
            azc, elc, pc = az[start:stop], el[start:stop], p[start:stop]
            validc = np.isfinite(azc) & np.isfinite(elc) & np.isfinite(pc)
            raz, rel = _relative_angles(azc, elc, baz, bel)
            gain = antenna_gain_dbi(pattern, raz, rel)
            power = np.where(validc, db_to_linear(pc + gain), 0.0)
            per_time = np.sum(power, axis=1)
            aggregate[start:stop] = np.where(per_time > 0, linear_to_db(per_time), np.nan)
        return aggregate

    def score_candidates(candidates):
        """Score candidate boresights in vectorized candidate/time/link blocks.

        Only a bounded ``candidate_batch_size × time_chunk_size × links``
        gain/power intermediate is materialized. Exact temporal statistics
        remain candidate-wise after the vectorized physical aggregation.
        """
        candidate_array = np.asarray(candidates, dtype=np.float64)
        scores = np.full(len(candidate_array), -np.inf, dtype=np.float64)
        for candidate_start in range(0, len(candidate_array), candidate_batch_size):
            candidate_stop = min(candidate_start + candidate_batch_size, len(candidate_array))
            candidate_block = candidate_array[candidate_start:candidate_stop]
            baz = np.deg2rad(candidate_block[:, 0])[:, None, None]
            bel = np.deg2rad(candidate_block[:, 1])[:, None, None]
            aggregate = np.full((len(candidate_block), az.shape[0]), np.nan, dtype=np.float64)
            for start in range(0, az.shape[0], time_chunk_size):
                stop = min(start + time_chunk_size, az.shape[0])
                azc = np.deg2rad(az[None, start:stop, :])
                elc = np.deg2rad(el[None, start:stop, :])
                cos_el = np.cos(elc)
                delta_az = azc - baz
                x = cos_el * np.sin(delta_az)
                y = -np.sin(bel) * cos_el * np.cos(delta_az) + np.cos(bel) * np.sin(elc)
                z = np.cos(bel) * cos_el * np.cos(delta_az) + np.sin(bel) * np.sin(elc)
                relative_az = np.rad2deg(np.arctan2(x, z))
                relative_el = np.rad2deg(np.arctan2(y, np.sqrt(x*x + z*z)))
                gain = antenna_gain_dbi(pattern, relative_az, relative_el)
                valid = (np.isfinite(az[start:stop]) & np.isfinite(el[start:stop]) &
                         np.isfinite(p[start:stop]))
                power = np.where(valid[None, :, :],
                                 db_to_linear(p[None, start:stop, :] + gain), 0.0)
                per_time = np.sum(power, axis=-1)
                aggregate[:, start:stop] = np.where(
                    per_time > 0.0, linear_to_db(per_time), np.nan)
            for local_index, values in enumerate(aggregate):
                if objective_time_basis == "time" and has_real_timestamps and len(timestamps) > 1:
                    temporal = temporal_operator.evaluate(timestamps, values)
                    score = temporal.percentiles_time[str(float(objective_percentile))]
                else:
                    finite = values[~np.isnan(values)]
                    score = (float(np.quantile(finite, objective_percentile / 100.0, method="inverted_cdf"))
                             if finite.size else None)
                if score is not None:
                    scores[candidate_start + local_index] = float(score)
        return scores

    coarse = [(float(a), float(e)) for e in el_axis for a in az_axis]
    coarse_scores = score_candidates(coarse)
    all_candidates = list(coarse)
    all_scores = list(coarse_scores)
    best_indices = np.argsort(coarse_scores)[-min(int(top_k), len(coarse)):][::-1]
    centers = [coarse[int(i)] for i in best_indices]
    da, de = float(azimuth_step_deg), float(elevation_step_deg)
    for level in range(int(refine_levels)):
        da /= int(refine_factor); de /= int(refine_factor)
        candidates = []
        seen = set()
        for ca, ce in centers:
            for de_offset in (-de, 0.0, de):
                ee = ce + de_offset
                if ee < el0-1e-9 or ee > el1+1e-9:
                    continue
                for da_offset in (-da, 0.0, da):
                    aa = ca + da_offset
                    if abs(az1-az0-360.0) < 1e-9:
                        aa = (aa-az0) % 360.0 + az0
                    elif aa < az0-1e-9 or aa > az1+1e-9:
                        continue
                    key = (round(aa, 10), round(ee, 10))
                    if key not in seen:
                        seen.add(key); candidates.append((aa, ee))
        if not candidates:
            break
        scores = score_candidates(candidates)
        all_candidates.extend(candidates); all_scores.extend(scores.tolist())
        best = np.argsort(scores)[-min(int(top_k), len(scores)):][::-1]
        centers = [candidates[int(i)] for i in best]

    # Deduplicate coarse/refinement overlap, retaining best score per orientation.
    unique = {}
    for candidate, score in zip(all_candidates, all_scores):
        key = (round(candidate[0], 9), round(candidate[1], 9))
        unique[key] = max(float(score), unique.get(key, -np.inf))
    ordered = sorted(unique.items(), key=lambda item: item[1], reverse=True)
    best_az, best_el = ordered[0][0]
    best_frame_dbw = aggregate_for_orientation(best_az, best_el)
    best_frame_dbw = np.where(np.isnan(best_frame_dbw), -np.inf, best_frame_dbw)
    finite_frame = ~np.isnan(best_frame_dbw)
    worst_frame = int(np.argmax(np.where(finite_frame, best_frame_dbw, -np.inf))) if np.any(finite_frame) else None
    temporal_detail = (temporal_operator.evaluate(timestamps, best_frame_dbw).as_dict()
                       if has_real_timestamps and len(timestamps) > 1 else None)
    return PointingSweepResult(
        azimuth_deg=np.asarray([x[0][0] for x in ordered]),
        elevation_deg=np.asarray([x[0][1] for x in ordered]),
        score_dbw=np.asarray([x[1] for x in ordered]),
        coarse_azimuth_deg=np.asarray([x[0] for x in coarse]),
        coarse_elevation_deg=np.asarray([x[1] for x in coarse]),
        coarse_score_dbw=coarse_scores,
        objective_percentile=float(objective_percentile),
        refinement_levels=int(refine_levels),
        diagnostics={"best_azimuth_deg": best_az, "best_elevation_deg": best_el,
                     "candidate_count": len(unique), "coarse_candidate_count": len(coarse),
                     "valid_link_samples": int(valid_link_samples),
                     "time_chunk_size": int(time_chunk_size),
                     "candidate_batch_size": int(candidate_batch_size),
                     "candidate_evaluation_backend": "numpy_vectorized",
                     "objective": ("time-weighted percentile of per-frame linear-power aggregate" if objective_time_basis == "time" and has_real_timestamps else "frame-weighted inverted-CDF percentile of per-frame linear-power aggregate"),
                     "objective_time_basis": (objective_time_basis if has_real_timestamps and len(timestamps) > 1
                                               else "frame_single_sample_or_no_timestamps"),
                     "temporal_statistics": temporal_detail,
                     "worst_frame_index": worst_frame,
                     "worst_timestamp_s": (float(timestamps[worst_frame]) if worst_frame is not None and has_real_timestamps else None),
                     "worst_frame_interference_dbw": (float(best_frame_dbw[worst_frame]) if worst_frame is not None else None),
                     "worst_frame_in_db": None,
                     "power_reference": "input received power before RX antenna gain"})
