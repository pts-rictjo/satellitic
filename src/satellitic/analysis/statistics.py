"""Reusable time-aware statistics for sampled trajectory metrics.

Time-weighted quantiles use a deterministic weighted inverted-CDF estimator:
trajectory intervals contribute half their duration to each endpoint sample.
Threshold occupancy is integrated linearly between finite endpoint samples.
Intervals longer than the configured gap limit are excluded, never bridged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


class TemporalStatisticsError(ValueError):
    """Invalid temporal-statistics input or configuration."""


@dataclass(frozen=True)
class TemporalStatisticsResult:
    frame_count: int
    valid_frames: int
    frame_percentage: float | None
    time_percentage: float | None
    valid_duration_s: float
    total_span_s: float
    coverage_percentage: float | None
    gap_count: int
    gap_duration_s: float
    unobserved_interval_count: int
    unobserved_duration_s: float
    mean_sample: float | None
    percentiles_frame: dict[str, float | None]
    percentiles_time: dict[str, float | None]

    def as_dict(self) -> dict:
        return {
            'frame_count': self.frame_count,
            'valid_frames': self.valid_frames,
            'frame_percentage': self.frame_percentage,
            'time_percentage': self.time_percentage,
            'valid_duration_s': self.valid_duration_s,
            'total_span_s': self.total_span_s,
            'coverage_percentage': self.coverage_percentage,
            'gap_count': self.gap_count,
            'gap_duration_s': self.gap_duration_s,
            'unobserved_interval_count': self.unobserved_interval_count,
            'unobserved_duration_s': self.unobserved_duration_s,
            'mean_sample': self.mean_sample,
            'percentiles_frame': self.percentiles_frame,
            'percentiles_time': self.percentiles_time,
        }


class TemporalStatisticsOperator:
    """Compute reproducible frame- and time-based statistics.

    Parameters
    ----------
    percentiles:
        Percentile levels in [0, 100]. Both percentile estimators use the
        inverted-CDF convention. The time-weighted estimator assigns half of
        each valid interval's duration to each endpoint sample.
    max_gap_s:
        Explicit maximum interval duration considered continuous. If omitted,
        ``gap_factor * median(diff(timestamps))`` is used. Set to ``None`` and
        ``gap_factor=None`` to disable gap rejection (not recommended).
    gap_factor:
        Robust default gap detector multiplier; default 3.0.
    """
    def __init__(self, percentiles: Sequence[float] = (50, 95, 99), *,
                 max_gap_s: float | None = None, gap_factor: float | None = 3.0):
        p = tuple(float(x) for x in percentiles)
        if not p or any(not np.isfinite(x) or x < 0 or x > 100 for x in p):
            raise TemporalStatisticsError('percentiles must be non-empty values in [0, 100]')
        if max_gap_s is not None and (not np.isfinite(max_gap_s) or max_gap_s <= 0):
            raise TemporalStatisticsError('max_gap_s must be finite and positive')
        if gap_factor is not None and (not np.isfinite(gap_factor) or gap_factor <= 1):
            raise TemporalStatisticsError('gap_factor must be greater than 1')
        if max_gap_s is None and gap_factor is None:
            raise TemporalStatisticsError('configure max_gap_s or gap_factor to detect gaps')
        self.percentiles = p
        self.max_gap_s = max_gap_s
        self.gap_factor = gap_factor

    @staticmethod
    def _weighted_inverted_cdf(values, weights, percentile):
        good = np.isfinite(weights) & (weights > 0) & ~np.isnan(values)
        if not np.any(good):
            return None
        v = np.asarray(values)[good]
        w = np.asarray(weights, dtype=np.float64)[good]
        order = np.argsort(v, kind='stable')
        v, w = v[order], w[order]
        if percentile <= 0:
            return float(v[0])
        if percentile >= 100:
            return float(v[-1])
        target = (percentile / 100.0) * np.sum(w)
        idx = min(int(np.searchsorted(np.cumsum(w), target, side='left')), len(v)-1)
        return float(v[idx])

    def _gap_limit(self, t):
        if self.max_gap_s is not None:
            return float(self.max_gap_s)
        if self.gap_factor is None or len(t) < 2:
            return np.inf
        return float(self.gap_factor * np.median(np.diff(t)))

    def evaluate(self, timestamps_s, values, *, threshold: float | None = None) -> TemporalStatisticsResult:
        t = np.asarray(timestamps_s, dtype=np.float64)
        v = np.asarray(values, dtype=np.float64)
        if t.ndim != 1 or v.ndim != 1 or len(t) != len(v):
            raise TemporalStatisticsError('timestamps_s and values must be equal-length 1D arrays')
        if len(t) == 0:
            raise TemporalStatisticsError('at least one timestamp is required')
        if not np.all(np.isfinite(t)) or (len(t) > 1 and np.any(np.diff(t) <= 0)):
            raise TemporalStatisticsError('timestamps must be finite and strictly increasing')
        if threshold is not None and not np.isfinite(threshold):
            raise TemporalStatisticsError('threshold must be finite')

        n = len(t)
        valid = ~np.isnan(v)  # +/- infinity are meaningful e.g. no signal -> -inf I/N.
        valid_count = int(valid.sum())
        frame_pct = (float(np.mean(v[valid] > threshold) * 100.0)
                     if threshold is not None and valid_count else None)
        if n == 1:
            return TemporalStatisticsResult(n, valid_count, frame_pct, None, 0.0, 0.0,
                None, 0, 0.0, 0, 0.0, float(np.mean(v[valid])) if valid_count else None,
                {str(p): (float(np.quantile(v[valid], p/100, method='inverted_cdf')) if valid_count else None) for p in self.percentiles},
                {str(p): None for p in self.percentiles})

        dt = np.diff(t)
        gap_limit = self._gap_limit(t)
        gap = dt > gap_limit
        # A continuous interval is only observed when both endpoint samples exist.
        connected = (~gap) & valid[:-1] & valid[1:]
        duration = np.where(connected, dt, 0.0)
        valid_duration = float(np.sum(duration))
        total_span = float(t[-1] - t[0])
        gap_duration = float(np.sum(dt[gap]))
        gap_count = int(np.sum(gap))
        unobserved_count = int(np.sum(~connected))
        unobserved_duration = float(total_span - valid_duration)

        # Time weights: each connected interval contributes half to each endpoint.
        weights = np.zeros(n, dtype=np.float64)
        np.add.at(weights, np.flatnonzero(connected), duration[connected] * 0.5)
        np.add.at(weights, np.flatnonzero(connected) + 1, duration[connected] * 0.5)
        frame_percentiles = {}
        time_percentiles = {}
        for p in self.percentiles:
            frame_percentiles[str(p)] = (float(np.quantile(v[valid], p/100, method='inverted_cdf')) if valid_count else None)
            time_percentiles[str(p)] = self._weighted_inverted_cdf(v, weights, p)

        time_exceed = None
        if threshold is not None and valid_duration > 0:
            exceed_duration = 0.0
            for i in np.flatnonzero(connected):
                a, b, d = v[i], v[i+1], dt[i]
                if a > threshold and b > threshold:
                    exceed_duration += d
                elif a <= threshold and b <= threshold:
                    continue
                elif np.isfinite(a) and np.isfinite(b):
                    # Linear crossing; strict > has zero measure at the crossing.
                    fraction = float(np.clip((threshold - a) / (b - a), 0.0, 1.0))
                    exceed_duration += d * ((1.0 - fraction) if b > a else fraction)
                else:
                    # Infinite endpoints are categorical states, not linearly interpolable.
                    exceed_duration += d * (0.5 if (a > threshold or b > threshold) else 0.0)
            time_exceed = float(100.0 * exceed_duration / valid_duration)

        mean_sample = float(np.mean(v[valid])) if valid_count else None
        return TemporalStatisticsResult(n, valid_count, frame_pct, time_exceed,
            valid_duration, total_span,
            (100.0 * valid_duration / total_span if total_span > 0 else None),
            gap_count, gap_duration, unobserved_count, unobserved_duration,
            mean_sample, frame_percentiles, time_percentiles)
