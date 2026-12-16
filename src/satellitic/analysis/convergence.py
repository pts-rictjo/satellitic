"""Numerical convergence and backend timing utilities for deterministic P.676."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any
import numpy as np

from .study import PropagationProfile, StudyPlanError, make_pyitu_p676_batch_adapter


@dataclass(frozen=True)
class P676ConvergenceResult:
    frequency_hz: float
    segment_counts: tuple[int, ...]
    attenuation_db: tuple[np.ndarray, ...]
    max_abs_delta_db: tuple[float, ...]
    rms_delta_db: tuple[float, ...]
    max_relative_delta: tuple[float, ...]
    tolerance_db: float
    relative_tolerance: float
    converged: bool


def run_p676_segment_convergence(geometry, provider, *, frequency_hz: float,
                                 segment_counts=(16, 32, 64, 128),
                                 tolerance_db: float = 0.01,
                                 relative_tolerance: float = 0.001,
                                 backend: str = "numpy") -> P676ConvergenceResult:
    """Evaluate P.676 attenuation over increasing ray-segment counts.

    Differences are measured between each result and the immediately finer
    discretisation. ``converged`` requires the final pair to satisfy both the
    requested maximum absolute and relative differences. Relative differences
    use max(abs(finer value), 1e-6) as denominator. This is a numerical
    quadrature diagnostic, not validation against an independent ITU implementation.
    """
    counts = tuple(int(x) for x in segment_counts)
    if len(counts) < 2 or any(x < 2 for x in counts) or tuple(sorted(set(counts))) != counts:
        raise ValueError("segment_counts must contain at least two strictly increasing integers >= 2")
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be finite and positive")
    if not np.isfinite(tolerance_db) or tolerance_db <= 0:
        raise ValueError("tolerance_db must be finite and positive")
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0:
        raise ValueError("relative_tolerance must be finite and positive")
    if not hasattr(provider, "with_segment_count"):
        raise TypeError("provider must implement with_segment_count(segment_count)")
    outputs = []
    for count in counts:
        profile = PropagationProfile(
            id=f"p676-convergence-{count}", model="itu-r-p.676-13-annex-1",
            mode="deterministic", edition="13", backend=backend)
        adapter = make_pyitu_p676_batch_adapter(provider.with_segment_count(count))
        result = adapter(profile=profile, context=None, geometry=geometry,
                         frequency_hz=frequency_hz)
        values = np.asarray(result.attenuation_db, dtype=np.float64)
        if np.any(~np.isfinite(values)):
            raise StudyPlanError(f"P.676 convergence run at {count} segments produced non-finite attenuation")
        outputs.append(values)
    max_delta, rms_delta, max_relative = [], [], []
    for coarse, fine in zip(outputs[:-1], outputs[1:]):
        delta = fine - coarse
        absolute = np.abs(delta)
        relative = absolute / np.maximum(np.abs(fine), 1e-6)
        max_delta.append(float(np.max(absolute)) if absolute.size else 0.0)
        rms_delta.append(float(np.sqrt(np.mean(delta * delta))) if delta.size else 0.0)
        max_relative.append(float(np.max(relative)) if relative.size else 0.0)
    return P676ConvergenceResult(
        frequency_hz=float(frequency_hz), segment_counts=counts,
        attenuation_db=tuple(outputs), max_abs_delta_db=tuple(max_delta),
        rms_delta_db=tuple(rms_delta), max_relative_delta=tuple(max_relative),
        tolerance_db=float(tolerance_db), relative_tolerance=float(relative_tolerance),
        converged=bool(max_delta[-1] <= tolerance_db and
                       max_relative[-1] <= relative_tolerance))


def benchmark_p676_backends(geometry, provider, *, frequency_hz: float,
                            segment_count: int = 64, repeats: int = 5,
                            warmup: int = 1) -> dict[str, Any]:
    """Benchmark complete provider+P.676 calls for NumPy and JAX backends.

    JAX compilation is excluded by a separate warm-up call. Reported times
    include atmospheric sampling and host synchronisation, making the result
    relevant to the current NumPy-streamed analyzer boundary.
    """
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be positive and warmup non-negative")
    results = {}
    for backend in ("numpy", "jax"):
        profile = PropagationProfile(
            id=f"p676-benchmark-{backend}", model="itu-r-p.676-13-annex-1",
            mode="deterministic", edition="13", backend=backend)
        adapter = make_pyitu_p676_batch_adapter(provider.with_segment_count(segment_count))
        try:
            for _ in range(warmup):
                adapter(profile=profile, context=None, geometry=geometry,
                        frequency_hz=frequency_hz)
            timings = []
            last = None
            for _ in range(repeats):
                start = perf_counter()
                last = adapter(profile=profile, context=None, geometry=geometry,
                               frequency_hz=frequency_hz)
                timings.append(perf_counter() - start)
            results[backend] = {
                "seconds": timings,
                "mean_seconds": float(np.mean(timings)),
                "median_seconds": float(np.median(timings)),
                "attenuation_db": np.asarray(last.attenuation_db),
                "available": True,
            }
        except (ImportError, StudyPlanError) as exc:
            if backend == "numpy":
                raise
            results[backend] = {"available": False, "reason": str(exc)}
    if results.get("jax", {}).get("available"):
        results["numpy_vs_jax_max_abs_delta_db"] = float(np.max(np.abs(
            results["numpy"]["attenuation_db"] - results["jax"]["attenuation_db"])))
    return results
