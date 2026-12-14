"""Reusable angular-exclusion operators for satellite and radio-link studies.

The operator is deliberately independent of trajectory files, satellite groups,
radio systems and the visibility analyser. Callers resolve their populations,
then pass position arrays in one common Cartesian frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any
import numpy as np


class AvoidanceError(ValueError):
    """Invalid angular-avoidance configuration or geometry."""


@dataclass(frozen=True)
class AngularAvoidanceResult:
    """Per-observer candidate mask and diagnostic metadata.

    ``keep_mask`` has shape ``(frame, observer, candidate)``. A True value
    means that the candidate is outside every comparison-source exclusion cone.
    """
    keep_mask: np.ndarray
    angle_deg: float
    backend: str
    candidate_count: int
    comparison_count: int
    observer_count: int


@lru_cache(maxsize=32)
def _jax_kernel(chunk_size: int, candidate_count: int):
    import jax
    import jax.numpy as jnp

    padded_count = ((candidate_count + chunk_size - 1) // chunk_size) * chunk_size

    def one_observer(candidates, comparisons, observer, cos_limit):
        cvec = candidates - observer[None, :]
        rvec = comparisons - observer[None, :]
        tiny = jnp.finfo(candidates.dtype).tiny
        cnorm = jnp.linalg.norm(cvec, axis=-1, keepdims=True)
        rnorm = jnp.linalg.norm(rvec, axis=-1, keepdims=True)
        cunit = cvec / jnp.maximum(cnorm, tiny)
        runit = rvec / jnp.maximum(rnorm, tiny)
        if padded_count != candidate_count:
            cunit = jnp.pad(cunit, ((0, padded_count-candidate_count), (0, 0)))
        blocks = cunit.reshape((-1, chunk_size, 3))

        def compare(block):
            dots = jnp.matmul(block, runit.T, precision=jax.lax.Precision.HIGHEST)
            # Exact boundary is retained; only dot > cos(angle) is excluded.
            return jnp.max(dots, axis=1) <= cos_limit

        return jax.lax.map(compare, blocks, batch_size=min(4, blocks.shape[0])).reshape(-1)[:candidate_count]

    def one_frame(candidates, comparisons, observers, cos_limit):
        return jax.lax.map(
            lambda observer: one_observer(candidates, comparisons, observer, cos_limit),
            observers,
        )

    def all_frames(candidates, comparisons, observers, cos_limit):
        return jax.lax.map(
            lambda values: one_frame(values[0], values[1], values[2], cos_limit),
            (candidates, comparisons, observers),
        )

    return jax.jit(all_frames)


def _validate_positions(candidate_positions, comparison_positions, observer_positions):
    candidates = np.asarray(candidate_positions)
    comparisons = np.asarray(comparison_positions)
    observers = np.asarray(observer_positions)
    for name, value in (("candidate_positions", candidates),
                        ("comparison_positions", comparisons),
                        ("observer_positions", observers)):
        if value.ndim != 3 or value.shape[-1] != 3:
            raise AvoidanceError(f"{name} must have shape (frame, item, 3)")
        if not np.all(np.isfinite(value)):
            raise AvoidanceError(f"{name} must contain only finite coordinates")
    if candidates.shape[0] != comparisons.shape[0] or candidates.shape[0] != observers.shape[0]:
        raise AvoidanceError("All position arrays must have the same frame count")
    if comparisons.shape[1] == 0:
        raise AvoidanceError("At least one comparison satellite is required")
    if observers.shape[1] == 0:
        raise AvoidanceError("At least one observer is required")
    return candidates, comparisons, observers


def angular_avoidance_keep_mask(candidate_positions, comparison_positions,
                                observer_positions, angle_deg: float, *,
                                candidate_chunk_size: int = 8192,
                                backend: str = "auto") -> AngularAvoidanceResult:
    """Evaluate apparent angular separation from observers to comparison objects.

    All positions must use the same Cartesian reference frame and units. Arrays
    are ``(frame, candidate/comparison/observer, 3)``. Candidate ``i`` is kept
    for observer ``g`` when its angular separation from every comparison object
    is greater than or equal to ``angle_deg``.

    JAX processes the full frame batch in one compiled call and bounds the
    temporary dot-product matrix to ``candidate_chunk_size x N_comparison``.
    NumPy is the float64 reference/fallback implementation.
    """
    candidates, comparisons, observers = _validate_positions(
        candidate_positions, comparison_positions, observer_positions
    )
    if isinstance(angle_deg, bool) or not np.isscalar(angle_deg) or not np.isfinite(angle_deg) or not 0.0 < float(angle_deg) <= 180.0:
        raise AvoidanceError("angle_deg must be finite and in (0, 180]")
    if isinstance(candidate_chunk_size, bool) or not isinstance(candidate_chunk_size, (int, np.integer)) or candidate_chunk_size < 1:
        raise AvoidanceError("candidate_chunk_size must be a positive integer")
    backend = str(backend).casefold()
    if backend not in ("auto", "jax", "numpy"):
        raise AvoidanceError("backend must be 'auto', 'jax' or 'numpy'")

    t_count, candidate_count, _ = candidates.shape
    comparison_count = comparisons.shape[1]
    observer_count = observers.shape[1]
    if candidate_count == 0:
        mask = np.ones((t_count, observer_count, 0), dtype=bool)
        return AngularAvoidanceResult(mask, float(angle_deg), "numpy", 0, comparison_count, observer_count)

    # Do geometric calculations in float64; this does not restore precision
    # absent from the source trajectory.
    candidates64 = np.asarray(candidates, dtype=np.float64)
    comparisons64 = np.asarray(comparisons, dtype=np.float64)
    observers64 = np.asarray(observers, dtype=np.float64)
    for label, vectors in (("candidate", candidates64), ("comparison", comparisons64)):
        distance = np.linalg.norm(vectors[:, None, :, :] - observers64[:, :, None, :], axis=-1)
        if np.any(~np.isfinite(distance)) or np.any(distance <= 0):
            raise AvoidanceError(f"{label} satellite and observer positions must not coincide")

    cos_limit = float(np.cos(np.deg2rad(float(angle_deg))))
    actual_backend = "numpy"
    use_jax = backend != "numpy"
    jax = jnp = None
    if use_jax:
        try:
            import jax as _jax
            import jax.numpy as _jnp
            devices = _jax.devices()
            accelerator = any(getattr(d, "platform", "") in ("gpu", "tpu") for d in devices)
            if backend == "auto" and not accelerator:
                use_jax = False
            else:
                jax, jnp = _jax, _jnp
        except Exception as exc:
            if backend == "jax":
                raise AvoidanceError("JAX backend requested but JAX could not initialise") from exc
            use_jax = False

    if use_jax and jax is not None:
        try:
            with jax.enable_x64():
                kernel = _jax_kernel(int(candidate_chunk_size), int(candidate_count))
                output = kernel(
                    jnp.asarray(candidates64), jnp.asarray(comparisons64),
                    jnp.asarray(observers64), jnp.asarray(cos_limit, dtype=jnp.float64),
                )
                mask = np.asarray(jax.device_get(output), dtype=bool)
            actual_backend = "jax"
        except Exception as exc:
            if backend == "jax":
                raise AvoidanceError("JAX angular-avoidance execution failed") from exc
            mask = _numpy_mask(candidates64, comparisons64, observers64, cos_limit, int(candidate_chunk_size))
    else:
        mask = _numpy_mask(candidates64, comparisons64, observers64, cos_limit, int(candidate_chunk_size))

    return AngularAvoidanceResult(mask, float(angle_deg), actual_backend,
                                  candidate_count, comparison_count, observer_count)


def _numpy_mask(candidates, comparisons, observers, cos_limit, chunk_size):
    t_count, candidate_count, _ = candidates.shape
    result = np.ones((t_count, observers.shape[1], candidate_count), dtype=bool)
    for ti in range(t_count):
        for oi in range(observers.shape[1]):
            cvec = candidates[ti] - observers[ti, oi]
            rvec = comparisons[ti] - observers[ti, oi]
            cunit = cvec / np.linalg.norm(cvec, axis=-1, keepdims=True)
            runit = rvec / np.linalg.norm(rvec, axis=-1, keepdims=True)
            for start in range(0, candidate_count, chunk_size):
                stop = min(start + chunk_size, candidate_count)
                dots = cunit[start:stop] @ runit.T
                result[ti, oi, start:stop] = np.max(dots, axis=1) <= cos_limit
    return result


def combine_eligibility_mask(link_eligibility, avoidance_keep_mask):
    """Combine an existing link mask with an avoidance mask by broadcasting.

    The returned mask is a new boolean array; inputs are not modified.
    """
    try:
        return np.asarray(link_eligibility, dtype=bool) & np.asarray(avoidance_keep_mask, dtype=bool)
    except ValueError as exc:
        raise AvoidanceError("Link-eligibility and avoidance masks are not broadcast-compatible") from exc
