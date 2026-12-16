"""Radio protection and optional, explicitly configured ACM diagnostics."""
from __future__ import annotations

from typing import Any, Mapping
import numpy as np


class ProtectionConfigurationError(ValueError):
    """Invalid protection or ACM diagnostic configuration."""


def resolve_acm_diagnostic(protection: Mapping[str, Any], receiver_definitions: list[Mapping[str, Any]]):
    """Resolve an optional ACM mode against every participating victim receiver.

    Expected configuration::

        protection:
          diagnostics:
            acm_is:
              enabled: true
              modulation: 256-QAM
              coding_rate: "3/4"

    Each receiver declares ``acm_modes`` as a list of objects containing
    modulation, coding_rate and required_cn_db. No mode or threshold is
    inferred by the analysis engine.
    """
    diagnostics = protection.get("diagnostics", {}) or {}
    if not isinstance(diagnostics, Mapping):
        raise ProtectionConfigurationError("protection.diagnostics must be an object")
    cfg = diagnostics.get("acm_is")
    if cfg is None:
        return None
    if not isinstance(cfg, Mapping):
        raise ProtectionConfigurationError("protection.diagnostics.acm_is must be an object")
    enabled = cfg.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ProtectionConfigurationError("protection.diagnostics.acm_is.enabled must be boolean")
    if not enabled:
        return None
    modulation = cfg.get("modulation")
    coding_rate = cfg.get("coding_rate")
    if not isinstance(modulation, str) or not modulation.strip():
        raise ProtectionConfigurationError("enabled ACM I/S diagnostic requires modulation")
    if not isinstance(coding_rate, str) or not coding_rate.strip():
        raise ProtectionConfigurationError("enabled ACM I/S diagnostic requires coding_rate")
    if not receiver_definitions:
        raise ProtectionConfigurationError("ACM I/S diagnostic requires at least one configured victim receiver")

    thresholds = []
    for i, receiver in enumerate(receiver_definitions):
        modes = receiver.get("acm_modes")
        if not isinstance(modes, list):
            raise ProtectionConfigurationError(
                f"receiver {i} must declare acm_modes to enable the ACM I/S diagnostic")
        matches = [m for m in modes if isinstance(m, Mapping)
                   and str(m.get("modulation", "")).casefold() == modulation.casefold()
                   and str(m.get("coding_rate", "")).strip() == coding_rate.strip()]
        if len(matches) != 1:
            raise ProtectionConfigurationError(
                f"receiver {i} does not declare exactly one supported ACM mode "
                f"{modulation} {coding_rate}")
        threshold = matches[0].get("required_cn_db")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold):
            raise ProtectionConfigurationError(
                f"receiver {i} ACM mode {modulation} {coding_rate} requires finite required_cn_db")
        thresholds.append(float(threshold))
    if not np.allclose(thresholds, thresholds[0], rtol=0.0, atol=1e-9):
        raise ProtectionConfigurationError(
            "one study-level ACM mode currently requires the same required_cn_db at all victim receivers")
    return {"enabled": True, "modulation": modulation.strip(),
            "coding_rate": coding_rate.strip(), "required_cn_db": thresholds[0]}


def _dbsum(a_db, b_db):
    """Add two powers represented in dB, preserving -inf as zero power."""
    a, b = np.broadcast_arrays(np.asarray(a_db, dtype=np.float64),
                               np.asarray(b_db, dtype=np.float64))
    return 10.0 * np.log10(np.maximum(np.power(10.0, a / 10.0) +
                                      np.power(10.0, b / 10.0), 1e-300))


def evaluate_acm_is_diagnostic(interference_dbw, wanted_dbw, noise_dbw,
                               *, required_cn_db: float) -> dict[str, np.ndarray]:
    """Calculate I/S and wanted C/N margin before and after added interference."""
    i, c, n = np.broadcast_arrays(np.asarray(interference_dbw, dtype=np.float64),
                                  np.asarray(wanted_dbw, dtype=np.float64),
                                  np.asarray(noise_dbw, dtype=np.float64))
    if np.any(np.isnan(i)) or np.any(np.isnan(c)) or np.any(~np.isfinite(n)):
        raise ProtectionConfigurationError("ACM diagnostic powers must not contain NaN; noise must be finite")
    if not np.isfinite(required_cn_db):
        raise ProtectionConfigurationError("required_cn_db must be finite")
    cn_before = c - n
    total_noise_interference = _dbsum(n, i)
    cn_after = c - total_noise_interference
    is_db = i - c
    return {
        "is_db": is_db,
        "cn_before_db": cn_before,
        "cn_after_db": cn_after,
        "margin_before_db": cn_before - float(required_cn_db),
        "margin_after_db": cn_after - float(required_cn_db),
        "margin_consumed_db": cn_before - cn_after,
        "mode_satisfied_after": cn_after >= float(required_cn_db),
    }
