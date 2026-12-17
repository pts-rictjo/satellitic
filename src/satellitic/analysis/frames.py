"""Validated trajectory frame and SI-unit adapter for radio-link analysis.

The simulator's Cartesian trajectory is kept authoritative.  This adapter
validates its declared inertial reference, subtracts a selected body's state
when requested, and only performs an inertial-to-body-fixed rotation when the
caller supplies an explicit orientation model.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import Mapping

import numpy as np


class FrameAdapterError(ValueError):
    """Trajectory frame or unit metadata cannot safely support conversion."""


@dataclass(frozen=True)
class FrameDescription:
    mode: str
    origin_particle_index: int
    origin_particle_name: str
    axes: str
    position_unit: str
    velocity_unit: str
    time_unit: str
    recognized: bool


class TrajectoryFrameAdapter:
    """Validate frame/unit metadata and expose body-relative state vectors.

    Supported simulator modes are ``ssb_icrf``, ``inertial``, ``barycentric``
    and ``most_massive``.  These are source-frame descriptions, not output
    frames.  ``body_centred_inertial`` is obtained by subtracting the selected
    body's position and velocity. ``body_fixed`` additionally requires an
    explicit orientation mapping with spin_axis_inertial, angular_rate_rad_s,
    and optionally prime_meridian_angle_rad.
    """

    SUPPORTED_MODES = {"ssb_icrf", "inertial", "barycentric", "most_massive"}

    def __init__(self, trajectory_source, *, unknown_frame="warn"):
        if unknown_frame not in {"warn", "error"}:
            raise ValueError("unknown_frame must be 'warn' or 'error'")
        self.source = trajectory_source
        meta = trajectory_source.metadata or {}
        ledger = trajectory_source.ledger or {}
        frame_meta = meta.get("coordinate_frame") or ledger.get("coordinate_frame") or {}
        ledger_frame = ledger.get("coordinate_frame") or {}
        if meta.get("coordinate_frame") and ledger.get("coordinate_frame"):
            if frame_meta != ledger_frame:
                raise FrameAdapterError("Metadata and ledger coordinate_frame declarations disagree")

        params = ledger.get("run_parameters") or {}
        mode = params.get("coordinate_frame")
        if mode is None:
            mode = self._infer_mode(frame_meta)
        mode = str(mode) if mode is not None else "unrecognized"
        recognized = mode in self.SUPPORTED_MODES
        if not recognized:
            message = (f"Unrecognized trajectory coordinate frame {mode!r}; "
                       "radio-link coordinate conversion is disabled until the frame is declared.")
            if unknown_frame == "error":
                raise FrameAdapterError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)

        axes = str(frame_meta.get("axes", ""))
        if recognized and axes != "inertial_cartesian":
            raise FrameAdapterError(f"Unsupported coordinate axes {axes!r}; expected 'inertial_cartesian'")
        origin_index = int(frame_meta.get("origin_particle_index", -999999))
        origin_name = str(frame_meta.get("origin_particle_name", ""))
        units = ledger.get("units") or {}
        position_unit = str(meta.get("position_unit", units.get("position", "")))
        velocity_unit = str(meta.get("velocity_unit", units.get("velocity", "")))
        time_unit = str(meta.get("time_unit", units.get("time", "")))
        expected = {"position": (position_unit, "m"),
                    "velocity": (velocity_unit, "m/s"),
                    "time": (time_unit, "s")}
        for label, (actual, required) in expected.items():
            if actual != required:
                raise FrameAdapterError(
                    f"Unsupported or missing {label} unit {actual!r}; expected {required!r}. "
                    "No implicit unit conversion is performed."
                )
        if recognized and not origin_name:
            raise FrameAdapterError("Recognized coordinate frame is missing origin_particle_name")
        if recognized:
            expected_origin = {
                "ssb_icrf": ("solar_system_barycenter", -1),
                "inertial": ("inertial_origin", -1),
                "barycentric": ("system_barycentre_velocity_reference", -1),
            }.get(mode)
            if expected_origin is not None and (origin_name, origin_index) != expected_origin:
                raise FrameAdapterError(
                    f"Frame mode {mode!r} conflicts with origin metadata "
                    f"({origin_name!r}, {origin_index})"
                )
            if mode == "most_massive" and origin_index < 0:
                raise FrameAdapterError("most_massive frame requires a non-negative origin_particle_index")
        for field in ("origin_position_m", "origin_velocity_m_s"):
            value = np.asarray(frame_meta.get(field, []), dtype=np.float64)
            if recognized and (value.shape != (3,) or not np.all(np.isfinite(value))):
                raise FrameAdapterError(f"Recognized coordinate frame requires finite 3-vector {field}")
        self.description = FrameDescription(
            mode, origin_index, origin_name, axes, position_unit, velocity_unit,
            time_unit, recognized,
        )

    @staticmethod
    def _infer_mode(frame):
        name = str(frame.get("origin_particle_name", ""))
        index = int(frame.get("origin_particle_index", -999999))
        if name == "solar_system_barycenter" and index == -1:
            return "ssb_icrf"
        if name == "inertial_origin" and index == -1:
            return "inertial"
        if name == "system_barycentre_velocity_reference" and index == -1:
            return "barycentric"
        if index >= 0:
            return "most_massive"
        return None

    def _require_recognized(self):
        if not self.description.recognized:
            raise FrameAdapterError(
                f"Cannot convert coordinates from unrecognized frame {self.description.mode!r}"
            )

    def assert_radio_link_compatible(self):
        """Fail closed unless the source frame and SI units are recognized."""
        self._require_recognized()
        return self.description

    def body_centred_inertial(self, positions_m, velocities_m_s, particle_indices,
                              body_index: int):
        """Return positions/velocities relative to a body, preserving ICRF axes.

        Arrays have shape ``(time, selected_particle, 3)``. ``particle_indices``
        maps the selected-particle axis to global TRJ indices.
        """
        self._require_recognized()
        p = np.asarray(positions_m)
        v = None if velocities_m_s is None else np.asarray(velocities_m_s)
        idx = np.asarray(particle_indices)
        if p.ndim != 3 or p.shape[1:] != (idx.size, 3):
            raise FrameAdapterError("positions_m must have shape (time, selected_particle, 3)")
        if v is not None and v.shape != p.shape:
            raise FrameAdapterError("velocities_m_s must match positions_m shape")
        found = np.flatnonzero(idx == int(body_index))
        if found.size != 1:
            raise FrameAdapterError(
                f"Target body global TRJ index {body_index} must occur exactly once in particle_indices"
            )
        b = int(found[0])
        relative_p = p - p[:, b:b+1, :]
        relative_v = None if v is None else v - v[:, b:b+1, :]
        return relative_p, relative_v

    def body_fixed(self, vectors_body_centred_inertial, times_s, *, orientation: Mapping):
        """Rotate body-centred inertial vectors using an explicit spin model."""
        self._require_recognized()
        if not isinstance(orientation, Mapping):
            raise FrameAdapterError("body_fixed conversion requires an orientation mapping")
        required = ("spin_axis_inertial", "angular_rate_rad_s")
        missing = [k for k in required if k not in orientation]
        if missing:
            raise FrameAdapterError(f"Orientation model is missing {missing}")
        from .radio import inertial_to_body_fixed
        return inertial_to_body_fixed(
            vectors_body_centred_inertial, times_s,
            spin_axis_inertial=orientation["spin_axis_inertial"],
            angular_rate_rad_s=float(orientation["angular_rate_rad_s"]),
            prime_meridian_angle_rad=float(orientation.get("prime_meridian_angle_rad", 0.0)),
        )
