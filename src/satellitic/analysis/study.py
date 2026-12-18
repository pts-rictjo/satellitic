"""Compiled study execution layer binding scenarios to propagation and analysis.

The module deliberately does not implement ITU-R propagation equations. It
resolves study declarations, validates model provenance and provides a stable
adapter boundary for pyitu (or another propagation implementation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping
import json
import math
import hashlib
import platform
import sys
from importlib import metadata as importlib_metadata
from datetime import datetime, timezone


class StudyPlanError(ValueError):
    """Invalid or incomplete study plan."""


@dataclass(frozen=True)
class PropagationProfile:
    id: str
    model: str
    mode: str = "deterministic"
    edition: str | None = None
    backend: str = "numpy"
    adapter: str | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    environmental_data: Mapping[str, Any] = field(default_factory=dict)
    model_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LinkGeometryBatch:
    """Resolved physical geometry for one ground-point/link batch.

    Leading dimensions are (time, satellite) unless stated otherwise. Positions
    are metres in the trajectory inertial frame; the body-fixed ground vector
    and orientation metadata allow a ray provider to construct atmospheric
    segments without reopening the trajectory or recomputing link geometry.
    """
    time_s: Any
    distance_m: Any
    azimuth_deg: Any
    elevation_deg: Any
    line_of_sight_sat_to_ground: Any
    satellite_position_relative_m: Any
    satellite_position_inertial_m: Any
    ground_position_inertial_m: Any
    ground_position_body_fixed_m: Any
    planet_center_inertial_m: Any
    ground_latitude_deg: float
    ground_longitude_deg: float
    ground_height_m: float
    spin_axis_inertial: tuple[float, float, float]
    angular_rate_rad_s: float
    prime_meridian_angle_rad: float
    valid_mask: Any
    satellite_velocity_relative_m_s: Any = None
    coordinate_frame: str = "trajectory_inertial"


@dataclass(frozen=True)
class PropagationOutput:
    """Application-side view of the pyitu propagation result contract.

    ``attenuation_db`` is used for deterministic values or stochastic
    realizations. Statistical models instead expose ``exceedance_curves``;
    the frame-by-frame radio operator deliberately does not consume them.
    """
    attenuation_db: Any | None
    model: str
    mode: str
    edition: str | None = None
    components_db: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    exceedance_curves: Mapping[str, Any] = field(default_factory=dict)
    status: str = "ok"
    validity: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    terrain_diffraction: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PropagationAdapter:
    """Callable implementation bound to a validated propagation profile.

    Adapter callables receive physical link inputs as keyword arguments plus
    ``profile`` and ``context``. They may return an ndarray or PropagationOutput.
    """
    profile: PropagationProfile
    function: Callable[..., Any]
    context: Any = field(default=None, repr=False, compare=False)

    def _normalise_result(self, result):
        if isinstance(result, PropagationOutput) or all(
                hasattr(result, name) for name in ("model", "mode", "attenuation_db")):
            if result.model != self.profile.model:
                raise StudyPlanError(
                    f"Adapter for {self.profile.id!r} returned model {result.model!r}, "
                    f"expected {self.profile.model!r}"
                )
            if result.mode != self.profile.mode:
                raise StudyPlanError(
                    f"Adapter for {self.profile.id!r} returned mode {result.mode!r}, "
                    f"expected {self.profile.mode!r}"
                )
            if (self.profile.edition is not None and result.edition is not None
                    and str(result.edition) != str(self.profile.edition)):
                raise StudyPlanError(
                    f"Adapter for {self.profile.id!r} returned edition {result.edition!r}, "
                    f"expected {self.profile.edition!r}"
                )
            if isinstance(result, PropagationOutput):
                return result
            # Structural interoperability: pyitu PropagationResult is accepted
            # without making pyitu a mandatory satellitic runtime dependency.
            return PropagationOutput(
                attenuation_db=result.attenuation_db, model=result.model,
                mode=result.mode, edition=getattr(result, "edition", None),
                components_db=getattr(result, "components_db", {}),
                diagnostics=getattr(result, "diagnostics", {}),
                exceedance_curves=getattr(result, "exceedance_curves", {}),
                status=getattr(result, "status", "ok"),
                validity=getattr(result, "validity", {}),
                provenance=getattr(result, "provenance", {}),
                warnings=tuple(getattr(result, "warnings", ())),
                terrain_diffraction=getattr(result, "to_dict", lambda: {})().get("terrain_diffraction", {}),
            )
        return PropagationOutput(
            attenuation_db=result, model=self.profile.model, mode=self.profile.mode,
            edition=self.profile.edition,
        )

    def __call__(self, **link_inputs):
        return self._normalise_result(
            self.function(profile=self.profile, context=self.context, **link_inputs)
        )

    def evaluate_spectrum(self, frequencies_hz, **link_inputs):
        """Evaluate several spectral components, batching where supported.

        Adapters with ``evaluate_spectrum`` can reuse sampled atmospheric rays
        across frequencies. Other adapters are called once per frequency, so
        legacy scalar callables retain their established contract.
        """
        import numpy as np
        frequencies = np.asarray(frequencies_hz, dtype=np.float64)
        if frequencies.ndim != 1 or frequencies.size == 0 or np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0):
            raise StudyPlanError("spectral frequencies must be a non-empty positive finite vector")
        method = getattr(self.function, "evaluate_spectrum", None)
        if not callable(method):
            return [self(frequency_hz=float(f), **link_inputs) for f in frequencies]
        raw = method(profile=self.profile, context=self.context,
                     frequency_hz=frequencies, **link_inputs)
        normalised = self._normalise_result(raw)
        if normalised.mode == "statistical":
            raise StudyPlanError("Statistical propagation curves are not spectral frame values; use the statistical propagation operator")
        values = np.asarray(normalised.attenuation_db, dtype=np.float64)
        if values.ndim < 1 or values.shape[0] != frequencies.size:
            raise StudyPlanError(
                f"Spectral propagation adapter returned shape {values.shape}; "
                f"expected a leading frequency axis of length {frequencies.size}"
            )
        per_frequency_components = []
        for i in range(frequencies.size):
            components = {}
            for name, component in normalised.components_db.items():
                component_array = np.asarray(component)
                components[name] = (component_array[i]
                                    if component_array.ndim >= 1 and component_array.shape[0] == frequencies.size
                                    else component)
            per_frequency_components.append(components)
        return [PropagationOutput(
            attenuation_db=values[i], model=normalised.model, mode=normalised.mode,
            edition=normalised.edition, components_db=per_frequency_components[i],
            diagnostics={**dict(normalised.diagnostics), "frequency_hz": float(frequencies[i])},
            status=normalised.status, validity=normalised.validity,
            provenance=normalised.provenance, warnings=normalised.warnings,
            terrain_diffraction=(normalised.diagnostics.get("frequency_results", [{}])[i]
                                 if i < len(normalised.diagnostics.get("frequency_results", []))
                                 else normalised.terrain_diffraction),
        ) for i in range(frequencies.size)]


class PyITUP676BatchAdapter:
    """Bridge pyitu's batched P.676 path integrator to a study profile.

    ``ray_provider`` is deliberately supplied by the application because the
    current pyitu API consumes atmospheric ray-segment states, while the
    uploaded satellitic release does not yet construct those segments. It must
    return pressure_dry_hpa, vapour_pressure_hpa, temperature_k and
    segment_length_km arrays with shape (time, satellite, segment), plus an
    optional valid_segment_mask. The provider receives a LinkGeometryBatch
    with endpoint positions, LOS, time, local angles and body orientation. It
    may use a prepared ERA5/P.835
    field or another documented atmosphere source.
    """

    def __init__(self, ray_provider: Callable[..., Mapping[str, Any]]):
        if not callable(ray_provider):
            raise TypeError("ray_provider must be callable")
        self.ray_provider = ray_provider

    def __call__(self, *, profile: PropagationProfile, context: PropagationContext,
                 frequency_hz, **link_inputs):
        import numpy as np
        if profile.model != "itu-r-p.676-13-annex-1":
            raise StudyPlanError("PyITUP676BatchAdapter requires model='itu-r-p.676-13-annex-1'")
        if profile.edition not in (None, "13"):
            raise StudyPlanError("PyITUP676BatchAdapter implements P.676-13 only")
        if profile.mode != "deterministic":
            raise StudyPlanError("P.676 spatial path integration is deterministic; use a statistical model for exceedance predictions")
        rays = self.ray_provider(profile=profile, context=context, **link_inputs)
        if not isinstance(rays, Mapping):
            raise StudyPlanError("P.676 ray_provider must return a mapping of atmospheric segment arrays")
        rays = dict(rays)
        required = ("pressure_dry_hpa", "vapour_pressure_hpa", "temperature_k", "segment_length_km")
        missing = [key for key in required if key not in rays]
        if missing:
            raise StudyPlanError(f"P.676 ray_provider omitted required arrays: {missing}")
        frequency_hz = np.asarray(frequency_hz, dtype=np.float64)
        if frequency_hz.ndim > 1 or frequency_hz.size == 0 or np.any(~np.isfinite(frequency_hz)) or np.any(frequency_hz <= 0):
            raise StudyPlanError("P.676 frequency_hz must be a positive scalar or one-dimensional vector")
        spectral = frequency_hz.ndim == 1
        frequency_ghz = frequency_hz / 1e9
        if spectral:
            # Atmospheric ray geometry is independent of frequency. Add a
            # leading frequency axis and reuse the same sampled ray states.
            if np.asarray(rays["pressure_dry_hpa"]).ndim != 3:
                raise StudyPlanError("Spectral P.676 batching expects ray arrays shaped (time, satellite, segment)")
            target_shape = (frequency_hz.size,) + np.asarray(rays["pressure_dry_hpa"]).shape
            for key in required:
                rays[key] = np.broadcast_to(np.asarray(rays[key])[None, ...], target_shape)
            if rays.get("valid_segment_mask") is not None:
                rays["valid_segment_mask"] = np.broadcast_to(
                    np.asarray(rays["valid_segment_mask"], dtype=bool)[None, ...], target_shape)
            frequency_ghz = frequency_ghz[:, None, None]
        if profile.backend == "jax":
            try:
                import jax.numpy as jnp
                from pyitu.atmosphere.jax import integrate_path_batch_jit
            except ImportError as exc:
                raise StudyPlanError("JAX P.676 adapter requires pyitu[jax]") from exc
            attenuation, path_length, count = integrate_path_batch_jit(
                jnp.asarray(frequency_ghz),
                jnp.asarray(rays["pressure_dry_hpa"]),
                jnp.asarray(rays["vapour_pressure_hpa"]),
                jnp.asarray(rays["temperature_k"]),
                jnp.asarray(rays["segment_length_km"]),
                None if rays.get("valid_segment_mask") is None else jnp.asarray(rays["valid_segment_mask"]),
            )
            # RadioLinkAnalyzer is currently a NumPy streaming consumer. The
            # device result is synchronised at this explicit adapter boundary.
            import numpy as np
            attenuation = np.asarray(attenuation)
            path_length = np.asarray(path_length)
            count = np.asarray(count)
        else:
            from pyitu.atmosphere import integrate_path_batch
            result = integrate_path_batch(
                frequency_ghz, rays["pressure_dry_hpa"], rays["vapour_pressure_hpa"],
                rays["temperature_k"], rays["segment_length_km"],
                valid_segment_mask=rays.get("valid_segment_mask"),
            )
            attenuation = result.attenuation_db
            path_length = result.path_length_km
            count = result.valid_segment_count
        return PropagationOutput(
            attenuation_db=attenuation, model=profile.model, mode=profile.mode,
            edition=profile.edition,
            diagnostics={"path_length_km": path_length, "valid_segment_count": count,
                         "backend": profile.backend, "frequency_ghz": frequency_ghz,
                         "ray_segment_count": rays.get("ray_segment_count"),
                         "atmosphere_top_km": rays.get("atmosphere_top_km")},
        )


    def evaluate_spectrum(self, *, profile: PropagationProfile, context: PropagationContext,
                          frequency_hz, **link_inputs):
        """Vector-frequency P.676 evaluation with one atmospheric ray-provider call."""
        return self(profile=profile, context=context, frequency_hz=frequency_hz, **link_inputs)


def make_pyitu_p676_batch_adapter(ray_provider: Callable[..., Mapping[str, Any]]):
    """Create a profile adapter for ``itu-r-p.676-13-annex-1``.

    This is an integration adapter, not an atmospheric ray tracer. The caller
    remains responsible for supplying physically valid, sampled ray segments.
    """
    return PyITUP676BatchAdapter(ray_provider)


class PropagationContext:
    """Study-scoped propagation adapters and execution precision policy."""

    def __init__(self, profiles: Mapping[str, PropagationProfile],
                 adapters: Mapping[str, Callable[..., Any]], *, precision: str = "auto"):
        if precision not in {"auto", "float32", "float64"}:
            raise StudyPlanError("Propagation precision must be auto, float32 or float64")
        self.profiles = dict(profiles)
        self.precision_requested = precision
        self.precision = None if precision == "auto" else precision
        self.adapters: dict[str, PropagationAdapter] = {}
        for profile_id, profile in self.profiles.items():
            keys = (profile_id, profile.adapter, profile.model)
            function = next((adapters[k] for k in keys if k and k in adapters), None)
            if function is not None:
                self.adapters[profile_id] = PropagationAdapter(profile, function, self)
        self._jax_precision_configured = False
        self._jax_precision_pending = any(p.backend == "jax" for p in self.profiles.values())
        if self.precision is not None:
            self.configure_precision(self.precision)

    def configure_precision(self, precision: str):
        """Resolve/configure one precision after trajectory storage is known."""
        if precision not in {"float32", "float64"}:
            raise StudyPlanError("Resolved propagation precision must be float32 or float64")
        if self.precision is not None and self.precision != precision:
            raise StudyPlanError(
                f"Study propagation precision {self.precision} conflicts with trajectory execution precision {precision}"
            )
        self.precision = precision
        if not self._jax_precision_pending or self._jax_precision_configured:
            return
        try:
            from pyitu.precision import configure_jax_precision, resolve_precision
        except ImportError as exc:
            raise StudyPlanError(
                "A propagation profile requests backend='jax', but pyitu[jax] is unavailable"
            ) from exc
        configure_jax_precision(resolve_precision(precision))
        self._jax_precision_configured = True
        self._jax_precision_pending = False

    def adapter_for(self, profile_id: str) -> PropagationAdapter:
        try:
            return self.adapters[profile_id]
        except KeyError as exc:
            profile = self.profiles[profile_id]
            raise StudyPlanError(
                f"Propagation profile {profile_id!r} ({profile.model}) has no registered adapter. "
                "Register a callable under its profile ID, adapter name or model ID. "
                "For spatial P.676, the adapter must also supply prepared atmospheric ray segments."
            ) from exc

    def manifest(self) -> dict[str, Any]:
        return {
            "precision_requested": self.precision_requested,
            "precision": self.precision,
            "jax_precision_configured": self._jax_precision_configured,
            "jax_precision_pending": self._jax_precision_pending,
            "profiles": {
                key: {
                    "model": p.model, "mode": p.mode, "edition": p.edition,
                    "backend": p.backend, "adapter_available": key in self.adapters,
                    "environmental_data": dict(p.environmental_data),
                    "model_metadata": dict(p.model_metadata),
                } for key, p in self.profiles.items()
            },
        }


@dataclass(frozen=True)
class StudyPlan:
    """Resolved, validated execution plan for one scenario and one study."""
    scenario: Any
    study: Any
    profiles: Mapping[str, PropagationProfile]
    link_profile_assignments: Mapping[str, str]
    propagation_context: PropagationContext
    model_registry_source: str

    @classmethod
    def compile(cls, scenario, study, *, propagation_adapters: Mapping[str, Callable[..., Any]] | None = None,
                model_registry=None, allow_partial_models: bool = False):
        propagation_adapters = dict(propagation_adapters or {})
        raw = dict(study.raw)
        cfg = raw.get("propagation", {}) or {}
        if not isinstance(cfg, dict):
            raise StudyPlanError("study.propagation must be an object")
        profiles_raw = cfg.get("profiles", {}) or {}
        assignments = cfg.get("assignments", {}) or {}
        if not isinstance(profiles_raw, dict) or not isinstance(assignments, dict):
            raise StudyPlanError("propagation.profiles and propagation.assignments must be objects")
        protection_cfg = raw.get("protection", {}) or {}
        statistics_cfg = raw.get("statistics", {}) or {}
        if not isinstance(protection_cfg, dict):
            raise StudyPlanError("study.protection must be an object")
        if not isinstance(statistics_cfg, dict):
            raise StudyPlanError("study.statistics must be an object")
        study_criteria = protection_cfg.get("criteria", raw.get("protection_criteria"))
        if study_criteria is not None and (
            not isinstance(study_criteria, list) or not all(isinstance(x, dict) for x in study_criteria)
        ):
            raise StudyPlanError("study.protection.criteria must be an array of objects")
        percentiles = statistics_cfg.get("percentiles", [50, 95, 99])
        if (not isinstance(percentiles, list) or not percentiles or any(
                isinstance(x, bool) or not isinstance(x, (int, float))
                or not math.isfinite(float(x)) or not 0 <= float(x) <= 100
                for x in percentiles)):
            raise StudyPlanError("study.statistics.percentiles must be a non-empty array in [0, 100]")
        metrics = statistics_cfg.get("metrics", ["I/N"])
        if not isinstance(metrics, list) or not set(metrics).issubset({"I/N", "I/S"}):
            raise StudyPlanError("study.statistics.metrics currently supports only I/N and I/S")

        if model_registry is None:
            try:
                from pyitu.registry import get_model as registry_get_model
                model_registry = registry_get_model
                registry_source = "pyitu.registry"
            except ImportError:
                model_registry = None
                registry_source = "unavailable"
        else:
            registry_source = "injected"

        profiles: dict[str, PropagationProfile] = {}
        for profile_id, item in profiles_raw.items():
            if not isinstance(item, dict):
                raise StudyPlanError(f"propagation.profiles.{profile_id} must be an object")
            model = str(item.get("model", item.get("model_id", ""))).strip()
            if not model:
                raise StudyPlanError(f"propagation.profiles.{profile_id}.model is required")
            mode = str(item.get("mode", "deterministic")).casefold()
            if mode not in {"deterministic", "statistical", "stochastic"}:
                raise StudyPlanError(f"propagation.profiles.{profile_id}.mode is invalid")
            backend = str(item.get("backend", "numpy")).casefold()
            if backend not in {"numpy", "jax"}:
                raise StudyPlanError(f"propagation.profiles.{profile_id}.backend must be numpy or jax")
            metadata = {}
            if model_registry is not None:
                try:
                    model_ref = model_registry(model)
                    metadata = {
                        "id": model_ref.id, "recommendation": model_ref.recommendation,
                        "revision": model_ref.revision, "approval": model_ref.approval,
                        "status": model_ref.status, "scope": model_ref.scope,
                        "limitations": list(model_ref.limitations),
                        "validation": list(model_ref.validation),
                    }
                except (KeyError, LookupError):
                    if model.startswith("itu-r-"):
                        raise StudyPlanError(
                            f"Propagation model {model!r} is not present in the pyitu recommendation registry"
                        )
                requested_edition = item.get("edition")
                registered_edition = metadata.get("revision")
                if (requested_edition is not None and registered_edition is not None
                        and str(requested_edition) != str(registered_edition)):
                    raise StudyPlanError(
                        f"Propagation profile {profile_id!r} requests edition {requested_edition}, "
                        f"but registry model {model!r} is revision {registered_edition}"
                    )
                if metadata.get("status") in {"partial", "legacy"} and not allow_partial_models:
                    raise StudyPlanError(
                        f"Propagation model {model!r} has registry status {metadata['status']!r}; "
                        "set allow_partial_models=True only when the documented coverage is acceptable"
                    )
            if not str(profile_id).strip():
                raise StudyPlanError("Propagation profile IDs must be non-empty")
            parameters = item.get("parameters", {}) or {}
            environmental_data = item.get("environmental_data", cfg.get("environmental_data", {})) or {}
            if not isinstance(parameters, dict):
                raise StudyPlanError(f"propagation.profiles.{profile_id}.parameters must be an object")
            if not isinstance(environmental_data, dict):
                raise StudyPlanError(f"propagation.profiles.{profile_id}.environmental_data must be an object")
            profiles[str(profile_id)] = PropagationProfile(
                id=str(profile_id), model=model, mode=mode,
                edition=None if item.get("edition") is None else str(item["edition"]),
                backend=backend, adapter=None if item.get("adapter") is None else str(item["adapter"]),
                parameters=dict(parameters),
                environmental_data=dict(environmental_data),
                model_metadata=metadata,
            )

        for assignment_key, assigned_profile in assignments.items():
            if str(assigned_profile) not in profiles:
                raise StudyPlanError(
                    f"propagation.assignments.{assignment_key} references unknown profile {assigned_profile!r}"
                )

        link_assignments: dict[str, str] = {}
        links = tuple(scenario.links)
        link_ids = {str(link.get("id", f"link_{i}")): link for i, link in enumerate(links)}
        valid_assignment_targets = set(link_ids) | {
            str(link.get("type", "satellite_to_ground")) for link in links
        }
        unknown_assignment_targets = set(map(str, assignments)) - valid_assignment_targets
        if unknown_assignment_targets:
            raise StudyPlanError(
                f"propagation.assignments contains unknown link IDs/types: {sorted(unknown_assignment_targets)}"
            )
        for link_id, link in link_ids.items():
            profile_id = link.get("propagation_profile")
            if profile_id is None:
                legacy = link.get("propagation_model")
                # Backward compatibility: a propagation_model matching a profile ID
                # is interpreted as a profile reference. Other values are adapter keys.
                if legacy in profiles:
                    profile_id = legacy
            if profile_id is None:
                profile_id = assignments.get(link_id, assignments.get(str(link.get("type", "satellite_to_ground"))))
            if profile_id is not None:
                profile_id = str(profile_id)
                if profile_id not in profiles:
                    raise StudyPlanError(
                        f"Link {link_id!r} references unknown propagation profile {profile_id!r}"
                    )
                link_assignments[link_id] = profile_id

        precision = str(study.execution_precision)
        context = PropagationContext(profiles, propagation_adapters, precision=precision)
        # Fail before trajectory I/O if a configured profile cannot execute.
        for profile_id in sorted(set(link_assignments.values())):
            context.adapter_for(profile_id)
        return cls(scenario, study, profiles, link_assignments, context, registry_source)

    def propagation_models_for_links(self) -> dict[str, Callable[..., Any]]:
        """Return link-ID keyed callables understood by RadioLinkAnalyzer."""
        return {link_id: self.propagation_context.adapter_for(profile_id)
                for link_id, profile_id in self.link_profile_assignments.items()}

    def preflight_report(self) -> dict[str, Any]:
        protection_cfg = self.study.raw.get("protection", {}) or {}
        criteria = protection_cfg.get("criteria", self.study.raw.get("protection_criteria"))
        if criteria is None:
            criteria = getattr(self.scenario, "protection_criteria", ())
        return {
            "scenario": self.scenario.name,
            "study": self.study.name,
            "model_registry": self.model_registry_source,
            "protection_criteria_count": len(criteria),
            "radio_configuration": (self.scenario.configuration_report()
                                    if callable(getattr(self.scenario, "configuration_report", None))
                                    else {}),
            "statistics": dict(self.study.raw.get("statistics", {}) or {}),
            "link_propagation_assignments": dict(self.link_profile_assignments),
            "propagation": self.propagation_context.manifest(),
            "unassigned_links": [
                str(link.get("id", f"link_{i}")) for i, link in enumerate(self.scenario.links)
                if str(link.get("id", f"link_{i}")) not in self.link_profile_assignments
            ],
            "execution_capabilities": {
                "deterministic": True,
                "statistical": False,
                "stochastic": False,
                "unsupported_assigned_modes": sorted({
                    self.profiles[profile_id].mode
                    for profile_id in self.link_profile_assignments.values()
                    if self.profiles[profile_id].mode != "deterministic"
                }),
            },
        }


@dataclass(frozen=True)
class StudyResult:
    """Reproducible wrapper around analysis output and execution provenance."""
    status: str
    analysis: Mapping[str, Any]
    manifest: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "manifest": dict(self.manifest),
                "analysis": dict(self.analysis)}

    def write_json(self, path: str | Path) -> Path:
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, default=_json_default,
                                     allow_nan=False) + "\n", encoding="utf-8")
        return target


def _distribution_version(distribution: str) -> str | None:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return None


def _input_fingerprint(path: Path | None) -> dict[str, Any] | None:
    """Describe an input file without hashing potentially huge trajectory data."""
    if path is None:
        return None
    path = Path(path).expanduser().resolve()
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    record = {"path": str(path), "exists": True, "size_bytes": stat.st_size,
              "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}
    if path.suffix.lower() == ".json":
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        record["sha256"] = digest.hexdigest()
    return record


def _mapping_fingerprint(value: Mapping[str, Any]) -> str:
    """Stable hash for in-memory configuration objects."""
    rendered = json.dumps(value, sort_keys=True, separators=(",", ":"),
                          default=_json_default, allow_nan=False).encode("utf-8")
    return hashlib.sha256(rendered).hexdigest()


def _json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value).__name__}")


class RadioStudyRunner:
    """Compile and execute a radio-link study using the existing streaming engine."""

    def __init__(self, scenario, study, *, propagation_adapters=None,
                 model_registry=None, allow_partial_models=False):
        self.plan = StudyPlan.compile(
            scenario, study, propagation_adapters=propagation_adapters,
            model_registry=model_registry, allow_partial_models=allow_partial_models,
        )

    @classmethod
    def from_json(cls, scenario_source, study_source, *, planet_definition=None,
                  propagation_adapters=None, model_registry=None,
                  allow_partial_models=False):
        from .scenario import AnalysisScenario, StudyRecipe
        scenario = AnalysisScenario.from_json(scenario_source, planet_definition=planet_definition)
        study = StudyRecipe.from_json(study_source, planet_definition=planet_definition)
        return cls(scenario, study, propagation_adapters=propagation_adapters,
                   model_registry=model_registry, allow_partial_models=allow_partial_models)

    def _require_supported_modes(self):
        unsupported = sorted({
            self.plan.profiles[profile_id].mode
            for profile_id in self.plan.link_profile_assignments.values()
            if self.plan.profiles[profile_id].mode != "deterministic"
        })
        if unsupported:
            raise StudyPlanError(
                "The current RadioLinkAnalyzer executes deterministic per-frame attenuation only; "
                f"assigned propagation modes {unsupported} require the statistical/stochastic study operators."
            )

    def preflight_report(self) -> dict[str, Any]:
        from .link_pipeline import RadioLinkAnalyzer
        # Analyzer construction resolves trajectory sidecars, selected particles,
        # station references and link compatibility before any frame is streamed.
        analyzer = RadioLinkAnalyzer(
            self.plan.scenario, self.plan.study,
            propagation_models=self.plan.propagation_models_for_links(),
        )
        self.plan.propagation_context.configure_precision(analyzer.execution_dtype.name)
        return {"study_plan": self.plan.preflight_report(),
                "radio_pipeline": analyzer.preflight_report()}

    def run(self) -> StudyResult:
        self._require_supported_modes()
        from .link_pipeline import RadioLinkAnalyzer
        analyzer = RadioLinkAnalyzer(
            self.plan.scenario, self.plan.study,
            propagation_models=self.plan.propagation_models_for_links(),
        )
        self.plan.propagation_context.configure_precision(analyzer.execution_dtype.name)
        analysis = analyzer.run()
        from satellitic import __version__
        scenario_source = self.plan.scenario.source_path
        study_source = self.plan.study.source_path
        manifest = {
            "schema": "satellitic.execution_manifest",
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "software": {
                "satellitic_version": __version__,
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "dependencies": {
                    name: _distribution_version(distribution)
                    for name, distribution in (("numpy", "numpy"), ("jax", "jax"),
                                               ("pyitu", "pyitu"))
                },
            },
            "scenario_name": self.plan.scenario.name,
            "scenario_source": str(scenario_source) if scenario_source else None,
            "study_name": self.plan.study.name,
            "study_source": str(study_source) if study_source else None,
            "inputs": {
                "scenario": (_input_fingerprint(scenario_source) if scenario_source else {
                    "path": None, "sha256": _mapping_fingerprint(self.plan.scenario.raw)}),
                "study": (_input_fingerprint(study_source) if study_source else {
                    "path": None, "sha256": _mapping_fingerprint(self.plan.study.raw)}),
                "trajectory": _input_fingerprint(self.plan.scenario.trajectory_path),
                "trajectory_metadata": _input_fingerprint(self.plan.scenario.metadata_path),
                "trajectory_ledger": _input_fingerprint(self.plan.scenario.ledger_path),
            },
            "configuration_provenance": dict(
                getattr(self.plan.scenario, "configuration_provenance", {}) or {}),
            "study_plan": self.plan.preflight_report(),
            "propagation_context": self.plan.propagation_context.manifest(),
            "radio_pipeline_preflight": analyzer.preflight_report(),
        }
        return StudyResult(str(analysis.get("status", "complete")), analysis, manifest)

    def run_to_json(self, path: str | Path) -> Path:
        """Execute the study and write its result/provenance JSON."""
        return self.run().write_json(path)


class PyITUP619GasAdapter:
    """Bridge P.619-6 Attachment C gaseous attenuation into study execution.

    ``ray_provider`` supplies one vertical atmospheric profile and geometry
    fields for the current link batch. Required mapping keys are
    ``profile_height_km_amsl``, ``pressure_total_hpa``, ``temperature_k``,
    ``water_vapour_density_g_m3``, ``earth_elevation_deg`` and
    ``space_station_altitude_km``. ``earth_station_altitude_km`` is optional
    (defaults to the geometry's ground_height_m). The P.619 gaseous loss is
    reciprocal, so the adapter uses the Earth-to-space form for either radio
    direction. It does not add free-space loss or other P.619 mechanisms.
    """

    def __init__(self, ray_provider: Callable[..., Mapping[str, Any]]):
        if not callable(ray_provider):
            raise TypeError("ray_provider must be callable")
        self.ray_provider = ray_provider

    def __call__(self, *, profile: PropagationProfile, context: PropagationContext,
                 frequency_hz, **link_inputs):
        import numpy as np
        if profile.model != "itu-r-p.619-6-attachment-c-gases":
            raise StudyPlanError("PyITUP619GasAdapter requires model='itu-r-p.619-6-attachment-c-gases'")
        if profile.edition not in (None, "6"):
            raise StudyPlanError("PyITUP619GasAdapter implements P.619-6 only")
        if profile.mode != "deterministic":
            raise StudyPlanError("P.619 Attachment C adapter is deterministic; statistical variability needs separate models")
        rays = self.ray_provider(profile=profile, context=context, **link_inputs)
        if not isinstance(rays, Mapping):
            raise StudyPlanError("P.619 ray_provider must return a mapping")
        required = ("profile_height_km_amsl", "pressure_total_hpa", "temperature_k",
                    "water_vapour_density_g_m3", "earth_elevation_deg",
                    "space_station_altitude_km")
        missing = [key for key in required if key not in rays]
        if missing:
            raise StudyPlanError(f"P.619 ray_provider omitted required fields: {missing}")
        frequencies = np.asarray(frequency_hz, dtype=np.float64)
        if frequencies.ndim > 1 or frequencies.size == 0 or np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0):
            raise StudyPlanError("P.619 frequency_hz must be a positive scalar or one-dimensional vector")
        elevations = np.asarray(rays["earth_elevation_deg"], dtype=np.float64)
        space_alt = np.asarray(rays["space_station_altitude_km"], dtype=np.float64)
        elevations, space_alt = np.broadcast_arrays(elevations, space_alt)
        if np.any(~np.isfinite(elevations)) or np.any((elevations < 0) | (elevations > 90)):
            raise StudyPlanError("P.619 earth_elevation_deg must be finite and in [0, 90]")
        earth_alt = rays.get("earth_station_altitude_km")
        if earth_alt is None:
            geometry = link_inputs.get("geometry")
            ground_height = getattr(geometry, "ground_height_m", None)
            earth_alt = 0.0 if ground_height is None else float(ground_height) / 1000.0
        earth_alt = np.broadcast_to(np.asarray(earth_alt, dtype=np.float64), elevations.shape)
        if np.any(~np.isfinite(earth_alt)):
            raise StudyPlanError("P.619 earth_station_altitude_km must be finite")
        try:
            from pyitu.p619 import p619_gaseous_attenuation
        except ImportError as exc:
            raise StudyPlanError("P.619 adapter requires pyitu with P.619-6 Attachment C support") from exc
        result_shape = (frequencies.size,) + elevations.shape if frequencies.ndim else elevations.shape
        attenuation = np.empty(result_shape, dtype=np.float64)
        for index in np.ndindex(elevations.shape):
            one = p619_gaseous_attenuation(
                frequencies / 1e9, rays["profile_height_km_amsl"],
                rays["pressure_total_hpa"], rays["temperature_k"],
                rays["water_vapour_density_g_m3"],
                earth_station_altitude_km=float(earth_alt[index]),
                space_station_altitude_km=float(space_alt[index]),
                direction="earth_to_space", earth_elevation_deg=float(elevations[index]))
            if frequencies.ndim:
                attenuation[(slice(None),) + index] = one.result.attenuation_db
            else:
                attenuation[index] = float(one.result.attenuation_db)
        return PropagationOutput(
            attenuation_db=attenuation, model=profile.model, mode=profile.mode,
            edition="6", components_db={"gaseous": attenuation},
            diagnostics={"earth_elevation_deg": elevations,
                         "space_station_altitude_km": space_alt,
                         "earth_station_altitude_km": earth_alt,
                         "frequency_hz": frequencies,
                         "mechanisms_included": ("atmospheric_gases",)},
            status="ok", validity={"p619_attachment_c": "positive Earth elevation only",
                                   "overall_p619_frequency_scope_ghz": (0.1, 100.0),
                                   "attachment_c_frequency_scope_ghz": (1.0, 1000.0)},
            provenance={"recommendation": "ITU-R P.619-6", "attachment": "C",
                        "implementation": "pyitu.p619.p619_gaseous_attenuation"},
            warnings=("Gaseous attenuation only; free-space loss and other P.619 mechanisms are not included.",))

    def evaluate_spectrum(self, *, profile: PropagationProfile, context: PropagationContext,
                          frequency_hz, **link_inputs):
        """Evaluate a frequency vector while sampling the profile only once."""
        return self(profile=profile, context=context, frequency_hz=frequency_hz, **link_inputs)


def make_pyitu_p619_gas_adapter(ray_provider: Callable[..., Mapping[str, Any]]):
    """Create a study adapter for P.619-6 Attachment C gaseous attenuation."""
    return PyITUP619GasAdapter(ray_provider)



class PyITUTerrainDiffractionAdapter:
    """Bridge the pyitu terrain-diffraction v1.0 result contract into studies.

    The provider supplies one path profile per adapter invocation. For
    terrestrial Delta-Bullington it returns profile_distance_km,
    terrain_height_m_amsl, tx_antenna_height_agl_m and
    rx_antenna_height_agl_m. For Earth-space P.526 §4.6 it returns
    terrain_distance_km, terrain_height_m_amsl, ray_height_km_amsl,
    apparent_elevation_deg and slant_path_length_km. Frequencies are supplied
    in Hz by the radio pipeline and converted to GHz here.
    """

    TERRESTRIAL = "itu-r-p.526-16-delta-bullington"
    EARTH_SPACE = "itu-r-p.619-6-p.526-16-slant-path-diffraction"

    def __init__(self, profile_provider: Callable[..., Mapping[str, Any]]):
        if not callable(profile_provider):
            raise TypeError("profile_provider must be callable")
        self.profile_provider = profile_provider

    def __call__(self, *, profile: PropagationProfile, context: PropagationContext,
                 frequency_hz, **link_inputs):
        import numpy as np
        if profile.model not in (self.TERRESTRIAL, self.EARTH_SPACE):
            raise StudyPlanError(f"unsupported terrain diffraction model {profile.model!r}")
        if profile.mode != "deterministic":
            raise StudyPlanError("pyitu terrain diffraction adapter currently supports deterministic profiles only")
        if profile.edition not in (None, "16", "P.619-6/P.526-16"):
            raise StudyPlanError(f"unsupported P.526/P.619 edition {profile.edition!r}")
        fields = self.profile_provider(profile=profile, context=context, **link_inputs)
        if not isinstance(fields, Mapping):
            raise StudyPlanError("terrain profile provider must return a mapping")
        frequencies = np.asarray(frequency_hz, dtype=np.float64)
        if frequencies.ndim > 1 or frequencies.size == 0 or np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0):
            raise StudyPlanError("terrain diffraction frequency_hz must be a positive scalar or 1-D vector")
        try:
            from pyitu.diffraction import p526_delta_bullington_diffraction_loss
            from pyitu.p619 import p619_slant_path_diffraction_loss
        except ImportError as exc:
            raise StudyPlanError("terrain diffraction adapter requires pyitu with the v1.0 terrain contract") from exc

        if profile.model == self.TERRESTRIAL:
            required = ("profile_distance_km", "terrain_height_m_amsl",
                        "tx_antenna_height_agl_m", "rx_antenna_height_agl_m")
            missing = [k for k in required if k not in fields]
            if missing:
                raise StudyPlanError(f"terrestrial terrain provider omitted required fields: {missing}")
            def evaluate(f_ghz):
                return p526_delta_bullington_diffraction_loss(
                    fields["profile_distance_km"], fields["terrain_height_m_amsl"],
                    fields["tx_antenna_height_agl_m"], fields["rx_antenna_height_agl_m"],
                    f_ghz, effective_earth_radius_km=fields.get("effective_earth_radius_km", 8500.0),
                    polarization=fields.get("polarization", "horizontal"),
                    relative_permittivity=fields.get("relative_permittivity", 15.0),
                    conductivity_s_m=fields.get("conductivity_s_m", 0.005))
        else:
            required = ("terrain_distance_km", "terrain_height_m_amsl", "ray_height_km_amsl",
                        "apparent_elevation_deg", "slant_path_length_km")
            missing = [k for k in required if k not in fields]
            if missing:
                raise StudyPlanError(f"Earth-space terrain provider omitted required fields: {missing}")
            allow_negative = bool(profile.parameters.get("allow_negative_elevation", False))
            if float(fields["apparent_elevation_deg"]) < 0 and not allow_negative:
                raise StudyPlanError("negative apparent elevation requires profile.parameters.allow_negative_elevation=true")
            def evaluate(f_ghz):
                return p619_slant_path_diffraction_loss(
                    fields["terrain_distance_km"], fields["terrain_height_m_amsl"],
                    fields["ray_height_km_amsl"], f_ghz, fields["apparent_elevation_deg"],
                    fields["slant_path_length_km"], allow_negative_elevation=allow_negative)

        results = [evaluate(float(f)/1e9) for f in frequencies.reshape(-1)]
        quality = fields.get("data_quality", {})
        if quality:
            if not isinstance(quality, Mapping):
                raise StudyPlanError("terrain profile data_quality must be a mapping")
            from dataclasses import replace
            results = [replace(r, data_quality=dict(quality)) for r in results]
        attenuation = np.asarray([float(np.asarray(r.attenuation_db)) for r in results], dtype=np.float64)
        if frequencies.ndim == 0:
            attenuation = float(attenuation[0])
            selected = results[0]
        else:
            selected = results[0]
        contract = selected.to_dict().get("terrain_diffraction", {})
        diagnostics = dict(selected.diagnostics)
        diagnostics["frequency_results"] = [r.to_dict().get("terrain_diffraction", {}) for r in results]
        components = {k: (float(np.asarray(v)) if frequencies.ndim == 0 else
                           np.asarray([float(np.asarray(r.components_db[k])) for r in results]))
                      for k, v in selected.components_db.items()}
        if frequencies.ndim != 0:
            components = {k: np.asarray([float(np.asarray(r.components_db.get(k, 0.0))) for r in results])
                          for k in selected.components_db}
        return PropagationOutput(
            attenuation_db=attenuation, model=profile.model, mode="deterministic",
            edition=profile.edition or "16", components_db=components,
            diagnostics=diagnostics, status="partial" if any(r.status == "partial" for r in results) else "ok",
            validity={"terrain_diffraction_contract_version": "1.0", "frequency_hz": frequencies},
            provenance={"adapter": "satellitic.PyITUTerrainDiffractionAdapter",
                        "pyitu_models": [r.model for r in results]},
            warnings=tuple(dict.fromkeys(w for r in results for w in r.warnings)),
            terrain_diffraction=contract)

    def evaluate_spectrum(self, *, profile: PropagationProfile, context: PropagationContext,
                          frequency_hz, **link_inputs):
        return self(profile=profile, context=context, frequency_hz=frequency_hz, **link_inputs)


def make_pyitu_terrain_diffraction_adapter(profile_provider: Callable[..., Mapping[str, Any]]):
    """Create the stable v1.0 pyitu terrain-diffraction study adapter."""
    return PyITUTerrainDiffractionAdapter(profile_provider)
