"""Trajectory-driven visibility, service eligibility and co-frequency Nco.

No SGP4/TLE data is used. Planet and satellite state vectors come exclusively
from the same simulation trajectory and are differenced in that common frame.
Ground LON/LAT points are generated in the planet-fixed frame and rotated into
the trajectory's inertial axes using the explicit scenario orientation model.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .scenario import AnalysisScenario, StudyRecipe
from .trajectory import TrajectorySource
from .avoidance import angular_avoidance_keep_mask, combine_eligibility_mask

CATEGORIES = ('visible', 'service_eligible', 'cofreq_direct_eligible',
              'cofreq_possible', 'cofreq_active')

@dataclass(frozen=True)
class VisibilityBatchResult:
    frame_start: int
    time_s: np.ndarray
    elevation_deg: np.ndarray             # (frame, ground, satellite)
    n_visible: np.ndarray                 # (frame, ground)
    n_service_eligible: np.ndarray
    n_cofreq_direct_eligible: np.ndarray
    n_cofreq_possible: np.ndarray
    n_cofreq_active: np.ndarray           # (realization, frame, ground)
    selected_target_index: np.ndarray     # (realization, frame, satellite), -1 if inactive
    avoidance_keep_mask: np.ndarray | None = None  # (frame, ground, satellite)


def _rotate_body_to_inertial(vectors, times, orientation, *, dtype=np.float64):
    """Rodrigues rotation around a fixed inertial spin axis; vectors (G,3)."""
    axis = np.asarray(orientation.spin_axis_inertial, dtype=dtype)
    theta = orientation.prime_meridian_angle_rad + orientation.angular_rate_rad_s * np.asarray(times, dtype=dtype)
    # output (T,G,3); Rodrigues formula supports negative angular rate too.
    v = np.broadcast_to(np.asarray(vectors, dtype=dtype), (len(theta),) + np.shape(vectors))
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    ax = axis[None, None, :]
    cross = np.cross(ax, v)
    dot = np.sum(ax * v, axis=-1, keepdims=True)
    return v*c + cross*s + ax*dot*(1.0-c)


def _ground_body_fixed(scenario, *, dtype=np.float64):
    points = scenario.ground_points
    lon = np.deg2rad(np.asarray([p.longitude_deg for p in points], dtype=dtype))
    lat = np.deg2rad(np.asarray([p.latitude_deg for p in points], dtype=dtype))
    radius = np.asarray(scenario.reference_radius_m, dtype=dtype) + np.asarray(
        [p.height_m for p in points], dtype=dtype
    )
    return np.stack((radius*np.cos(lat)*np.cos(lon),
                     radius*np.cos(lat)*np.sin(lon),
                     radius*np.sin(lat)), axis=-1)


def _elevation_matrix(sat_rel, ground_inertial):
    """Return elevation (T,G,S) using spherical local vertical at each site."""
    # sat_rel: (T,S,3), ground: (T,G,3)
    rho = sat_rel[:, None, :, :] - ground_inertial[:, :, None, :]
    distance = np.linalg.norm(rho, axis=-1)
    if np.any(distance <= 0):
        raise ValueError('Satellite and ground point positions coincide')
    los = rho / distance[..., None]
    normal = ground_inertial / np.linalg.norm(ground_inertial, axis=-1, keepdims=True)
    sin_el = np.sum(los * normal[:, :, None, :], axis=-1)
    return np.rad2deg(np.arcsin(np.clip(sin_el, -1.0, 1.0)))


def _band(station, direction):
    props = station.get(direction)
    if not isinstance(props, dict) or 'frequency_hz' not in props:
        raise ValueError(f'{direction}.frequency_hz is required for co-frequency analysis')
    f = float(props['frequency_hz'])
    bw = float(props.get('bandwidth_hz', 0.0))
    if not np.isfinite(f) or f <= 0 or not np.isfinite(bw) or bw < 0:
        raise ValueError(f'Invalid {direction} frequency/bandwidth')
    return f-bw/2, f+bw/2


def _bands_overlap(a, b, tolerance_hz=0.0):
    return max(a[0], b[0]) <= min(a[1], b[1]) + tolerance_hz


class VisibilityAnalyzer:
    def __init__(self, scenario: AnalysisScenario, study: StudyRecipe):
        self.scenario, self.study = scenario, study
        self.trajectory = TrajectorySource(
            scenario.trajectory_path, scenario.metadata_path, scenario.ledger_path,
            precision=study.execution_precision,
        )
        self.execution_dtype = self.trajectory.execution_dtype
        self.planet_index = self.trajectory.primary_body_index(scenario.primary_body)
        if scenario.selected_satellite_group is not None:
            self.satellite_indices = self.trajectory.resolve_satellite_group(
                scenario.satellite_groups[scenario.selected_satellite_group]
            )
            if scenario.satellite_ids:
                requested = {self.trajectory.particle_index(x) for x in scenario.satellite_ids}
                self.satellite_indices = np.asarray(
                    [i for i in self.satellite_indices if int(i) in requested], dtype=np.int64
                )
        else:
            self.satellite_indices = self.trajectory.selected_satellite_indices(
                scenario.satellite_parent, scenario.satellite_ids)
        if self.satellite_indices.size == 0:
            raise ValueError('Satellite selection resolved to an empty population')
        # Optional radio-link avoidance configuration belongs to the study recipe.
        # It is deliberately separate from geometric visibility/service masks.
        self.avoidance_config = study.raw.get('ngso_gso_avoidance')
        if self.avoidance_config is None:
            radio_link_cfg = study.raw.get('radio_link', {}) or {}
            if not isinstance(radio_link_cfg, dict):
                raise ValueError('study.radio_link must be an object')
            self.avoidance_config = radio_link_cfg.get('ngso_gso_avoidance')
        self.gso_indices = np.empty(0, dtype=np.int64)
        self.avoidance_backends_used = set()
        if self.avoidance_config is not None:
            if not isinstance(self.avoidance_config, dict):
                raise ValueError('study.ngso_gso_avoidance must be an object')
            if self.avoidance_config.get('reference', 'terrestrial_points') != 'terrestrial_points':
                raise ValueError("study.ngso_gso_avoidance.reference must be 'terrestrial_points'")
            angle = self.avoidance_config.get('angle_deg')
            if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not np.isfinite(angle) or not 0.0 < float(angle) <= 180.0:
                raise ValueError('study.ngso_gso_avoidance.angle_deg must be in (0, 180]')
            gso_group = self.avoidance_config.get('gso_group')
            if not isinstance(gso_group, str) or gso_group not in scenario.satellite_groups:
                raise ValueError('study.ngso_gso_avoidance.gso_group must reference a defined satellite_groups entry')
            self.gso_indices = self.trajectory.resolve_satellite_group(scenario.satellite_groups[gso_group])
            candidate_set = set(map(int, self.satellite_indices))
            self.gso_indices = np.asarray([i for i in self.gso_indices if int(i) not in candidate_set], dtype=np.int64)
            if self.gso_indices.size == 0:
                raise ValueError('GSO comparison group is empty after removing candidate-group overlap')
            self.avoidance_angle_deg = float(angle)
            chunk_value = self.avoidance_config.get('candidate_chunk_size', 8192)
            if isinstance(chunk_value, bool) or not isinstance(chunk_value, int) or chunk_value < 1:
                raise ValueError('ngso_gso_avoidance.candidate_chunk_size must be a positive integer')
            self.avoidance_chunk_size = chunk_value
            self.avoidance_backend = str(self.avoidance_config.get('backend', 'auto')).casefold()
            if self.avoidance_backend not in ('auto', 'jax', 'numpy'):
                raise ValueError('ngso_gso_avoidance.backend must be auto, jax or numpy')
            self.gso_group_name = gso_group
        else:
            self.avoidance_angle_deg = None
            self.avoidance_chunk_size = 8192
            self.avoidance_backend = 'disabled'
            self.gso_group_name = None
        self.satellite_names = [self.trajectory.particles[i].get('name')
                                for i in self.satellite_indices]
        read_population = self.satellite_indices if self.gso_indices.size == 0 else np.concatenate((self.satellite_indices, self.gso_indices))
        self._trajectory_read_indices = np.unique(
            np.concatenate(([self.planet_index], read_population))
        ).astype(np.int64)
        self._planet_local_index = int(np.searchsorted(self._trajectory_read_indices, self.planet_index))
        self._satellite_local_indices = np.searchsorted(
            self._trajectory_read_indices, self.satellite_indices
        ).astype(np.int64)
        self._gso_local_indices = (np.searchsorted(self._trajectory_read_indices, self.gso_indices).astype(np.int64)
                                  if self.gso_indices.size else np.empty(0, dtype=np.int64))
        if any(not x for x in self.satellite_names):
            raise ValueError('Ledger particle names are required for satellite assignments')
        self.ground_body = _ground_body_fixed(scenario, dtype=self.execution_dtype)
        self.ground_allowed = np.asarray([p.allowed for p in scenario.ground_points], dtype=bool)
        self.tx_station_ids = []
        self.tx_bands = []
        for sat_name in self.satellite_names:
            tx_ids = scenario.satellite_station_assignments.get(str(sat_name), ())
            if len(tx_ids) != 1:
                raise ValueError(f'{sat_name}: bootstrap requires exactly one assigned TX station')
            self.tx_station_ids.append(tx_ids[0])
            self.tx_bands.append(_band(scenario.stations[tx_ids[0]], 'transmitter'))
        self.rx_bands = []
        for point in scenario.ground_points:
            bands = [_band(scenario.stations[sid], 'receiver') for sid in point.receiver_station_ids]
            self.rx_bands.append(bands)
        if not any(self.rx_bands):
            raise ValueError('At least one ground point must have a receiver station with receiver.frequency_hz')
        self.cofreq = np.zeros((len(scenario.ground_points), len(self.satellite_indices)), dtype=bool)
        tol = float(study.raw.get('cofrequency', {}).get('frequency_tolerance_hz', 0.0))
        for gi, bands in enumerate(self.rx_bands):
            for si, tx_band in enumerate(self.tx_bands):
                self.cofreq[gi, si] = any(_bands_overlap(tx_band, rx, tol) for rx in bands)
        self.rng = np.random.default_rng(study.seed)
        self.max_estimated_quantization_m = 0.0
        self._allowed_targets = []
        for sat_name in self.satellite_names:
            permitted = scenario.satellite_allowed_ground_points.get(str(sat_name))
            if permitted is None:
                mask = self.ground_allowed.copy()
            else:
                allowed = set(permitted)
                mask = np.asarray([p.id in allowed and p.allowed for p in scenario.ground_points])
            self._allowed_targets.append(mask)

    def preflight_report(self):
        """Return resolved trajectory, sidecar and population-selection details."""
        return {
            'scenario': self.scenario.name,
            'trajectory': self.trajectory.sidecar_summary(),
            'satellite_group': self.scenario.selected_satellite_group,
            'selected_satellite_count': int(self.satellite_indices.size),
            'selected_satellite_ids': list(self.satellite_names),
            'terrestrial_point_ids': [p.id for p in self.scenario.ground_points],
            'station_ids': sorted(self.scenario.stations),
            'configuration_sections': {
                'radio_systems': len(self.scenario.radio_systems),
                'antennas': len(self.scenario.antennas),
                'protection_criteria': len(self.scenario.protection_criteria),
                'links': len(self.scenario.links),
                'monte_carlo_variables': len(self.scenario.monte_carlo.get('variables', [])),
            },
            'ngso_gso_avoidance': (None if self.avoidance_config is None else {
                'enabled': True, 'angle_deg': self.avoidance_angle_deg,
                'gso_group': self.gso_group_name, 'gso_satellite_count': int(self.gso_indices.size),
                'backend_requested': self.avoidance_backend,
                'backend_used': sorted(self.avoidance_backends_used),
                'scope': 'radio-link eligibility only; geometric visibility and service eligibility remain unchanged',
            }),
            'execution_note': (
                'Preflight resolves inputs and population membership; full antenna, propagation, '
                'link-budget and protection-criterion operators are not yet executed.'
            ),
        }

    def iter_results(self):
        service_min = self.study.service_elevation_min_deg
        victim_min = self.study.victim_visibility_min_deg
        for batch in self.trajectory.iter_batches(
            self.study.chunk_frames, particle_indices=self._trajectory_read_indices
        ):
            pos = np.asarray(batch.positions_m, dtype=self.execution_dtype)
            relevant = pos
            quantization = self.trajectory.estimate_relative_position_quantization_m(relevant)
            self.max_estimated_quantization_m = max(self.max_estimated_quantization_m, quantization)
            if quantization > self.study.max_position_quantization_m:
                raise ValueError(
                    f"Trajectory position precision is insufficient for relative geometry: "
                    f"estimated quantization {quantization:.3g} m exceeds configured "
                    f"limit {self.study.max_position_quantization_m:.3g} m. "
                    "Use TRJX v3 float64 positions or a coordinate origin that keeps "
                    "absolute position magnitudes sufficiently small."
                )
            planet = pos[:, self._planet_local_index, :]
            sats = pos[:, self._satellite_local_indices, :]
            # Both vectors are from the same TRJ file and same inertial frame.
            sat_rel = sats - planet[:, None, :]
            ground_rot = _rotate_body_to_inertial(
                self.ground_body, batch.time_s, self.scenario.orientation,
                dtype=self.execution_dtype,
            )
            elevation = _elevation_matrix(sat_rel, ground_rot)
            visible = elevation >= victim_min
            service = (elevation >= service_min) & self.ground_allowed[None, :, None]
            avoidance_keep = None
            if self.gso_indices.size:
                gso_rel = pos[:, self._gso_local_indices, :] - planet[:, None, :]
                avoidance_result = angular_avoidance_keep_mask(
                    sat_rel, gso_rel, ground_rot, self.avoidance_angle_deg,
                    candidate_chunk_size=self.avoidance_chunk_size,
                    backend=self.avoidance_backend,
                )
                avoidance_keep = avoidance_result.keep_mask
                self.avoidance_backends_used.add(avoidance_result.backend)
            radio_link_keep = (np.ones_like(visible) if avoidance_keep is None else avoidance_keep)
            # Satellite is a possible active emitter if it can serve at least one
            # allowed ground point, not only the victim point under evaluation.
            can_transmit = np.zeros((len(batch.time_s), len(self.satellite_indices)), dtype=bool)
            for si, target_mask in enumerate(self._allowed_targets):
                if np.any(target_mask):
                    can_transmit[:, si] = np.any(service[:, target_mask, si], axis=1)
            n_visible = visible.sum(axis=2, dtype=np.int32)
            n_service = service.sum(axis=2, dtype=np.int32)
            direct = combine_eligibility_mask(
                visible & service & self.cofreq[None, :, :], radio_link_keep
            )
            n_direct = direct.sum(axis=2, dtype=np.int32)
            possible = combine_eligibility_mask(
                visible & can_transmit[:, None, :] & self.cofreq[None, :, :], radio_link_keep
            )
            n_possible = possible.sum(axis=2, dtype=np.int32)

            active_samples = np.zeros((self.study.realizations, len(batch.time_s),
                                       len(self.scenario.ground_points)), dtype=np.int32)
            selected_targets = np.full((self.study.realizations, len(batch.time_s),
                                        len(self.satellite_indices)), -1, dtype=np.int32)
            for ri in range(self.study.realizations):
                for ti in range(len(batch.time_s)):
                    active = np.zeros(len(self.satellite_indices), dtype=bool)
                    for si, target_mask in enumerate(self._allowed_targets):
                        candidates = np.flatnonzero(service[ti, :, si] & target_mask)
                        if candidates.size:
                            # One eligible serving point is selected uniformly.
                            # Keep its index: later antenna/beam calculations need
                            # the actual serving direction, not merely active=True.
                            selected_targets[ri, ti, si] = int(self.rng.choice(candidates))
                            active[si] = True
                    active_visible_cofreq = combine_eligibility_mask(
                        visible[ti] & self.cofreq & active[None, :], radio_link_keep[ti]
                    )
                    active_samples[ri, ti] = active_visible_cofreq.sum(axis=1, dtype=np.int32)
            yield VisibilityBatchResult(batch.frame_start, batch.time_s, elevation,
                                        n_visible, n_service, n_direct, n_possible,
                                        active_samples, selected_targets, avoidance_keep)

    def run(self):
        ng = len(self.scenario.ground_points)
        ns = len(self.satellite_indices)
        # Exact integer histograms avoid retaining every Monte-Carlo sample.
        hist = {name: np.zeros((ng, ns+1), dtype=np.int64) for name in
                ('n_visible', 'n_service_eligible', 'n_cofreq_direct_eligible',
                 'n_cofreq_possible', 'n_cofreq_active')}
        frames = 0
        for result in self.iter_results():
            frames += len(result.time_s)
            for name in ('n_visible', 'n_service_eligible', 'n_cofreq_direct_eligible', 'n_cofreq_possible'):
                values = getattr(result, name)
                for gi in range(ng):
                    hist[name][gi] += np.bincount(values[:, gi], minlength=ns+1)[:ns+1]
            active = result.n_cofreq_active.reshape(-1, ng)
            for gi in range(ng):
                hist['n_cofreq_active'][gi] += np.bincount(active[:, gi], minlength=ns+1)[:ns+1]
        if frames == 0: raise ValueError('Trajectory contains no frames')
        summary = {}
        for name, h in hist.items():
            n = h.sum(axis=1)
            summary[name] = []
            for gi, point in enumerate(self.scenario.ground_points):
                cdf = np.cumsum(h[gi])
                def discrete_quantile(q):
                    # Inverted-CDF/nearest-rank quantile for integer counts.
                    rank = max(1, int(np.ceil(q * n[gi])))
                    return int(np.searchsorted(cdf, rank, side='left'))
                summary[name].append({
                    'ground_point_id': point.id,
                    'samples': int(n[gi]),
                    'mean': float(np.average(np.arange(ns+1), weights=h[gi])),
                    'p05': discrete_quantile(0.05),
                    'p50': discrete_quantile(0.50),
                    'p95': discrete_quantile(0.95),
                    'max': int(np.max(np.flatnonzero(h[gi]))) if np.any(h[gi]) else 0,
                    'quantile_method': 'inverted_cdf',
                })
        return {
            'status': 'visibility_analysis_complete',
            'scenario': self.scenario.name,
            'study': self.study.name,
            'trajectory': str(self.trajectory.path),
            'trajectory_storage_precision': self.trajectory.position_dtype.name,
            'execution_precision': self.trajectory.execution_precision,
            'frames': frames,
            'satellite_count': ns,
            'satellite_group': self.scenario.selected_satellite_group,
            'ngso_gso_avoidance': (None if self.avoidance_config is None else {
                'enabled': True, 'angle_deg': self.avoidance_angle_deg,
                'gso_group': self.gso_group_name, 'gso_satellite_count': int(self.gso_indices.size),
                'requested_backend': self.avoidance_backend,
                'backend_used': sorted(self.avoidance_backends_used),
                'scope': 'co-frequency radio-link eligibility; visibility and service counts are not filtered',
            }),
            'satellite_ids': list(self.satellite_names),
            'ground_point_count': ng,
            'service_elevation_min_deg': self.study.service_elevation_min_deg,
            'victim_visibility_min_deg': self.study.victim_visibility_min_deg,
            'realizations': self.study.realizations,
            'estimated_relative_position_quantization_m': self.max_estimated_quantization_m,
            'sampling': 'uniform among currently eligible allowed ground points; selected target indices are exposed by iter_results',
            'statistics': summary,
            'definitions': {
                'n_visible': 'satellites above victim_visibility_min_deg from this ground point',
                'n_service_eligible': 'satellites with elevation >= service_elevation_min_deg to this ground point',
                'n_cofreq_direct_eligible': 'visible, co-frequency satellites also eligible to serve this ground point',
                'n_cofreq_possible': 'visible, co-frequency satellites that can serve at least one allowed ground point',
                'n_cofreq_active': 'visible, co-frequency satellites that selected one eligible ground point to serve',
            },
        }

@dataclass(frozen=True)
class BaselineBatchResult:
    """Deterministic geometry-only baseline counts for one trajectory batch."""
    frame_start: int
    time_s: np.ndarray
    elevation_deg: np.ndarray
    nco: np.ndarray
    nvis: np.ndarray
    avoidance_keep_mask: np.ndarray | None = None  # (frame, ground, selected satellite)


def _ngso_gso_avoidance_keep_mask(candidate_rel, gso_rel, ground_inertial,
                                  angle_deg, *, candidate_chunk_size=8192,
                                  backend="auto"):
    """Backward-compatible wrapper around the reusable radio avoidance operator."""
    return angular_avoidance_keep_mask(
        candidate_rel, gso_rel, ground_inertial, angle_deg,
        candidate_chunk_size=candidate_chunk_size, backend=backend,
    ).keep_mask


class BaselineAnalyzer:
    """Geometry-only NCO/NVIS baseline; no radio configuration is required.

    NCO counts selected satellites meeting the minimum service elevation at a
    terrestrial point. NVIS counts selected satellites meeting the visibility
    elevation. Neither count applies frequency, antenna, propagation or
    interference filtering.
    """

    _PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)

    def __init__(self, scenario: AnalysisScenario, *, chunk_frames=None,
                 precision="auto", minimum_elevation_deg=None,
                 visibility_elevation_deg=None, max_position_quantization_m=1.0):
        self.scenario = scenario
        cfg = scenario.raw.get("baseline", {}) or {}
        if not isinstance(cfg, dict):
            raise ValueError("baseline must be a JSON object")
        self.minimum_elevation_deg = float(
            cfg.get("minimum_elevation_deg", 0.0)
            if minimum_elevation_deg is None else minimum_elevation_deg
        )
        self.visibility_elevation_deg = float(
            cfg.get("visibility_elevation_deg", self.minimum_elevation_deg)
            if visibility_elevation_deg is None else visibility_elevation_deg
        )
        for name, value in (("minimum_elevation_deg", self.minimum_elevation_deg),
                            ("visibility_elevation_deg", self.visibility_elevation_deg)):
            if not np.isfinite(value) or not -90.0 <= value <= 90.0:
                raise ValueError(f"baseline.{name} must be finite and in [-90, 90] degrees")
        execution = scenario.raw.get("execution", {}) or {}
        self.chunk_frames = int(chunk_frames or execution.get("chunk_frames", 128))
        if self.chunk_frames < 1:
            raise ValueError("chunk_frames must be positive")
        if precision not in ("auto", "float32", "float64"):
            raise ValueError("precision must be auto, float32 or float64")
        self.max_position_quantization_m = float(max_position_quantization_m)
        if not np.isfinite(self.max_position_quantization_m) or self.max_position_quantization_m <= 0:
            raise ValueError("max_position_quantization_m must be positive and finite")
        self.trajectory = TrajectorySource(
            scenario.trajectory_path, scenario.metadata_path, scenario.ledger_path,
            precision=precision,
        )
        self.execution_dtype = self.trajectory.execution_dtype
        self.planet_index = self.trajectory.primary_body_index(scenario.primary_body)
        if scenario.selected_satellite_group is not None:
            indices = self.trajectory.resolve_satellite_group(
                scenario.satellite_groups[scenario.selected_satellite_group]
            )
            if scenario.satellite_ids:
                requested = {self.trajectory.particle_index(x) for x in scenario.satellite_ids}
                indices = np.asarray([i for i in indices if int(i) in requested], dtype=np.int64)
            self.satellite_indices = indices
        else:
            self.satellite_indices = self.trajectory.selected_satellite_indices(
                scenario.satellite_parent, scenario.satellite_ids
            )
        if self.satellite_indices.size == 0:
            raise ValueError("Baseline satellite selection resolved to an empty population")
        if not scenario.ground_points:
            raise ValueError("Baseline analysis requires at least one terrestrial point")
        self.avoidance_config = cfg.get("ngso_gso_avoidance")
        self.gso_indices = np.empty(0, dtype=np.int64)
        if self.avoidance_config is not None:
            if not isinstance(self.avoidance_config, dict):
                raise ValueError("baseline.ngso_gso_avoidance must be an object")
            angle = self.avoidance_config.get("angle_deg")
            if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not np.isfinite(angle) or not 0.0 < float(angle) <= 180.0:
                raise ValueError("baseline.ngso_gso_avoidance.angle_deg must be in (0, 180]")
            if self.avoidance_config.get("reference", "terrestrial_points") != "terrestrial_points":
                raise ValueError("NGSO-GSO avoidance reference currently supports 'terrestrial_points'")
            gso_group = self.avoidance_config.get("gso_group")
            if not isinstance(gso_group, str) or gso_group not in scenario.satellite_groups:
                raise ValueError("baseline.ngso_gso_avoidance.gso_group must reference a defined satellite_groups entry")
            self.gso_indices = self.trajectory.resolve_satellite_group(scenario.satellite_groups[gso_group])
            self.gso_indices = np.asarray([i for i in self.gso_indices if i not in set(self.satellite_indices.tolist())], dtype=np.int64)
            if self.gso_indices.size == 0:
                raise ValueError("GSO satellite group is empty after removing overlap with the NGSO candidate group")
            self.avoidance_angle_deg = float(angle)
            chunk_value = self.avoidance_config.get("candidate_chunk_size", 8192)
            if isinstance(chunk_value, bool) or not isinstance(chunk_value, int) or chunk_value < 1:
                raise ValueError("ngso_gso_avoidance.candidate_chunk_size must be a positive integer")
            self.avoidance_chunk_size = chunk_value
            self.avoidance_backend = str(self.avoidance_config.get("backend", "auto")).casefold()
            if self.avoidance_backend not in ("auto", "jax", "numpy"):
                raise ValueError("ngso_gso_avoidance.backend must be 'auto', 'jax' or 'numpy'")
            self.gso_group_name = gso_group
        else:
            self.avoidance_angle_deg = None
            self.avoidance_chunk_size = 8192
            self.avoidance_backend = "disabled"
            self.gso_group_name = None
        selected_for_read = self.satellite_indices
        if self.gso_indices.size:
            selected_for_read = np.concatenate((selected_for_read, self.gso_indices))
        self._trajectory_read_indices = np.unique(
            np.concatenate(([self.planet_index], selected_for_read))
        ).astype(np.int64)
        self._planet_local_index = int(np.searchsorted(self._trajectory_read_indices, self.planet_index))
        self._satellite_local_indices = np.searchsorted(
            self._trajectory_read_indices, self.satellite_indices
        ).astype(np.int64)
        self._gso_local_indices = np.searchsorted(
            self._trajectory_read_indices, self.gso_indices
        ).astype(np.int64) if self.gso_indices.size else np.empty(0, dtype=np.int64)
        self.ground_body = _ground_body_fixed(scenario, dtype=self.execution_dtype)
        self.max_estimated_quantization_m = 0.0
        self.avoidance_backends_used = set()

    def iter_results(self):
        for batch in self.trajectory.iter_batches(
            self.chunk_frames, particle_indices=self._trajectory_read_indices
        ):
            pos = np.asarray(batch.positions_m, dtype=self.execution_dtype)
            relevant = pos
            quantization = self.trajectory.estimate_relative_position_quantization_m(relevant)
            self.max_estimated_quantization_m = max(self.max_estimated_quantization_m, quantization)
            if quantization > self.max_position_quantization_m:
                raise ValueError(
                    "Trajectory position precision is insufficient for relative geometry: "
                    f"estimated quantization {quantization:.3g} m exceeds configured "
                    f"limit {self.max_position_quantization_m:.3g} m. "
                    "Use TRJX v3 float64 positions or a coordinate origin that keeps "
                    "absolute position magnitudes sufficiently small."
                )
            planet_pos = pos[:, self._planet_local_index, :]
            sat_rel = pos[:, self._satellite_local_indices, :] - planet_pos[:, None, :]
            ground_rot = _rotate_body_to_inertial(
                self.ground_body, batch.time_s, self.scenario.orientation,
                dtype=self.execution_dtype,
            )
            elevation = _elevation_matrix(sat_rel, ground_rot)
            keep_mask = None
            if self.gso_indices.size:
                gso_rel = pos[:, self._gso_local_indices, :] - planet_pos[:, None, :]
                avoidance_result = angular_avoidance_keep_mask(
                    sat_rel, gso_rel, ground_rot, self.avoidance_angle_deg,
                    candidate_chunk_size=self.avoidance_chunk_size,
                    backend=self.avoidance_backend,
                )
                keep_mask = avoidance_result.keep_mask
                self.avoidance_backends_used.add(avoidance_result.backend)
            else:
                keep_mask = np.ones(elevation.shape, dtype=bool)
            nco = np.sum((elevation >= self.minimum_elevation_deg) & keep_mask, axis=2, dtype=np.int32)
            nvis = np.sum((elevation >= self.visibility_elevation_deg) & keep_mask, axis=2, dtype=np.int32)
            yield BaselineBatchResult(batch.frame_start, batch.time_s, elevation, nco, nvis, keep_mask)

    @classmethod
    def _summarize_histogram(cls, hist, point, sample_count):
        cdf = np.cumsum(hist)
        def quantile(percent):
            rank = max(1, int(np.ceil((percent / 100.0) * sample_count)))
            return int(np.searchsorted(cdf, rank, side="left"))
        return {
            "terrestrial_point_id": point.id,
            "samples": int(sample_count),
            "mean": float(np.average(np.arange(hist.size), weights=hist)),
            "maximum": int(np.max(np.flatnonzero(hist))) if np.any(hist) else 0,
            "percentiles": {f"p{p:02d}": quantile(p) for p in cls._PERCENTILES},
        }

    def run(self):
        ng, ns = len(self.scenario.ground_points), len(self.satellite_indices)
        hist_nco = np.zeros((ng, ns + 1), dtype=np.int64)
        hist_nvis = np.zeros((ng, ns + 1), dtype=np.int64)
        hist_avoided = np.zeros((ng, ns + 1), dtype=np.int64) if self.avoidance_config is not None else None
        frames = 0
        for batch in self.iter_results():
            frames += len(batch.time_s)
            for gi in range(ng):
                hist_nco[gi] += np.bincount(batch.nco[:, gi], minlength=ns + 1)
                hist_nvis[gi] += np.bincount(batch.nvis[:, gi], minlength=ns + 1)
                if hist_avoided is not None and batch.avoidance_keep_mask is not None:
                    excluded = ns - np.sum(batch.avoidance_keep_mask[:, gi, :], axis=1, dtype=np.int32)
                    hist_avoided[gi] += np.bincount(excluded, minlength=ns + 1)
        if frames == 0:
            raise ValueError("Trajectory contains no frames")
        return {
            "analysis": "geometric_baseline",
            "scenario": self.scenario.name,
            "frames": frames,
            "duration_s": float((frames - 1) * self.trajectory.dt_frame),
            "trajectory_storage_precision": self.trajectory.position_dtype.name,
            "execution_precision": self.trajectory.execution_precision,
            "estimated_relative_position_quantization_m": self.max_estimated_quantization_m,
            "satellite_group": self.scenario.selected_satellite_group,
            "satellite_count": ns,
            "satellite_count_before_avoidance": ns,
            "ngso_gso_avoidance": (None if self.avoidance_config is None else {
                "enabled": True,
                "angle_deg": self.avoidance_angle_deg,
                "reference": "terrestrial_points",
                "gso_group": self.gso_group_name,
                "gso_satellite_count": int(self.gso_indices.size),
                "evaluation": "per terrestrial point and trajectory frame; candidates inside the angular cap are excluded",
                "candidate_chunk_size": self.avoidance_chunk_size,
                "requested_backend": self.avoidance_backend,
                "backend_used": sorted(self.avoidance_backends_used),
            }),
            "terrestrial_point_count": ng,
            "elevation_thresholds_deg": {
                "minimum_service_elevation": self.minimum_elevation_deg,
                "visibility_elevation": self.visibility_elevation_deg,
            },
            "definitions": {
                "nco": "Number of selected satellites meeting minimum_service_elevation; no frequency or radio filtering.",
                "nvis": "Number of selected satellites meeting visibility_elevation; geometric visibility only, after any configured NGSO-GSO avoidance filter.",
                "ngso_gso_avoidance": "Optional apparent angular-separation exclusion evaluated from each terrestrial point to every selected NGSO/GSO pair.",
                "percentiles": "Exact discrete inverted-CDF percentiles over trajectory frames, independently for each terrestrial point.",
            },
            "statistics": {
                "nco": [self._summarize_histogram(hist_nco[i], point, frames)
                        for i, point in enumerate(self.scenario.ground_points)],
                "nvis": [self._summarize_histogram(hist_nvis[i], point, frames)
                         for i, point in enumerate(self.scenario.ground_points)],
                "ngso_excluded_by_avoidance": (None if hist_avoided is None else [
                    self._summarize_histogram(hist_avoided[i], point, frames)
                    for i, point in enumerate(self.scenario.ground_points)
                ]),
            },
        }
