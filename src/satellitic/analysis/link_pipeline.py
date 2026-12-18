"""Scenario-driven satellite-to-ground radio-link construction and evaluation.

The first production slice deliberately handles satellite-to-ground links. It
uses the same resolved global TRJ indices and eligibility stages as visibility
analysis, then adds antenna, spectrum, propagation, link-budget and protection
operators. Atmospheric propagation is injected as a callable; no missing
atmospheric data are silently replaced with zero attenuation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Any
import tempfile
from pathlib import Path
from time import perf_counter
import numpy as np

from .trajectory import TrajectorySource
from .frames import TrajectoryFrameAdapter, FrameAdapterError
from .visibility import _ground_body_fixed, _rotate_body_to_inertial
from .radio import (RadioError, antenna_gain_dbi,
                    spectral_coupling_bins, free_space_path_loss_db,
                    thermal_noise_dbw, aggregate_interference_dbw,
                    interference_ratios, db_to_linear, linear_to_db,
                    inertial_to_body_fixed, enu_basis)
from .avoidance import angular_avoidance_keep_mask
from .study import LinkGeometryBatch
from .statistics import TemporalStatisticsOperator, TemporalStatisticsError
from .protection import (resolve_acm_diagnostic, evaluate_acm_is_diagnostic,
                         ProtectionConfigurationError)
from .pfd_mask import ElevationPFDMask, PFDMaskError
from .pointing_sweep import sweep_receiver_pointing, PointingSweepError


@dataclass(frozen=True)
class RadioLinkBatchResult:
    frame_start: int
    time_s: np.ndarray
    satellite_indices: np.ndarray       # global TRJ indices, candidate axis order
    link_ids: tuple[str, ...]
    visible_mask: np.ndarray            # (T,G,S)
    service_mask: np.ndarray            # (T,G,S)
    avoidance_mask: np.ndarray          # (T,G,S)
    radio_eligible_mask: np.ndarray     # union of wanted/interference eligibility (T,G,S)
    wanted_eligible_mask: np.ndarray    # (T,G,S), service-constrained wanted links
    interference_eligible_mask: np.ndarray  # (T,G,S), victim-visible active transmitters
    received_power_dbw: np.ndarray      # (T,G,S), NaN where not eligible
    interference_dbw: np.ndarray       # (T,G), aggregated across interference-role links
    wanted_signal_dbw: np.ndarray      # (T,G), aggregated wanted signal, -inf if absent
    noise_dbw: np.ndarray               # (G,)
    in_db: np.ndarray                   # (T,G)
    is_db: np.ndarray | None            # (T,G), when wanted signal configured
    diagnostics: dict[str, Any]
    pointing_sweep: dict[str, Any] | None = None


class RadioLinkError(ValueError):
    """Invalid link definition or unsupported physical configuration."""


def _pattern(station: dict, scenario=None) -> dict:
    ant = station.get('antenna') or {}
    if isinstance(ant, str):
        if scenario is None or ant not in scenario.antennas:
            raise RadioLinkError(f'Unknown antenna reference {ant!r}')
        definition = scenario.antennas[ant]
        return definition.get('pattern', definition)
    if 'antenna_id' in ant:
        antenna_id = str(ant['antenna_id'])
        if scenario is None or antenna_id not in scenario.antennas:
            raise RadioLinkError(f'Unknown antenna_id {antenna_id!r}')
        definition = scenario.antennas[antenna_id]
        return definition.get('pattern', definition)
    if 'model' in ant:
        raise RadioLinkError(
            f"ITU antenna model {ant['model']!r} is declared but no pyitu antenna adapter "
            "is registered in this RadioLinkAnalyzer version; refusing isotropic fallback"
        )
    if ant.get('type') not in (None, 'isotropic', 'constant', 'grid') and ant:
        raise RadioLinkError(f"Unsupported antenna pattern type {ant.get('type')!r}")
    return ant.get('pattern', ant if ant.get('type') in {'isotropic', 'constant', 'grid'} else {'type': 'isotropic'})


def _boresight_relative_enu_angles(azimuth_deg, elevation_deg, pointing):
    """Return LOS angles in a fixed local-ENU antenna frame.

    ``pointing`` must be a fixed local_enu azimuth/elevation. The local
    antenna x-axis is the direction of increasing azimuth at boresight; y is
    the corresponding upward tangent; z is the boresight. This defines roll
    explicitly and keeps pattern boresight at (az=0, el=0).
    """
    if not isinstance(pointing, dict) or pointing.get('type', 'fixed') != 'fixed':
        raise RadioLinkError('Only fixed antenna pointing is currently integrated; use type=fixed')
    if pointing.get('frame') != 'local_enu':
        raise RadioLinkError("Fixed receive pointing currently requires frame='local_enu'")
    if 'azimuth_deg' not in pointing or 'elevation_deg' not in pointing:
        raise RadioLinkError('Fixed receive pointing requires azimuth_deg and elevation_deg to define boresight and roll')
    az0 = np.deg2rad(float(pointing['azimuth_deg']))
    el0 = np.deg2rad(float(pointing['elevation_deg']))
    if not np.isfinite(az0) or not np.isfinite(el0) or not -90.0 <= np.rad2deg(el0) <= 90.0:
        raise RadioLinkError('Fixed receive pointing angles must be finite and elevation in [-90, 90]')
    az, el = np.broadcast_arrays(np.deg2rad(np.asarray(azimuth_deg, dtype=np.float64)),
                                 np.deg2rad(np.asarray(elevation_deg, dtype=np.float64)))
    los = np.stack((np.cos(el)*np.sin(az), np.cos(el)*np.cos(az), np.sin(el)), axis=-1)
    bore = np.asarray([np.cos(el0)*np.sin(az0), np.cos(el0)*np.cos(az0), np.sin(el0)])
    right = np.asarray([np.cos(az0), -np.sin(az0), 0.0])
    up = np.cross(right, bore)
    up /= max(float(np.linalg.norm(up)), 1e-30)
    x = np.sum(los*right, axis=-1)
    y = np.sum(los*up, axis=-1)
    z = np.sum(los*bore, axis=-1)
    rel_az = np.rad2deg(np.arctan2(x, z))
    rel_el = np.rad2deg(np.arctan2(y, np.sqrt(x*x + z*z)))
    return rel_az, rel_el


def _local_satellite_angles(direction, position, velocity=None):
    """Az/el in a satellite nadir frame: +Z nadir, +X along-track."""
    radial = np.asarray(position, dtype=np.float64)
    radial /= np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-30)
    z = -radial
    if velocity is not None:
        x = np.asarray(velocity, dtype=np.float64) - np.sum(velocity*z, axis=-1, keepdims=True)*z
    else:
        ref = np.broadcast_to(np.array([0.0, 0.0, 1.0]), z.shape)
        x = np.cross(ref, z)
        bad = np.linalg.norm(x, axis=-1) < 1e-10
        if np.any(bad):
            ref2 = np.broadcast_to(np.array([0.0, 1.0, 0.0]), z.shape)
            x = np.where(bad[..., None], np.cross(ref2, z), x)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)
    y = np.cross(z, x)
    u = np.asarray(direction, dtype=np.float64)
    ux = np.sum(u*x, axis=-1); uy = np.sum(u*y, axis=-1); uz = np.sum(u*z, axis=-1)
    return np.mod(np.rad2deg(np.arctan2(uy, ux)), 360.0), np.rad2deg(np.arcsin(np.clip(uz, -1, 1)))


class RadioLinkAnalyzer:
    """Build and evaluate configured satellite-to-ground radio links.

    Link schema (one or more entries in ``scenario.links``)::

      {"id":"ngso_to_rx", "type":"satellite_to_ground",
       "role":"interference", "satellite_group":"ngso_candidates",
       "transmitter_station_id":"NGSO_TX", "receiver_station_id":"FS_RX",
       "ground_point_ids":["site_1"], "service_elevation_min_deg":10,
       "spectral_quadrature_order":3}

    Transmitter station requires ``transmitter.frequency_hz``, bandwidth and
    ``power_dbw`` (or ``eirp_dbw``); receiver requires receiver frequency and
    bandwidth. Antenna patterns may be inline under ``antenna.pattern``.
    Propagation callables are supplied by name through ``propagation_models``.
    """
    def __init__(self, scenario, study, *, propagation_models: dict[str, Callable] | None = None):
        self.scenario, self.study = scenario, study
        self.propagation_models = propagation_models or {}
        performance_cfg = study.raw.get('performance', {}) or {}
        if not isinstance(performance_cfg, dict):
            raise RadioLinkError('study.performance must be an object')
        self.performance_profiling = bool(performance_cfg.get('profiling', False))
        self.geometry_ground_chunk_size = performance_cfg.get('geometry_ground_chunk_size', 1)
        if (isinstance(self.geometry_ground_chunk_size, bool) or
                not isinstance(self.geometry_ground_chunk_size, int) or self.geometry_ground_chunk_size < 1):
            raise RadioLinkError('study.performance.geometry_ground_chunk_size must be a positive integer')
        self._profile_totals = {}
        self._profile_calls = {}
        self._profile_shapes = {}
        self.trajectory = TrajectorySource(scenario.trajectory_path, scenario.metadata_path,
                                           scenario.ledger_path, precision=study.execution_precision)
        try:
            self.frame_adapter = TrajectoryFrameAdapter(self.trajectory)
            self.frame_adapter.assert_radio_link_compatible()
        except FrameAdapterError as exc:
            raise RadioLinkError(f"Trajectory frame/unit validation failed: {exc}") from exc
        self.execution_dtype = self.trajectory.execution_dtype
        self.planet_index = self.trajectory.primary_body_index(scenario.primary_body)
        self.links = tuple(scenario.links)
        protection_cfg = study.raw.get('protection', {}) or {}
        if not isinstance(protection_cfg, dict):
            raise RadioLinkError('study.protection must be an object')
        study_criteria = protection_cfg.get('criteria', study.raw.get('protection_criteria'))
        self.protection_criteria = tuple(
            scenario.protection_criteria if study_criteria is None else study_criteria
        )
        mask_cfg = protection_cfg.get('pfd_mask')
        try:
            self.pfd_mask = None if mask_cfg is None else ElevationPFDMask.from_config(mask_cfg)
        except PFDMaskError as exc:
            raise RadioLinkError(f'Invalid study.protection.pfd_mask: {exc}') from exc
        self.mask_assessment_status = ('skipped_user_mask_supplied' if self.pfd_mask is not None
                                       else 'no_user_mask_supplied')
        if not all(isinstance(item, dict) for item in self.protection_criteria):
            raise RadioLinkError('study.protection.criteria must be an array of objects')
        statistics_cfg = study.raw.get('statistics', {}) or {}
        if not isinstance(statistics_cfg, dict):
            raise RadioLinkError('study.statistics must be an object')
        self.statistics_percentiles = tuple(statistics_cfg.get('percentiles', (50, 95, 99)))
        self.statistics_max_gap_s = statistics_cfg.get('max_gap_s')
        self.statistics_gap_factor = statistics_cfg.get('gap_factor', 3.0)
        self.statistics_require_complete_coverage = statistics_cfg.get('require_complete_coverage', True)
        if not isinstance(self.statistics_require_complete_coverage, bool):
            raise RadioLinkError('study.statistics.require_complete_coverage must be boolean')
        try:
            self.statistics_operator = TemporalStatisticsOperator(
                self.statistics_percentiles, max_gap_s=self.statistics_max_gap_s,
                gap_factor=self.statistics_gap_factor)
        except TemporalStatisticsError as exc:
            raise RadioLinkError(f'Invalid study.statistics temporal configuration: {exc}') from exc
        if (not self.statistics_percentiles or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or not 0 <= x <= 100
                for x in self.statistics_percentiles)):
            raise RadioLinkError('study.statistics.percentiles must contain values in [0, 100]')
        metrics = statistics_cfg.get('metrics', ('I/N',))
        if not isinstance(metrics, (list, tuple)) or not set(metrics).issubset({'I/N', 'I/S'}):
            raise RadioLinkError("study.statistics.metrics currently supports only 'I/N' and 'I/S'")
        self.statistics_metrics = tuple(metrics)
        if not self.links:
            raise RadioLinkError('scenario.links must contain at least one satellite-to-ground link definition')
        link_ids = [str(x.get('id', f'link_{i}')) for i,x in enumerate(self.links)]
        if len(set(link_ids)) != len(link_ids):
            raise RadioLinkError('scenario.links IDs must be unique')
        self._resolved = []
        read = {self.planet_index}
        self._all_sat_indices = []
        for li, link in enumerate(self.links):
            if link.get('type', 'satellite_to_ground') != 'satellite_to_ground':
                raise RadioLinkError(f'links[{li}]: only type=satellite_to_ground is supported in this pipeline slice')
            role = str(link.get('role', 'interference')).casefold()
            if role not in ('interference', 'wanted'):
                raise RadioLinkError(f'links[{li}]: role must be interference or wanted')
            group = link.get('transmitter_group_id', link.get('satellite_group', scenario.selected_satellite_group))
            if group:
                if group in scenario.station_groups:
                    group_def = scenario.station_groups[group]
                    if group_def.get('type') != 'satellite':
                        raise RadioLinkError(f'links[{li}]: transmitter group {group!r} is not a satellite group')
                    selector = {'selection': group_def.get('selection', {})}
                elif group in scenario.satellite_groups:
                    selector = scenario.satellite_groups[group]
                else:
                    raise RadioLinkError(f'links[{li}]: unknown satellite/transmitter group {group!r}')
                indices = self.trajectory.resolve_satellite_group(selector)
            else:
                indices = self.trajectory.selected_satellite_indices(scenario.primary_body, scenario.satellite_ids)
            if indices.size == 0:
                raise RadioLinkError(f'links[{li}]: satellite group resolved to an empty population')
            tx_system_id = link.get('transmitter_radio_system_id')
            rx_system_id = link.get('receiver_radio_system_id')
            if tx_system_id is not None:
                system = scenario.radio_systems.get(str(tx_system_id))
                if not isinstance(system, dict) or system.get('role') != 'transmitter':
                    raise RadioLinkError(f'links[{li}]: unknown or non-transmitter radio system {tx_system_id!r}')
                txid = str(system.get('station_id', ''))
                system_group = system.get('station_group_id', system.get('group_id'))
                if system_group is not None:
                    if group is None or str(group) != str(system_group):
                        raise RadioLinkError(f'links[{li}]: transmitter radio system {tx_system_id!r} belongs to group {system_group!r}; set transmitter_group_id accordingly')
                    # Group-level radio configuration applies to every member;
                    # no per-particle radio_systems list is required.
                else:
                    # A standalone radio system is attached to one physical
                    # satellite via station_id; legacy per-satellite declarations
                    # continue to use the radio_systems membership list.
                    physical_station_ids = system.get('satellite_ids', system.get('satellite_id'))
                    if physical_station_ids is not None:
                        if isinstance(physical_station_ids, str):
                            physical_station_ids = [physical_station_ids]
                        physical_station_ids = set(map(str, physical_station_ids))
                        indices = np.asarray([i for i in indices
                            if str(self.trajectory.particles[int(i)].get('name', self.trajectory.particles[int(i)].get('id', ''))) in physical_station_ids], dtype=np.int64)
                    else:
                        indices = np.asarray([i for i in indices
                            if str(tx_system_id) in scenario.satellite_configs.get(
                                str(self.trajectory.particles[int(i)].get('name', self.trajectory.particles[int(i)].get('id', ''))), {}).get('radio_systems', [])], dtype=np.int64)
                    if indices.size == 0:
                        raise RadioLinkError(f'links[{li}]: no selected satellites are assigned to radio system {tx_system_id!r}')
            else:
                txid = str(link.get('transmitter_station_id', ''))
            if rx_system_id is not None:
                system = scenario.radio_systems.get(str(rx_system_id))
                if not isinstance(system, dict) or system.get('role') != 'receiver':
                    raise RadioLinkError(f'links[{li}]: unknown or non-receiver radio system {rx_system_id!r}')
                rxid = str(system.get('station_id', ''))
                system_group = system.get('station_group_id', system.get('group_id'))
                if system_group is not None and link.get('receiver_group_id') is not None and str(link['receiver_group_id']) != str(system_group):
                    raise RadioLinkError(f'links[{li}]: receiver radio system {rx_system_id!r} belongs to group {system_group!r}; receiver_group_id does not match')
            else:
                rxid = str(link.get('receiver_station_id', ''))
            if txid not in scenario.stations or rxid not in scenario.stations:
                raise RadioLinkError(f'links[{li}]: transmitter and receiver station references must resolve')
            tx = scenario.stations[txid].get('transmitter')
            rx = scenario.stations[rxid].get('receiver')
            if not isinstance(tx, dict) or not isinstance(rx, dict):
                raise RadioLinkError(f'links[{li}]: station transmitter and receiver definitions are required')
            for label, props in (('transmitter', tx), ('receiver', rx)):
                if float(props.get('frequency_hz', 0)) <= 0 or float(props.get('bandwidth_hz', 0)) <= 0:
                    raise RadioLinkError(f'links[{li}]: {label} frequency_hz and bandwidth_hz must be positive')
            point_ids = link.get('ground_point_ids')
            receiver_group_id = link.get('receiver_group_id')
            if receiver_group_id is None and rx_system_id is not None:
                receiver_group_id = scenario.radio_systems[str(rx_system_id)].get('station_group_id',
                                                                                   scenario.radio_systems[str(rx_system_id)].get('group_id'))
            if point_ids is None and receiver_group_id is not None:
                group_def = scenario.station_groups.get(str(receiver_group_id))
                if not isinstance(group_def, dict) or group_def.get('type') != 'terrestrial':
                    raise RadioLinkError(f'links[{li}]: receiver_group_id {receiver_group_id!r} is not a terrestrial group')
                point_ids = group_def.get('point_ids', [])
            if point_ids is None:
                point_ids = [p.id for p in scenario.ground_points if rxid in p.receiver_station_ids]
            point_ids = set(map(str, point_ids))
            point_idx = np.asarray([i for i,p in enumerate(scenario.ground_points) if p.id in point_ids and p.allowed], dtype=np.int64)
            if point_idx.size == 0:
                raise RadioLinkError(f'links[{li}]: no allowed terrestrial points for receiver {rxid!r}')
            for pi in point_idx:
                if rxid not in scenario.ground_points[int(pi)].receiver_station_ids:
                    raise RadioLinkError(f'links[{li}]: receiver {rxid!r} is not attached to ground point {scenario.ground_points[int(pi)].id!r}')
            read.update(map(int, indices))
            self._resolved.append((link, indices.astype(np.int64), txid, rxid, tx, rx, point_idx))
        receiver_by_point = {}
        for link, indices, txid, rxid, tx, rx, point_idx in self._resolved:
            for pi in point_idx:
                receiver_by_point.setdefault(int(pi), set()).add(rxid)
        ambiguous = {scenario.ground_points[i].id: sorted(v) for i,v in receiver_by_point.items() if len(v) > 1}
        if ambiguous:
            raise RadioLinkError(f'Multiple receiver stations at one ground point cannot yet be aggregated as one victim: {ambiguous}')
        self.receiver_for_point = {i: next(iter(v)) for i,v in receiver_by_point.items()}
        # Compile stationary receiver data once; the frame loop uses indexed lookups.
        station_ids = sorted({entry[2] for entry in self._resolved} | {entry[3] for entry in self._resolved})
        self._antenna_pattern_by_station = {
            sid: _pattern(self.scenario.stations[sid], self.scenario) for sid in station_ids
        }
        self._pointing_pattern_by_receiver = {
            rid: self._antenna_pattern_by_station[rid]
            for rid in sorted(set(self.receiver_for_point.values()))
        }
        self._noise_dbw_by_point = np.full(len(self.scenario.ground_points), np.nan, dtype=np.float64)
        for point_index, rid in self.receiver_for_point.items():
            receiver_def = self.scenario.stations[rid].get('receiver', {})
            if receiver_def:
                self._noise_dbw_by_point[point_index] = thermal_noise_dbw(
                    float(receiver_def.get('bandwidth_hz', 0.0)),
                    noise_figure_db=float(receiver_def.get('noise_figure_db', 0.0)))
        try:
            receiver_definitions = [self.scenario.stations[rid].get('receiver', {})
                                    for rid in sorted(set(self.receiver_for_point.values()))]
            self.acm_is_config = resolve_acm_diagnostic(protection_cfg, receiver_definitions)
        except ProtectionConfigurationError as exc:
            raise RadioLinkError(f'Invalid optional ACM I/S diagnostic: {exc}') from exc
        self.avoidance = (scenario.raw.get('baseline') or {}).get('ngso_gso_avoidance') or scenario.raw.get('ngso_gso_avoidance')
        self.gso_indices = np.empty(0, dtype=np.int64)
        self.avoidance_effect = 'service_only'
        if self.avoidance:
            self.avoidance_effect = str(self.avoidance.get('effect', 'service_only')).casefold()
            if self.avoidance_effect not in ('service_only', 'transmitter_suppression'):
                raise RadioLinkError("ngso_gso_avoidance.effect must be 'service_only' or 'transmitter_suppression'")
            gso_group = self.avoidance.get('gso_group')
            if gso_group not in scenario.satellite_groups:
                raise RadioLinkError('ngso_gso_avoidance.gso_group must reference a defined satellite group')
            self.gso_indices = self.trajectory.resolve_satellite_group(scenario.satellite_groups[gso_group])
            if not self.gso_indices.size:
                raise RadioLinkError('GSO comparison group is empty')
            gso_set = set(map(int, self.gso_indices))
            filtered_links = []
            for link, indices, txid, rxid, tx, rx, point_idx in self._resolved:
                filtered = np.asarray([int(i) for i in indices if int(i) not in gso_set], dtype=np.int64)
                if filtered.size == 0:
                    raise RadioLinkError(f"Link {link.get('id', '<unnamed>')!r} has no NGSO candidates after removing GSO-group overlap")
                filtered_links.append((link, filtered, txid, rxid, tx, rx, point_idx))
            self._resolved = filtered_links
            read = {self.planet_index, *map(int, self.gso_indices)}
            for _, indices, *_ in self._resolved:
                read.update(map(int, indices))
        self.candidate_indices = np.unique(np.concatenate([x[1] for x in self._resolved])).astype(np.int64)
        self.candidate_names = [str(self.trajectory.particles[int(i)].get('name', self.trajectory.particles[int(i)].get('id', ''))) for i in self.candidate_indices]
        self.read_indices = np.asarray(sorted(read), dtype=np.int64)
        self.local = {int(g): i for i,g in enumerate(self.read_indices)}
        self.planet_local = self.local[self.planet_index]
        # Compile invariant trajectory and link lookups once, outside the batch
        # stream. These are immutable for the lifetime of this analyzer.
        self.candidate_local_indices = np.asarray(
            [self.local[int(i)] for i in self.candidate_indices], dtype=np.int64)
        self.gso_local_indices = np.asarray(
            [self.local[int(i)] for i in self.gso_indices], dtype=np.int64)
        point_allowed = np.asarray([p.allowed for p in scenario.ground_points], dtype=bool)
        self._allowed_service_by_candidate = np.broadcast_to(
            point_allowed[:, None], (len(scenario.ground_points), len(self.candidate_indices))
        ).copy()
        for candidate_column, global_index in enumerate(self.candidate_indices):
            particle = self.trajectory.particles[int(global_index)]
            satellite_name = str(particle.get('name', particle.get('id', '')))
            permitted = scenario.satellite_allowed_ground_points.get(satellite_name)
            if permitted is not None:
                permitted_set = set(permitted)
                self._allowed_service_by_candidate[:, candidate_column] &= np.asarray(
                    [point.id in permitted_set for point in scenario.ground_points], dtype=bool)
        self._candidate_lookup_by_link = {}
        self._assigned_mask_by_link = {}
        self._link_runtime_by_link = {}
        self._receiver_pointing_by_station = {
            rid: scenario.effective_pointing(rid, study)
            for rid in sorted(set(self.receiver_for_point.values()))
        }
        for link_number, (link, indices, txid, rxid, tx, rx, point_idx) in enumerate(self._resolved):
            link_key = id(link)
            self._candidate_lookup_by_link[link_key] = np.searchsorted(
                self.candidate_indices, indices).astype(np.int64)
            assigned_mask = np.ones(indices.size, dtype=bool)
            for column, global_index in enumerate(indices):
                particle = self.trajectory.particles[int(global_index)]
                satellite_name = str(particle.get('name', particle.get('id', '')))
                tx_system = scenario.radio_systems.get(str(link.get('transmitter_radio_system_id')), {})
                group_system = tx_system.get('station_group_id', tx_system.get('group_id')) if isinstance(tx_system, dict) else None
                assigned = scenario.satellite_station_assignments.get(satellite_name)
                if group_system is None and assigned is not None and txid not in assigned:
                    assigned_mask[column] = False
            self._assigned_mask_by_link[link_key] = assigned_mask
            link_id = str(link.get('id', f'link_{link_number}'))
            prop_name = link.get('propagation_profile', link.get('propagation_model'))
            if prop_name is None and link_id in self.propagation_models:
                prop_name = link_id
            adapter = (self.propagation_models.get(link_id, self.propagation_models.get(str(prop_name)))
                       if prop_name else None)
            try:
                components = spectral_coupling_bins(
                    tx, rx, quadrature_order=link.get('spectral_quadrature_order', 3))
            except RadioError as exc:
                raise RadioLinkError(f'Link {link_id!r} has invalid spectral configuration: {exc}') from exc
            self._link_runtime_by_link[link_key] = {
                'link_id': link_id, 'propagation_name': prop_name, 'adapter': adapter,
                'components': components,
                'frequencies_hz': np.asarray(
                    [component['center_frequency_hz'] for component in components], dtype=np.float64),
            }
        self.ground_body = _ground_body_fixed(scenario, dtype=self.execution_dtype)
        self.service_min = float((study.raw.get('visibility') or {}).get('service_elevation_min_deg', 0.0))
        self.visible_min = float((study.raw.get('visibility') or {}).get('victim_visibility_min_deg', 0.0))
        sweep_cfg = study.raw.get('pointing_sweep', {}) or {}
        if not isinstance(sweep_cfg, dict):
            raise RadioLinkError('study.pointing_sweep must be an object')
        self.pointing_sweep_config = dict(sweep_cfg)
        self.pointing_sweep_enabled = bool(sweep_cfg.get('enabled', False))
        if self.pointing_sweep_enabled:
            if self.pfd_mask is not None:
                raise RadioLinkError('pointing_sweep cannot yet be combined with study.protection.pfd_mask: the current mask is applied per transmitter after receive gain, so candidate-dependent mask clipping must be implemented before combining these operators')
            for key in ('azimuth_range_deg', 'elevation_range_deg'):
                if key in sweep_cfg and (not isinstance(sweep_cfg[key], (list, tuple)) or len(sweep_cfg[key]) != 2):
                    raise RadioLinkError(f'study.pointing_sweep.{key} must contain [minimum, maximum]')
            if not self.receiver_for_point:
                raise RadioLinkError('pointing sweep requires at least one configured receiver')

    def _profile_start(self):
        return perf_counter() if self.performance_profiling else None

    def _profile_end(self, stage: str, started, *, shape=None):
        if started is None:
            return
        elapsed = perf_counter() - started
        self._profile_totals[stage] = self._profile_totals.get(stage, 0.0) + elapsed
        self._profile_calls[stage] = self._profile_calls.get(stage, 0) + 1
        if shape is not None:
            self._profile_shapes[stage] = shape

    def _profile_report(self):
        if not self.performance_profiling:
            return None
        total = sum(self._profile_totals.values())
        stages = {}
        for name, seconds in sorted(self._profile_totals.items()):
            stages[name] = {
                'seconds': float(seconds),
                'calls': int(self._profile_calls.get(name, 0)),
                'mean_seconds_per_call': float(seconds / max(self._profile_calls.get(name, 1), 1)),
                'share_of_instrumented_stage_time': float(seconds / total) if total > 0 else None,
                'last_shape': self._profile_shapes.get(name),
            }
        return {'enabled': True, 'clock': 'time.perf_counter',
                'instrumented_stage_seconds': float(total), 'stages': stages,
                'note': 'Stage timings are inclusive at their named boundaries; propagation adapter time is separated from geometry and link-budget arithmetic.'}

    def preflight_report(self):
        spectral_configuration = {}
        for link, indices, txid, rxid, tx, rx, point_idx in self._resolved:
            link_id = str(link.get('id', f'link_{len(spectral_configuration)}'))
            quadrature_order = link.get('spectral_quadrature_order', 3)
            try:
                components = spectral_coupling_bins(tx, rx, quadrature_order=quadrature_order)
            except RadioError as exc:
                raise RadioLinkError(f"Link {link_id!r} has invalid spectral configuration: {exc}") from exc
            frequencies = [float(item['center_frequency_hz']) for item in components]
            spectral_configuration[link_id] = {
                'method': ('mask_integrated_gauss_legendre' if 'emission_mask' in tx
                           else 'rectangular_overlap_centre_frequency'),
                'quadrature_order': int(quadrature_order),
                'frequency_component_count': len(components),
                'frequency_min_hz': min(frequencies) if frequencies else None,
                'frequency_max_hz': max(frequencies) if frequencies else None,
                'frequency_resolution_note': ('frequency-dependent propagation evaluated at each quadrature node'
                    if 'emission_mask' in tx else 'flat rectangular-band approximation at overlap centre'),
            }
        return {'trajectory': self.trajectory.sidecar_summary(),
                'global_trj_read_indices': self.read_indices.tolist(),
                'link_count': len(self._resolved),
                'spectral_coupling': spectral_configuration,
                'link_satellite_indices': {str(x[0].get('id', i)): x[1].tolist() for i,x in enumerate(self._resolved)},
                'eligibility_policy': {
                    'wanted': 'victim_visibility AND service_elevation AND permitted_service_area',
                    'interference': 'victim_visibility AND configured_transmitter_assignment',
                    'avoidance_effect': self.avoidance_effect if self.avoidance else 'not_configured',
                },
                'gso_comparison_indices': self.gso_indices.tolist(),
                'ngso_gso_avoidance': (None if not self.avoidance else {
                    'enabled': True, 'effect': self.avoidance_effect,
                    'meaning': ('avoidance constrains wanted/service eligibility only' if self.avoidance_effect == 'service_only'
                                else 'avoidance explicitly suppresses transmitter emissions for wanted and interference links')
                }),
                'propagation_models_available': sorted(self.propagation_models),
            'acm_is_diagnostic': self.acm_is_config,
                'geometry_model': 'spherical body, uniform rotation, inertial TRJ positions',
                'pointing_sweep': ({'enabled': True, **self.pointing_sweep_config,
                    'power_reference': 'post-propagation, pre-receiver-antenna-gain interference power',
                    'baseline_outputs_unchanged': ['Nvis', 'Nco', 'natural PFD']}
                    if self.pointing_sweep_enabled else {'enabled': False})}

    def iter_results(self):
        for batch in self.trajectory.iter_batches(self.study.chunk_frames, particle_indices=self.read_indices):
            ground_transform_started = self._profile_start()
            pos = np.asarray(batch.positions_m, dtype=np.float64)
            vel = None if batch.velocities_m_s is None else np.asarray(batch.velocities_m_s, dtype=np.float64)
            try:
                relative_pos, relative_vel = self.frame_adapter.body_centred_inertial(
                    pos, vel, batch.particle_indices, self.planet_index)
            except FrameAdapterError as exc:
                raise RadioLinkError(f"Cannot resolve target-body inertial coordinates: {exc}") from exc
            planet = pos[:, self.planet_local, :]
            times = batch.time_s
            ground_offset = _rotate_body_to_inertial(
                self.ground_body, times, self.scenario.orientation, dtype=np.float64)
            ground = ground_offset + planet[:,None,:]
            self._profile_end('geometry_ground_transform', ground_transform_started, shape=list(ground.shape))
            geometry_links_started = self._profile_start()
            T, G = len(times), len(self.scenario.ground_points)
            # Candidate ordering and TRJ column lookup are compiled once in __init__.
            all_candidates = self.candidate_indices
            sat_rel = relative_pos[:, self.candidate_local_indices, :]
            sat_abs = planet[:, None, :] + sat_rel
            sat_velocity = (None if relative_vel is None else
                            relative_vel[:, self.candidate_local_indices, :])
            gso_rel = (relative_pos[:, self.gso_local_indices, :]
                       if self.gso_indices.size else np.empty((T,0,3)))
            gso_abs = planet[:, None, :] + gso_rel
            visible = np.zeros((T,G,len(all_candidates)), dtype=bool)
            service = np.zeros_like(visible)
            allowed_service = self._allowed_service_by_candidate
            # Vectorize over bounded ground-point blocks and all satellites.
            # This avoids repeating a transform for every point while keeping
            # temporary LOS arrays bounded independently of the full point set.
            distance = np.empty((T, G, len(all_candidates)), dtype=np.float64)
            az = np.empty_like(distance); el = np.empty_like(distance)
            los_sat_to_ground = np.empty((T, G, len(all_candidates), 3), dtype=np.float64)
            for ground_start in range(0, G, self.geometry_ground_chunk_size):
                ground_stop = min(ground_start + self.geometry_ground_chunk_size, G)
                ground_slice = slice(ground_start, ground_stop)
                delta = ground_offset[:, ground_slice, None, :] - sat_rel[:, None, :, :]
                distance_block = np.linalg.norm(delta, axis=-1)
                delta /= np.maximum(distance_block[..., None], 1e-30)
                distance[:, ground_slice, :] = distance_block
                los_sat_to_ground[:, ground_slice, :, :] = delta
                # delta points satellite-to-ground; negate its ENU projections
                # to obtain the incoming ground-to-satellite line of sight.
                los_body = inertial_to_body_fixed(
                    delta, times,
                    spin_axis_inertial=self.scenario.orientation.spin_axis_inertial,
                    angular_rate_rad_s=self.scenario.orientation.angular_rate_rad_s,
                    prime_meridian_angle_rad=self.scenario.orientation.prime_meridian_angle_rad)
                block_points = self.scenario.ground_points[ground_start:ground_stop]
                longitudes = np.asarray([p.longitude_deg for p in block_points], dtype=np.float64)
                latitudes = np.asarray([p.latitude_deg for p in block_points], dtype=np.float64)
                east, north, _ = enu_basis(longitudes, latitudes)
                east_component = -np.sum(los_body * east[None, :, None, :], axis=-1)
                north_component = -np.sum(los_body * north[None, :, None, :], axis=-1)
                az[:, ground_slice, :] = np.mod(
                    np.rad2deg(np.arctan2(east_component, north_component)), 360.0)
                up_inertial = ground_offset[:, ground_slice, :]
                up_inertial /= np.maximum(np.linalg.norm(up_inertial, axis=-1, keepdims=True), 1e-30)
                el[:, ground_slice, :] = np.rad2deg(np.arcsin(np.clip(
                    np.sum(-delta * up_inertial[:, :, None, :], axis=-1), -1.0, 1.0)))
            visible[:] = el >= self.visible_min
            service[:] = ((el >= self.service_min) & allowed_service[None, :, :])
            self._profile_end('geometry_satellite_ground_links', geometry_links_started, shape=[T, G, len(all_candidates)])
            avoidance_started = self._profile_start()
            avoidance_mask = np.ones_like(visible)
            avoidance_backends = set()
            if self.avoidance:
                angle = float(self.avoidance['angle_deg'])
                av = angular_avoidance_keep_mask(sat_abs, gso_abs, ground, angle,
                    candidate_chunk_size=int(self.avoidance.get('candidate_chunk_size',8192)),
                    backend=str(self.avoidance.get('backend','auto')))
                avoidance_backends.add(av.backend)
                avoidance_mask = av.keep_mask
            self._profile_end('avoidance', avoidance_started, shape=[T, G, len(all_candidates)])
            # Keep physical victim visibility separate from permission to serve
            # that victim. A transmitter serving another location can still
            # illuminate this receiver and contribute interference.
            wanted_base_eligible = visible & service
            interference_base_eligible = visible.copy()
            if self.avoidance is not None and self.avoidance_effect == 'transmitter_suppression':
                wanted_base_eligible &= avoidance_mask
                interference_base_eligible &= avoidance_mask
            elif self.avoidance is not None:  # service_only (conservative default)
                wanted_base_eligible &= avoidance_mask
            radio_mask = np.zeros_like(visible)
            wanted_radio_mask = np.zeros_like(visible)
            interference_radio_mask = np.zeros_like(visible)
            powers = np.full((T,G,len(all_candidates)), np.nan, dtype=np.float64)
            interference_powers = np.full_like(powers, np.nan)
            interference_power_without_rx_gain = np.full_like(powers, np.nan)
            wanted_powers = np.full_like(powers, np.nan)
            roles = []
            propagation_records = []
            for link, indices, txid, rxid, tx, rx, point_idx in self._resolved:
                pat_tx = self._antenna_pattern_by_station[txid]; pat_rx = self._antenna_pattern_by_station[rxid]
                cand_lookup = self._candidate_lookup_by_link[id(link)]
                for gi in point_idx:
                    point = self.scenario.ground_points[int(gi)]
                    # Radio link only applies to this receiver point and selected group.
                    role = str(link.get('role', 'interference')).casefold()
                    if role == 'wanted':
                        local_mask = wanted_base_eligible[:,gi,cand_lookup].copy()
                    else:
                        local_mask = interference_base_eligible[:,gi,cand_lookup].copy()
                    local_mask &= self._assigned_mask_by_link[id(link)][None, :]
                    antenna_started = self._profile_start()
                    txdir = los_sat_to_ground[:,gi,cand_lookup,:]
                    sat_position = sat_rel[:,cand_lookup,:]
                    # Use relative velocity to define along-track in the nadir frame.
                    txvel = None if sat_velocity is None else sat_velocity[:,cand_lookup,:]
                    txaz,txel = _local_satellite_angles(txdir, sat_position, txvel)
                    txgain = antenna_gain_dbi(pat_tx, txaz, txel)
                    rx_az, rx_el = az[:,gi,cand_lookup], el[:,gi,cand_lookup]
                    rx_pointing = self._receiver_pointing_by_station.get(rxid)
                    if rx_pointing is not None:
                        rx_az, rx_el = _boresight_relative_enu_angles(rx_az, rx_el, rx_pointing)
                    rxgain = antenna_gain_dbi(pat_rx, rx_az, rx_el)
                    link_runtime = self._link_runtime_by_link[id(link)]
                    components = link_runtime['components']
                    if not components:
                        self._profile_end('antenna_and_spectral_setup', antenna_started, shape=[T, len(indices)])
                        continue
                    self._profile_end('antenna_and_spectral_setup', antenna_started, shape=[T, len(indices)])
                    radio_mask[:,gi,cand_lookup] |= local_mask
                    if role == 'wanted':
                        wanted_radio_mask[:,gi,cand_lookup] |= local_mask
                    else:
                        interference_radio_mask[:,gi,cand_lookup] |= local_mask
                    link_id = link_runtime['link_id']
                    prop_name = link_runtime['propagation_name']
                    adapter = link_runtime['adapter']
                    link_geometry = None
                    if prop_name:
                        if adapter is None:
                            raise RadioLinkError(f'Propagation model/profile {prop_name!r} for link {link_id!r} is not injected; refusing zero-loss fallback')
                        link_geometry = LinkGeometryBatch(
                            time_s=times,
                            distance_m=distance[:,gi,cand_lookup],
                            azimuth_deg=az[:,gi,cand_lookup],
                            elevation_deg=el[:,gi,cand_lookup],
                            line_of_sight_sat_to_ground=los_sat_to_ground[:,gi,cand_lookup,:],
                            satellite_position_relative_m=sat_rel[:,cand_lookup,:],
                            satellite_position_inertial_m=sat_abs[:,cand_lookup,:],
                            ground_position_inertial_m=ground[:,gi,:],
                            ground_position_body_fixed_m=self.ground_body[gi],
                            planet_center_inertial_m=planet,
                            ground_latitude_deg=point.latitude_deg,
                            ground_longitude_deg=point.longitude_deg,
                            ground_height_m=point.height_m,
                            spin_axis_inertial=tuple(self.scenario.orientation.spin_axis_inertial),
                            angular_rate_rad_s=self.scenario.orientation.angular_rate_rad_s,
                            prime_meridian_angle_rad=self.scenario.orientation.prime_meridian_angle_rad,
                            valid_mask=local_mask,
                            satellite_velocity_relative_m_s=txvel,
                        )
                    frequencies = link_runtime['frequencies_hz']
                    propagation_started = self._profile_start()
                    if adapter is None:
                        propagation_losses = [np.zeros((T, len(indices)), dtype=np.float64) for _ in components]
                    elif hasattr(adapter, 'evaluate_spectrum'):
                        prop_results = adapter.evaluate_spectrum(
                            frequencies, elevation_deg=el[:,gi,cand_lookup],
                            latitude_deg=point.latitude_deg, longitude_deg=point.longitude_deg,
                            height_m=point.height_m, distance_m=distance[:,gi,cand_lookup],
                            time_s=times, geometry=link_geometry, link_id=link_id,
                            transmitter_station_id=txid, receiver_station_id=rxid)
                        propagation_losses = []
                        for fi, prop_result in enumerate(prop_results):
                            result_mode = getattr(prop_result, 'mode', 'deterministic')
                            result_status = getattr(prop_result, 'status', 'ok')
                            if result_status != 'ok':
                                raise RadioLinkError(
                                    f'Propagation profile {prop_name!r} returned status={result_status!r}; '
                                    'only complete status=ok results can enter deterministic link calculations.'
                                )
                            if result_mode != 'deterministic':
                                raise RadioLinkError(
                                    f'Propagation profile {prop_name!r} returned mode {result_mode!r}; '
                                    'the current frame-by-frame RadioLinkAnalyzer only consumes deterministic attenuation. '
                                    'Statistical and stochastic execution require their dedicated study operators.'
                                )
                            attenuation = np.asarray(getattr(prop_result, 'attenuation_db', prop_result), dtype=np.float64)
                            try:
                                attenuation = np.broadcast_to(attenuation, (T, len(indices)))
                            except ValueError as exc:
                                raise RadioLinkError(
                                    f'Propagation model {prop_name!r} returned spectral component shape {attenuation.shape}; '
                                    f'expected a value broadcastable to {(T, len(indices))}'
                                ) from exc
                            if np.any(~np.isfinite(attenuation)) or np.any(attenuation < 0):
                                raise RadioLinkError('Propagation model returned invalid attenuation')
                            propagation_losses.append(attenuation)
                            if hasattr(prop_result, 'model'):
                                propagation_records.append({
                                    'link_id': link_id, 'model': prop_result.model,
                                    'mode': result_mode, 'edition': getattr(prop_result, 'edition', None),
                                    'frequency_hz': float(frequencies[fi]),
                                    'diagnostics': getattr(prop_result, 'diagnostics', {}),
                                    'status': result_status,
                                    'validity': getattr(prop_result, 'validity', {}),
                                    'provenance': getattr(prop_result, 'provenance', {}),
                                    'warnings': list(getattr(prop_result, 'warnings', ())),
                                })
                    else:
                        propagation_losses = []
                        for frequency in frequencies:
                            prop_result = adapter(
                                frequency_hz=float(frequency), elevation_deg=el[:,gi,cand_lookup],
                                latitude_deg=point.latitude_deg, longitude_deg=point.longitude_deg,
                                height_m=point.height_m, distance_m=distance[:,gi,cand_lookup],
                                time_s=times, geometry=link_geometry, link_id=link_id,
                                transmitter_station_id=txid, receiver_station_id=rxid)
                            result_mode = getattr(prop_result, 'mode', 'deterministic')
                            result_status = getattr(prop_result, 'status', 'ok')
                            if result_status != 'ok':
                                raise RadioLinkError(
                                    f'Propagation profile {prop_name!r} returned status={result_status!r}; '
                                    'only complete status=ok results can enter deterministic link calculations.'
                                )
                            if result_mode != 'deterministic':
                                raise RadioLinkError(
                                    f'Propagation profile {prop_name!r} returned mode {result_mode!r}; '
                                    'the current frame-by-frame RadioLinkAnalyzer only consumes deterministic attenuation. '
                                    'Statistical and stochastic execution require their dedicated study operators.'
                                )
                            attenuation = np.asarray(getattr(prop_result, 'attenuation_db', prop_result), dtype=np.float64)
                            try:
                                attenuation = np.broadcast_to(attenuation, (T, len(indices)))
                            except ValueError as exc:
                                raise RadioLinkError(
                                    f'Propagation model {prop_name!r} returned shape {attenuation.shape}; '
                                    f'expected a value broadcastable to {(T, len(indices))}'
                                ) from exc
                            if np.any(~np.isfinite(attenuation)) or np.any(attenuation < 0):
                                raise RadioLinkError('Propagation model returned invalid attenuation')
                            propagation_losses.append(attenuation)
                            if hasattr(prop_result, 'model'):
                                propagation_records.append({
                                    'link_id': link_id, 'model': prop_result.model,
                                    'mode': result_mode, 'edition': getattr(prop_result, 'edition', None),
                                    'frequency_hz': float(frequency),
                                    'diagnostics': getattr(prop_result, 'diagnostics', {}),
                                    'status': result_status,
                                    'validity': getattr(prop_result, 'validity', {}),
                                    'provenance': getattr(prop_result, 'provenance', {}),
                                    'warnings': list(getattr(prop_result, 'warnings', ())),
                                })
                    self._profile_end('propagation_adapter', propagation_started, shape=[T, len(indices), len(frequencies)])
                    link_budget_started = self._profile_start()
                    # Integrate received power over spectral components in linear
                    # units. Every component gets its own propagation loss and
                    # free-space loss at its actual overlap frequency.
                    tx_has_conducted_power = 'power_dbw' in tx
                    effective_tx_gain = txgain if tx_has_conducted_power else np.zeros_like(txgain)
                    received_spectral_w = np.zeros((T, len(indices)), dtype=np.float64)
                    for component, frequency, attenuation in zip(components, frequencies, propagation_losses):
                        if 'integrated_power_w' in component:
                            component_power_dbw = float(linear_to_db(component['integrated_power_w']))
                        else:
                            tx_power_dbw = float(tx.get('power_dbw', tx.get('eirp_dbw', 0.0)))
                            component_power_dbw = tx_power_dbw + 10*np.log10(float(component['power_fraction']))
                        propagation_and_path = (
                            - free_space_path_loss_db(distance[:,gi,cand_lookup], float(frequency))
                            - float(tx.get('loss_db',0.0)) - float(rx.get('loss_db',0.0))
                            - attenuation
                        )
                        component_pre_rx_dbw = component_power_dbw + effective_tx_gain + propagation_and_path
                        component_rx_dbw = component_pre_rx_dbw + rxgain
                        received_spectral_w += db_to_linear(component_rx_dbw)
                        if role != 'wanted':
                            pre_rx_component_w = db_to_linear(component_pre_rx_dbw)
                            current_pre_rx = interference_power_without_rx_gain[:,gi,cand_lookup]
                            current_pre_rx_w = np.where(np.isfinite(current_pre_rx), db_to_linear(np.nan_to_num(current_pre_rx, nan=-300.0)), 0.0)
                            summed_pre_rx = linear_to_db(current_pre_rx_w + pre_rx_component_w)
                            interference_power_without_rx_gain[:,gi,cand_lookup] = np.where(
                                np.isfinite(current_pre_rx), summed_pre_rx, component_pre_rx_dbw)
                    pr = linear_to_db(received_spectral_w)
                    # A supplied elevation-dependent PFD mask is a hard cap on
                    # the received PFD at this victim location. Convert the
                    # PFD cap to receiver input power using effective aperture;
                    # antenna gain is already directional (rxgain), and feeder
                    # loss is applied exactly once here.
                    if self.pfd_mask is not None and role != 'wanted':
                        mask_pfd = self.pfd_mask.evaluate(el[:,gi,cand_lookup])
                        f_ref = float(rx.get('frequency_hz', tx.get('frequency_hz')))
                        wavelength = 299_792_458.0 / f_ref
                        effective_aperture = (10.0 ** (rxgain / 10.0)) * wavelength**2 / (4.0*np.pi)
                        bandwidth_mhz = float(rx.get('bandwidth_hz', 0.0)) / 1e6
                        if bandwidth_mhz <= 0:
                            raise RadioLinkError('PFD mask requires positive receiver bandwidth_hz')
                        cap_dbw = (mask_pfd + 10.0*np.log10(bandwidth_mhz)
                                   + 10.0*np.log10(np.maximum(effective_aperture, 1e-300))
                                   - float(rx.get('loss_db', 0.0)))
                        pr = np.minimum(pr, cap_dbw)
                    pr = np.where(local_mask, pr, np.nan)
                    # Contributions from multiple configured links add in linear power.
                    target = wanted_powers if str(link.get('role','interference')).casefold() == 'wanted' else interference_powers
                    existing = target[:,gi,cand_lookup]
                    target[:,gi,cand_lookup] = np.where(np.isfinite(existing),
                        linear_to_db(db_to_linear(np.nan_to_num(existing,nan=-300.0))+db_to_linear(np.nan_to_num(pr,nan=-300.0))),pr)
                    roles.append(str(link.get('role','interference')))
                    self._profile_end('link_budget_and_power_accumulation', link_budget_started, shape=[T, len(indices)])
            aggregation_started = self._profile_start()
            def aggregate_population(values):
                valid_values = np.isfinite(values)
                linear_values = np.where(valid_values, db_to_linear(np.nan_to_num(values,nan=-300.0)), 0.0)
                total_db = linear_to_db(np.sum(linear_values,axis=-1))
                return np.where(np.any(valid_values,axis=-1), total_db, -np.inf)
            interference_agg = aggregate_population(interference_powers)
            wanted_agg = aggregate_population(wanted_powers)
            all_linear = np.where(np.isfinite(interference_powers), db_to_linear(np.nan_to_num(interference_powers,nan=-300.0)), 0.0)
            all_linear += np.where(np.isfinite(wanted_powers), db_to_linear(np.nan_to_num(wanted_powers,nan=-300.0)), 0.0)
            powers = np.where(all_linear > 0, linear_to_db(all_linear), np.nan)
            noise = self._noise_dbw_by_point
            self._profile_end('population_aggregation', aggregation_started, shape=[T, G, len(all_candidates)])
            pointing_sweep_results = None
            if self.pointing_sweep_enabled:
                pointing_sweep_results = {}
                cfg = self.pointing_sweep_config
                for gi, receiver_id in self.receiver_for_point.items():
                    rx_station = self.scenario.stations[receiver_id]
                    rx_pattern = self._pointing_pattern_by_receiver[receiver_id]
                    sweep_started = self._profile_start()
                    try:
                        sweep = sweep_receiver_pointing(
                            rx_pattern, az[:,gi,:], el[:,gi,:],
                            interference_power_without_rx_gain[:,gi,:],
                            azimuth_range_deg=tuple(cfg.get('azimuth_range_deg', (0.0, 360.0))),
                            elevation_range_deg=tuple(cfg.get('elevation_range_deg', (0.0, 90.0))),
                            azimuth_step_deg=float(cfg.get('azimuth_step_deg', 5.0)),
                            elevation_step_deg=float(cfg.get('elevation_step_deg', 2.0)),
                            objective_percentile=float(cfg.get('objective_percentile', 100.0)),
                            refine_levels=int(cfg.get('refine_levels', 2)),
                            refine_factor=int(cfg.get('refine_factor', 5)),
                            top_k=int(cfg.get('top_k', 4)), timestamps_s=times,
                            objective_time_basis=str(cfg.get('objective_time_basis', 'time')),
                            max_gap_s=self.statistics_max_gap_s,
                            gap_factor=self.statistics_gap_factor,
                            candidate_batch_size=int(cfg.get('candidate_batch_size', 8)))
                    except PointingSweepError as exc:
                        # No eligible interferers at a point is a valid no-interference outcome.
                        if not np.any(np.isfinite(interference_power_without_rx_gain[:,gi,:])):
                            pointing_sweep_results[str(self.scenario.ground_points[gi].id)] = {
                                'status': 'no_eligible_interference', 'receiver_station_id': receiver_id,
                                '_input_azimuth_deg': az[:,gi,:].copy(),
                                '_input_elevation_deg': el[:,gi,:].copy(),
                                '_input_pre_rx_power_dbw': interference_power_without_rx_gain[:,gi,:].copy(),
                                '_input_noise_dbw': float(noise[gi])}
                            continue
                        raise RadioLinkError(f'Pointing sweep failed at ground point {self.scenario.ground_points[gi].id!r}: {exc}') from exc
                    self._profile_end('pointing_sweep_batch', sweep_started, shape=list(az[:,gi,:].shape))
                    sweep_noise = noise[gi]
                    pointing_sweep_results[str(self.scenario.ground_points[gi].id)] = {
                        'status': 'ok', 'receiver_station_id': receiver_id,
                        'best_azimuth_deg': float(sweep.azimuth_deg[0]),
                        'best_elevation_deg': float(sweep.elevation_deg[0]),
                        'worst_case_interference_dbw': float(sweep.score_dbw[0]),
                        'worst_case_in_db': float(sweep.score_dbw[0] - sweep_noise),
                        'objective_percentile': sweep.objective_percentile,
                        'objective_time_basis': sweep.diagnostics.get('objective_time_basis'),
                        'worst_timestamp_s': sweep.diagnostics.get('worst_timestamp_s'),
                        'worst_frame_interference_dbw': sweep.diagnostics.get('worst_frame_interference_dbw'),
                        'temporal_statistics': sweep.diagnostics.get('temporal_statistics'),
                        'candidate_count': int(sweep.diagnostics['candidate_count']),
                        'evaluated_orientations': [
                            {'azimuth_deg': float(a), 'elevation_deg': float(e), 'interference_dbw': float(v),
                             'in_db': float(v - sweep_noise)}
                            for a,e,v in zip(sweep.azimuth_deg, sweep.elevation_deg, sweep.score_dbw)],
                        'diagnostics': sweep.diagnostics,
                        '_input_azimuth_deg': az[:,gi,:].copy(),
                        '_input_elevation_deg': el[:,gi,:].copy(),
                        '_input_pre_rx_power_dbw': interference_power_without_rx_gain[:,gi,:].copy(),
                        '_input_noise_dbw': float(sweep_noise),
                    }
            in_db = interference_agg-noise[None,:]
            is_db = np.full_like(interference_agg, np.nan)
            wanted_valid = np.isfinite(wanted_agg)
            np.subtract(interference_agg, wanted_agg, out=is_db, where=wanted_valid)
            acm_diagnostic = None
            if self.acm_is_config is not None:
                acm_diagnostic = evaluate_acm_is_diagnostic(
                    interference_agg, wanted_agg, noise[None, :],
                    required_cn_db=self.acm_is_config['required_cn_db'])
            batch_diagnostics = {'avoidance_backend':sorted(avoidance_backends),
                 'avoidance_effect': self.avoidance_effect if self.avoidance else None,
                 'candidate_global_indices':all_candidates.tolist(),
                 'read_global_indices':batch.particle_indices.tolist(),'roles':roles,
                 'propagation':propagation_records}
            if acm_diagnostic is not None:
                batch_diagnostics['acm_is'] = acm_diagnostic
            if pointing_sweep_results is not None:
                batch_diagnostics['pointing_sweep'] = pointing_sweep_results
            yield RadioLinkBatchResult(batch.frame_start,times,all_candidates,tuple(str(x[0].get('id',i)) for i,x in enumerate(self._resolved)),
                visible,service,avoidance_mask,radio_mask,wanted_radio_mask,interference_radio_mask,
                powers,interference_agg,wanted_agg,noise,in_db,is_db,batch_diagnostics,pointing_sweep_results)

    def run(self):
        # Retain only per-frame/per-observer summaries. The full T×G×S link
        # arrays remain available through iter_results(), but run() must not
        # keep every dense batch alive for long trajectories.
        in_chunks=[]; is_chunks=[]; time_chunks=[]; acm_chunks=[]; sweep_chunks=[]; frames=0; satellite_ids=set()
        sweep_tmp = (tempfile.TemporaryDirectory(prefix='satellitic-pointing-',
            dir=self.pointing_sweep_config.get('temporary_directory'))
            if self.pointing_sweep_enabled else None)
        sweep_spools = {}
        for batch in self.iter_results():
            in_chunks.append(np.asarray(batch.in_db))
            is_chunks.append(np.asarray(batch.is_db))
            if batch.pointing_sweep is not None:
                compact_results = {}
                for pid, item in batch.pointing_sweep.items():
                    compact_results[pid] = {k: v for k, v in item.items() if not k.startswith('_input_')}
                    arrays = (item['_input_azimuth_deg'], item['_input_elevation_deg'],
                              item['_input_pre_rx_power_dbw'])
                    spool = sweep_spools.get(pid)
                    if spool is None:
                        n_links = int(arrays[0].shape[1])
                        paths = [Path(sweep_tmp.name) / f'{len(sweep_spools)}_{name}.f64'
                                 for name in ('az', 'el', 'power')]
                        spool = {'shape': (n_links,), 'paths': paths,
                                 'handles': [path.open('wb') for path in paths],
                                 'receiver_station_id': item['receiver_station_id'],
                                 'noise_dbw': float(item['_input_noise_dbw'])}
                        sweep_spools[pid] = spool
                    if any(a.ndim != 2 or a.shape[1] != spool['shape'][0] for a in arrays):
                        raise RadioLinkError(f'Pointing sweep link-axis changed between batches for {pid!r}')
                    for handle, array in zip(spool['handles'], arrays):
                        np.asarray(array, dtype=np.float64).tofile(handle)
                sweep_chunks.append({'frame_start': int(batch.frame_start), 'time_start_s': float(batch.time_s[0]),
                                    'time_end_s': float(batch.time_s[-1]), 'results': compact_results})
            if self.acm_is_config is not None:
                acm_chunks.append({key: np.asarray(value) for key, value in batch.diagnostics['acm_is'].items()})
            time_chunks.append(np.asarray(batch.time_s, dtype=np.float64))
            frames += len(batch.time_s)
            satellite_ids.update(map(int, batch.satellite_indices))
        if not in_chunks:
            raise RadioLinkError('Trajectory contains no frames')
        in_values=np.concatenate(in_chunks,axis=0)
        is_values=np.concatenate(is_chunks,axis=0)
        timestamps=np.concatenate(time_chunks,axis=0)
        if len(timestamps) != frames or (len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0)):
            raise RadioLinkError('Trajectory batch timestamps must be globally strictly increasing')
        def describe(values):
            mask=~np.isnan(values)  # -inf is a valid no-interference observation.
            valid=values[mask]
            percentiles = {
                str(float(p)): (float(np.quantile(valid, float(p)/100.0, method='inverted_cdf'))
                                if valid.size else None)
                for p in self.statistics_percentiles
            }
            result = {'valid_samples':int(mask.sum()),
                      'mean_db':float(np.mean(valid)) if valid.size else None,
                      'percentiles_db':percentiles,
                      'temporal_by_ground_point': [
                          self.statistics_operator.evaluate(timestamps, values[:, gi]).as_dict()
                          for gi in range(values.shape[1])]}
            # Preserve the established summary keys for existing consumers.
            for p in (95.0, 99.0):
                result[f'p{int(p)}_db'] = (
                    float(np.quantile(valid, p/100.0, method='inverted_cdf')) if valid.size else None
                )
            return result
        acm_summary = None
        if self.acm_is_config is not None:
            keys = acm_chunks[0].keys()
            combined = {key: np.concatenate([chunk[key] for chunk in acm_chunks], axis=0)
                        for key in keys}
            acm_summary = {
                **self.acm_is_config,
                'reference': 'configured receiver ACM required C/N threshold',
                'statistics': {
                    'I/S': describe(combined['is_db']),
                    'C/N_before_interference': describe(combined['cn_before_db']),
                    'C/N_after_interference': describe(combined['cn_after_db']),
                    'ACM_margin_before': describe(combined['margin_before_db']),
                    'ACM_margin_after': describe(combined['margin_after_db']),
                    'ACM_margin_consumed': describe(combined['margin_consumed_db']),
                    'mode_satisfied_after_interference': {
                        'valid_samples': int(np.isfinite(combined['cn_after_db']).sum()),
                        'satisfied_samples': int(np.sum(combined['mode_satisfied_after'])),
                        'satisfied_percentage': (100.0 * float(np.mean(combined['mode_satisfied_after']))
                                                 if combined['mode_satisfied_after'].size else None),
                    },
                },
            }
        criteria=[]
        for criterion in self.protection_criteria:
            ctype=str(criterion.get('type','')).casefold()
            if ctype in ('interference_to_noise','i_n','in'):
                values=in_values; metric='I/N'
            elif ctype in ('interference_to_signal','i_s','is'):
                values=is_values; metric='I/S'
            else:
                criteria.append({'id':criterion.get('id'),'status':'not_evaluable',
                    'reason':f'Unsupported protection criterion type {ctype!r}'})
                continue
            threshold=criterion.get('threshold_db',criterion.get('limit_db'))
            allowed=criterion.get('time_percentage')
            if threshold is None or allowed is None:
                criteria.append({'id':criterion.get('id'),'metric':metric,'status':'not_evaluable',
                    'reason':'Both threshold_db (or limit_db) and time_percentage are required'})
                continue
            threshold=float(threshold); allowed=float(allowed)
            if not np.isfinite(threshold) or not 0.0 <= allowed <= 100.0:
                raise RadioLinkError(f"Invalid threshold/time_percentage in protection criterion {criterion.get('id')!r}")
            point_results=[]
            for gi,point in enumerate(self.scenario.ground_points):
                v=values[:,gi]; v=v[~np.isnan(v)]
                temporal=self.statistics_operator.evaluate(timestamps, values[:,gi], threshold=threshold)
                exceed=temporal.time_percentage
                frame_exceed=temporal.frame_percentage
                coverage_complete=(temporal.coverage_percentage is not None and
                                   temporal.coverage_percentage >= 100.0 - 1e-9)
                evaluable=(exceed is not None and
                           (coverage_complete or not self.statistics_require_complete_coverage))
                point_results.append({'ground_point_id':point.id,'samples':int(temporal.valid_frames),
                    'exceedance_percentage':exceed, 'time_exceedance_percentage':exceed,
                    'percentage_basis':'elapsed_time',
                    'frame_exceedance_percentage':frame_exceed,
                    'valid_duration_s':temporal.valid_duration_s,
                    'coverage_percentage':temporal.coverage_percentage,
                    'coverage_complete':coverage_complete,
                    'gap_count':temporal.gap_count,
                    'passed':None if not evaluable else exceed <= allowed})
            criteria.append({'id':criterion.get('id'),'metric':metric,'threshold_db':threshold,
                'maximum_exceedance_percentage':allowed,'status':'evaluated','ground_points':point_results})
        pointing_sweep_summary = None
        if self.pointing_sweep_enabled:
            pointing_sweep_summary = {
                'method': 'deterministic coarse grid plus local refinement',
                'objective_percentile': float(self.pointing_sweep_config.get('objective_percentile', 100.0)),
                'time_basis': str(self.pointing_sweep_config.get('objective_time_basis', 'time')),
                'aggregation_scope': 'full_trajectory',
                'worst_result_by_ground_point': {},
                'batch_results': []}
            point_ids = sorted({pid for chunk in sweep_chunks for pid in chunk['results']})
            for spool_item in sweep_spools.values():
                for handle in spool_item['handles']:
                    if not handle.closed:
                        handle.flush()
                        handle.close()
            for pid in point_ids:
                chunks = [chunk for chunk in sweep_chunks if pid in chunk['results']]
                if not chunks or pid not in sweep_spools:
                    pointing_sweep_summary['worst_result_by_ground_point'][pid] = {'status': 'no_eligible_interference'}
                    continue
                spool = sweep_spools[pid]
                for handle in spool['handles']:
                    if not handle.closed:
                        handle.flush()
                        handle.close()
                receiver_id = spool['receiver_station_id']
                n_links = spool['shape'][0]
                expected_bytes = frames * n_links * np.dtype(np.float64).itemsize
                if any(path.stat().st_size != expected_bytes for path in spool['paths']):
                    raise RadioLinkError(f'Pointing sweep spool length mismatch for {pid!r}')
                az_all, el_all, p_all = [np.memmap(path, dtype=np.float64, mode='r', shape=(frames, n_links))
                                         for path in spool['paths']]
                has_valid = any(np.any(np.isfinite(p_all[start:min(start + 4096, frames)]))
                                for start in range(0, frames, 4096))
                if not has_valid:
                    pointing_sweep_summary['worst_result_by_ground_point'][pid] = {
                        'status': 'no_eligible_interference', 'receiver_station_id': receiver_id}
                    continue
                rx_pattern = self._pointing_pattern_by_receiver[receiver_id]
                global_sweep_started = self._profile_start()
                try:
                    global_sweep = sweep_receiver_pointing(
                        rx_pattern, az_all, el_all, p_all,
                        azimuth_range_deg=tuple(self.pointing_sweep_config.get('azimuth_range_deg', (0.0, 360.0))),
                        elevation_range_deg=tuple(self.pointing_sweep_config.get('elevation_range_deg', (0.0, 90.0))),
                        azimuth_step_deg=float(self.pointing_sweep_config.get('azimuth_step_deg', 5.0)),
                        elevation_step_deg=float(self.pointing_sweep_config.get('elevation_step_deg', 2.0)),
                        objective_percentile=float(self.pointing_sweep_config.get('objective_percentile', 100.0)),
                        refine_levels=int(self.pointing_sweep_config.get('refine_levels', 2)),
                        refine_factor=int(self.pointing_sweep_config.get('refine_factor', 5)),
                        top_k=int(self.pointing_sweep_config.get('top_k', 4)),
                        timestamps_s=timestamps,
                        objective_time_basis=str(self.pointing_sweep_config.get('objective_time_basis', 'time')),
                        max_gap_s=self.statistics_max_gap_s, gap_factor=self.statistics_gap_factor,
                        time_chunk_size=int(self.pointing_sweep_config.get('time_chunk_size', 4096)),
                        candidate_batch_size=int(self.pointing_sweep_config.get('candidate_batch_size', 8)))
                except PointingSweepError as exc:
                    raise RadioLinkError(f'Full-trajectory pointing sweep failed at {pid!r}: {exc}') from exc
                self._profile_end('pointing_sweep_full_trajectory', global_sweep_started, shape=[frames, n_links])
                noise_dbw = float(spool['noise_dbw'])
                details = global_sweep.diagnostics
                pointing_sweep_summary['worst_result_by_ground_point'][pid] = {
                    'status': 'ok', 'receiver_station_id': receiver_id,
                    'best_azimuth_deg': float(global_sweep.azimuth_deg[0]),
                    'best_elevation_deg': float(global_sweep.elevation_deg[0]),
                    'objective_interference_dbw': float(global_sweep.score_dbw[0]),
                    'objective_in_db': float(global_sweep.score_dbw[0] - noise_dbw),
                    'worst_frame_interference_dbw': details.get('worst_frame_interference_dbw'),
                    'worst_frame_in_db': (None if details.get('worst_frame_interference_dbw') is None else float(details['worst_frame_interference_dbw'] - noise_dbw)),
                    'worst_timestamp_s': details.get('worst_timestamp_s'),
                    'worst_frame_index': details.get('worst_frame_index'),
                    'objective_percentile': global_sweep.objective_percentile,
                    'objective_time_basis': details.get('objective_time_basis'),
                    'temporal_statistics': details.get('temporal_statistics'),
                    'candidate_count': int(details['candidate_count']),
                    'evaluated_orientations': [
                        {'azimuth_deg': float(a), 'elevation_deg': float(e),
                         'interference_dbw': float(v), 'in_db': float(v-noise_dbw)}
                        for a,e,v in zip(global_sweep.azimuth_deg, global_sweep.elevation_deg, global_sweep.score_dbw)],
                    'diagnostics': details}
            # Keep compact batch metadata only; per-frame raw link arrays are not serialized.
            # Compatibility alias retained for consumers of the previous batch summary.
            pointing_sweep_summary['worst_batch_result_by_ground_point'] = dict(
                pointing_sweep_summary['worst_result_by_ground_point'])
            pointing_sweep_summary['batch_count'] = len(sweep_chunks)
            pointing_sweep_summary['retained_input_note'] = 'Time-varying azimuth/elevation/pre-RX power are spooled to temporary float64 files and read through memory maps in time chunks; stationary receiver patterns and noise are compiled once and indexed by receiver/ground point.'
            pointing_sweep_summary['storage'] = {'backend': 'temporary_memmap', 'time_chunk_size': int(self.pointing_sweep_config.get('time_chunk_size', 4096)), 'temporary_storage_bytes': int(sum(path.stat().st_size for spool in sweep_spools.values() for path in spool['paths']))}
            sweep_tmp.cleanup()
        return {'status':'radio_link_analysis_complete','scenario':self.scenario.name,
            'trajectory':str(self.trajectory.path),'trajectory_storage_precision':self.trajectory.position_dtype.name,
            'execution_precision':self.trajectory.execution_precision,'frames':int(frames),
            'satellite_count':len(satellite_ids),'link_count':len(self._resolved),
            'preflight':self.preflight_report(),
            'statistics':{**({'in_db':describe(in_values)} if 'I/N' in self.statistics_metrics else {}),
                          **({'is_db':describe(is_values)} if 'I/S' in self.statistics_metrics else {}),
                          'requested_metrics':list(self.statistics_metrics),
                          'requested_percentiles':list(self.statistics_percentiles),
                          'temporal_method': 'linear_threshold_crossing; weighted_inverted_cdf_endpoint_duration',
                          'gap_policy': {'max_gap_s': self.statistics_max_gap_s,
                                         'gap_factor': self.statistics_gap_factor},
                          'require_complete_coverage_for_protection': self.statistics_require_complete_coverage},
            'protection_criteria':criteria,
            'pfd_mask': None if self.pfd_mask is None else self.pfd_mask.to_manifest(),
            'mask_assessment': {'status': self.mask_assessment_status,
                                'reason': ('A user-supplied mask was evaluated directly; mask derivation/assessment was bypassed.' if self.pfd_mask is not None else 'No user-supplied mask was provided.')},
            'acm_is_diagnostic': acm_summary,
            'pointing_sweep': pointing_sweep_summary,
            'performance_profile': self._profile_report()}
