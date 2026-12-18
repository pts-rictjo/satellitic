"""Typed, versioned JSON input models for trajectory-driven analysis scenarios."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
import json, math

class ScenarioError(ValueError):
    pass

def _read_json(source):
    if isinstance(source, Mapping):
        return dict(source), None
    path = Path(source).expanduser().resolve()
    with path.open('r', encoding='utf-8') as f: obj = json.load(f)
    if not isinstance(obj, dict): raise ScenarioError(f'Expected JSON object in {path}')
    return obj, path

def _number(x, path):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise ScenarioError(f'{path} must be a finite number')
    return float(x)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deterministic recursive mapping merge; override wins."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _merge_with_provenance(layers):
    """Merge (source_label, mapping) layers and track the source of each leaf.

    Explicit null is rejected for inherited radio settings: omission means
    inherit, while null is too ambiguous to mean either inherit or clear.
    """
    merged: dict[str, Any] = {}
    provenance: dict[str, dict[str, str]] = {}

    def apply(target, incoming, prefix, source):
        for key, value in incoming.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if value is None:
                raise ScenarioError(
                    f"{path} is explicitly null; omit it to inherit a value, or provide a concrete value"
                )
            if isinstance(value, Mapping):
                current = target.get(key)
                if current is None or not isinstance(current, dict):
                    current = {}
                    target[key] = current
                apply(current, value, path, source)
            else:
                target[key] = value
                provenance[path] = source

    for source, mapping in layers:
        if mapping is None:
            continue
        if not isinstance(mapping, Mapping):
            raise ScenarioError(f"{source} must be an object")
        apply(merged, mapping, "", source)
    return merged, provenance

@dataclass(frozen=True)
class GroundPoint:
    id: str
    longitude_deg: float
    latitude_deg: float
    height_m: float = 0.0
    receiver_station_ids: tuple[str, ...] = ()
    allowed: bool = True

@dataclass(frozen=True)
class BodyOrientation:
    spin_axis_inertial: tuple[float, float, float]
    angular_rate_rad_s: float
    prime_meridian_angle_rad: float

@dataclass(frozen=True)
class AnalysisScenario:
    raw: dict[str, Any]
    source_path: Path | None
    name: str
    trajectory_path: Path
    metadata_path: Path
    ledger_path: Path
    primary_body: str
    reference_radius_m: float
    orientation: BodyOrientation
    satellite_parent: str
    satellite_ids: tuple[str, ...]
    ground_points: tuple[GroundPoint, ...]
    stations: dict[str, dict[str, Any]]
    satellite_station_assignments: dict[str, tuple[str, ...]]
    satellite_allowed_ground_points: dict[str, tuple[str, ...]]
    pointing_overrides: tuple[dict[str, Any], ...]
    satellite_groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    selected_satellite_group: str | None = None
    terrestrial_points: tuple[dict[str, Any], ...] = ()
    radio_systems: dict[str, dict[str, Any]] = field(default_factory=dict)
    antennas: dict[str, dict[str, Any]] = field(default_factory=dict)
    propagation: dict[str, Any] = field(default_factory=dict)
    clutter: dict[str, Any] = field(default_factory=dict)
    monte_carlo: dict[str, Any] = field(default_factory=dict)
    protection_criteria: tuple[dict[str, Any], ...] = ()
    links: tuple[dict[str, Any], ...] = ()
    study_config: dict[str, Any] = field(default_factory=dict)
    satellite_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    station_groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    configuration_provenance: dict[str, dict[str, str]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, source, *, planet_definition=None):
        raw, source_path = _read_json(source)
        if raw.get('schema') != 'satellitic.scenario' or raw.get('schema_version') not in (1, 2):
            raise ScenarioError("Expected schema='satellitic.scenario', schema_version=1 or 2")
        base = source_path.parent if source_path else Path.cwd()
        sim, env, selection = raw.get('simulation', {}), raw.get('environment', {}), raw.get('selection', {})
        if not sim.get('trajectory'): raise ScenarioError('simulation.trajectory is required')
        trajectory = (base / sim['trajectory']).resolve()
        metadata = ((base / sim['metadata']).resolve() if sim.get('metadata') else trajectory.with_suffix('.meta.json'))
        ledger = ((base / sim['ledger']).resolve() if sim.get('ledger') else trajectory.with_suffix('.ledger.json'))
        profile_environment = {}
        if planet_definition is not None:
            try:
                profile_environment = planet_definition.analysis_environment()
            except (KeyError, TypeError, ValueError) as exc:
                raise ScenarioError(f'Could not derive analysis environment from planet_definition: {exc}') from exc
        body = str(env.get('primary_body') or profile_environment.get('primary_body', '')).strip()
        if not body: raise ScenarioError('environment.primary_body is required (or pass planet_definition)')
        if profile_environment and body != profile_environment.get('primary_body'):
            raise ScenarioError(
                f"Scenario primary_body {body!r} does not match supplied planet profile "
                f"{profile_environment.get('primary_body')!r}"
            )
        if env.get('body_shape', profile_environment.get('body_shape', 'sphere')) != 'sphere':
            raise ScenarioError("Bootstrap v2 currently supports body_shape='sphere'")
        radius_value = env.get('reference_radius_m', profile_environment.get('reference_radius_m'))
        if radius_value is None:
            raise ScenarioError('environment.reference_radius_m is required (or pass planet_definition)')
        radius = _number(radius_value, 'environment.reference_radius_m')
        if radius <= 0: raise ScenarioError('reference_radius_m must be > 0')
        ori = env.get('body_orientation') or profile_environment.get('body_orientation') or {}
        if ori.get('model') != 'uniform_rotation':
            raise ScenarioError("environment.body_orientation.model is required unless supplied by planet_definition")
        axis = tuple(_number(v, 'body_orientation.spin_axis_inertial') for v in ori.get('spin_axis_inertial', []))
        if len(axis) != 3: raise ScenarioError('spin_axis_inertial must have 3 components')
        norm = math.sqrt(sum(v*v for v in axis))
        if norm <= 0: raise ScenarioError('spin_axis_inertial cannot be zero')
        axis = tuple(v/norm for v in axis)
        orientation = BodyOrientation(axis,
            _number(ori.get('angular_rate_rad_s'), 'body_orientation.angular_rate_rad_s'),
            _number(ori.get('prime_meridian_angle_rad', 0.0), 'body_orientation.prime_meridian_angle_rad'))
        sat_ids = tuple(str(x) for x in selection.get('satellite_ids', []))
        selected_group = selection.get('satellite_group')
        if selected_group is not None:
            selected_group = str(selected_group)
        groups_raw = raw.get('satellite_groups', {})
        if isinstance(groups_raw, list):
            groups = {str(g.get('id', '')).strip(): dict(g) for g in groups_raw
                      if isinstance(g, dict)}
            if len(groups) != len(groups_raw) or '' in groups:
                raise ScenarioError('satellite_groups entries require unique non-empty id values')
        elif isinstance(groups_raw, dict):
            groups = {str(k): dict(v) for k, v in groups_raw.items()
                      if isinstance(v, dict)}
            if len(groups) != len(groups_raw):
                raise ScenarioError('satellite_groups must contain object definitions')
        else:
            raise ScenarioError('satellite_groups must be an object or array')
        if selected_group is not None and selected_group not in groups:
            raise ScenarioError(f'selection.satellite_group references unknown group {selected_group!r}')
        for gid, group in groups.items():
            if not gid:
                raise ScenarioError('satellite group IDs cannot be empty')
            if not isinstance(group.get('selection', {}), dict):
                raise ScenarioError(f'satellite_groups.{gid}.selection must be an object')
        # General station groups unify trajectory-backed satellite populations and
        # user-defined terrestrial point collections. Legacy satellite_groups
        # remain supported and are exposed through this namespace when needed.
        station_groups_raw = raw.get('station_groups', {})
        if station_groups_raw and raw.get('schema_version') != 2:
            raise ScenarioError('station_groups requires scenario schema_version=2')
        if isinstance(station_groups_raw, list):
            station_groups = {str(g.get('id', '')).strip(): dict(g) for g in station_groups_raw
                              if isinstance(g, dict)}
            if len(station_groups) != len(station_groups_raw) or '' in station_groups:
                raise ScenarioError('station_groups entries require unique non-empty id values')
        elif isinstance(station_groups_raw, dict):
            station_groups = {str(k): dict(v) for k, v in station_groups_raw.items()
                              if isinstance(v, dict)}
            if len(station_groups) != len(station_groups_raw):
                raise ScenarioError('station_groups must be an object or array')
        else:
            raise ScenarioError('station_groups must be an object or array')
        for gid, group in station_groups.items():
            if not gid:
                raise ScenarioError('station group IDs cannot be empty')
            kind = str(group.get('type', group.get('kind', ''))).casefold()
            if kind not in ('satellite', 'terrestrial', 'ground', 'ground_station'):
                raise ScenarioError(f'station_groups.{gid}.type must be satellite or terrestrial')
            if kind == 'satellite' and not isinstance(group.get('selection', {}), dict):
                raise ScenarioError(f'station_groups.{gid}.selection must be an object')
            if kind in ('terrestrial', 'ground', 'ground_station'):
                members = group.get('point_ids', group.get('members', []))
                if not isinstance(members, list) or not members or any(not isinstance(x, str) for x in members):
                    raise ScenarioError(f'station_groups.{gid}.point_ids must be a non-empty array of point IDs')
                group['type'] = 'terrestrial'
                group['point_ids'] = list(dict.fromkeys(members))
            else:
                group['type'] = 'satellite'
                # Reuse the mature trajectory selector contract.
                groups.setdefault(gid, {'id': gid, 'selection': dict(group.get('selection', {}))})
        terrestrial_raw = raw.get('terrestrial_points', raw.get('ground_points', []))
        if not isinstance(terrestrial_raw, list):
            raise ScenarioError('terrestrial_points must be an array')
        if len(set(sat_ids)) != len(sat_ids): raise ScenarioError('Duplicate satellite_ids')
        stations = raw.get('stations', {})
        if not isinstance(stations, dict): raise ScenarioError('stations must be an object keyed by ID')
        points, seen = [], set()
        for i, p in enumerate(terrestrial_raw):
            pid = str(p.get('id', '')).strip()
            if not pid or pid in seen: raise ScenarioError(f'ground_points[{i}] has empty/duplicate id')
            seen.add(pid)
            lon = _number(p.get('longitude_deg'), f'terrestrial_points[{i}].longitude_deg')
            lat = _number(p.get('latitude_deg'), f'terrestrial_points[{i}].latitude_deg')
            h = _number(p.get('height_m', 0.0), f'terrestrial_points[{i}].height_m')
            if not -180 <= lon <= 180 or not -90 <= lat <= 90: raise ScenarioError(f'{pid}: invalid lon/lat')
            if radius + h <= 0: raise ScenarioError(f'{pid}: radius + height must be positive')
            rx = tuple(str(x) for x in p.get('receiver_station_ids', p.get('stations', [])))
            unknown = set(rx) - set(stations)
            if unknown: raise ScenarioError(f'{pid}: unknown receiver station IDs {sorted(unknown)}')
            points.append(GroundPoint(pid, lon, lat, h, rx, bool(p.get('allowed', True))))
        assignments = {str(k): tuple(str(x) for x in (v if isinstance(v, list) else [v]))
                       for k, v in raw.get('satellite_station_assignments', {}).items()}
        for sat, txs in assignments.items():
            if len(txs) == 0: raise ScenarioError(f'{sat}: empty transmitter assignment')
            unknown = set(txs) - set(stations)
            if unknown: raise ScenarioError(f'{sat}: unknown transmitter station IDs {sorted(unknown)}')
            for tx in txs:
                if not isinstance(stations[tx].get('transmitter'), dict):
                    raise ScenarioError(f'{tx}: transmitter properties are required')
        allowed = {str(k): tuple(str(x) for x in v)
                   for k, v in raw.get('satellite_allowed_ground_points', {}).items()}
        pointing_overrides = tuple(raw.get('pointing_overrides', []))
        for oi, override in enumerate(pointing_overrides):
            if not isinstance(override, dict) or not override.get('station_ids') or not isinstance(override.get('pointing'), dict):
                raise ScenarioError(f'pointing_overrides[{oi}] requires station_ids and pointing')
            unknown = set(map(str, override['station_ids'])) - set(stations)
            if unknown: raise ScenarioError(f'pointing_overrides[{oi}] unknown station IDs {sorted(unknown)}')
        point_ids = {p.id for p in points}
        for gid, group in station_groups.items():
            if group.get('type') == 'terrestrial':
                unknown = set(group.get('point_ids', [])) - point_ids
                if unknown:
                    raise ScenarioError(f'station_groups.{gid} references unknown terrestrial points {sorted(unknown)}')
        for sat, ids in allowed.items():
            unknown = set(ids) - point_ids
            if unknown: raise ScenarioError(f'{sat}: unknown allowed ground points {sorted(unknown)}')
        def _object_section(key):
            value = raw.get(key, {})
            if not isinstance(value, dict):
                raise ScenarioError(f'{key} must be an object')
            return value

        radio_systems = _object_section('radio_systems')
        radio_defaults = _object_section('radio_defaults')
        # Radio systems may be attached to a whole station group or to one
        # physical station. Groups are optional: standalone radio systems use
        # station_id and inherit global defaults directly.
        group_point_receivers: dict[str, list[str]] = {}
        configuration_provenance: dict[str, dict[str, str]] = {}
        for system_id, system in radio_systems.items():
            if not isinstance(system, dict):
                raise ScenarioError(f'radio_systems.{system_id} must be an object')
            group_id = system.get('station_group_id', system.get('group_id'))
            station_id = system.get('station_id')
            if group_id is not None:
                group_id = str(group_id)
                if group_id not in station_groups:
                    raise ScenarioError(f'radio_systems.{system_id} references unknown station group {group_id!r}')
                group = station_groups[group_id]
            else:
                group = None
                # Role-only declarations are retained as legacy metadata. They
                # are not executable radio systems until attached to a station.
                if station_id is None or not str(station_id).strip():
                    continue
                station_id = str(station_id)
            role = str(system.get('role', '')).casefold()
            if role not in ('transmitter', 'receiver'):
                raise ScenarioError(f'radio_systems.{system_id}.role must be transmitter or receiver')
            expected_kind = 'satellite' if role == 'transmitter' else 'terrestrial'
            if group is not None and group['type'] != expected_kind:
                raise ScenarioError(f'radio_systems.{system_id}: {role} requires a {expected_kind} station group')
            virtual_id = (f'__group__:{group_id}:{system_id}' if group is not None else station_id)
            system['station_id'] = virtual_id
            station_record = dict(stations.get(virtual_id, {}))
            station_level_payload = station_record.get(role, {})
            if not isinstance(station_level_payload, dict):
                raise ScenarioError(f'stations.{virtual_id}.{role} must be an object')
            station_level_antenna = station_record.get('antenna', {})
            if not isinstance(station_level_antenna, dict):
                raise ScenarioError(f'stations.{virtual_id}.antenna must be an object')
            station_record.update({'type': 'spaceborne' if role == 'transmitter' else 'terrestrial',
                                   'role': role})
            payload_key = role
            payload = system.get(payload_key)
            if not isinstance(payload, dict):
                reserved = {'role', 'station_group_id', 'group_id', 'station_id', 'point_ids',
                            'satellite_id', 'satellite_ids', 'antenna', 'antenna_id', 'description'}
                payload = {k: v for k, v in system.items() if k not in reserved}
            group_defaults = (group or {}).get('radio_defaults', (group or {}).get('defaults', {}))
            if group_defaults and not isinstance(group_defaults, dict):
                raise ScenarioError(f'station_groups.{group_id}.radio_defaults must be an object')
            if role in radio_defaults and not isinstance(radio_defaults[role], dict):
                raise ScenarioError(f'radio_defaults.{role} must be an object (null is not an inheritance instruction)')
            global_role_defaults = radio_defaults.get(role, {})
            if group is not None and 'radio_defaults' in group and not isinstance(group['radio_defaults'], dict):
                raise ScenarioError(f'station_groups.{group_id}.radio_defaults must be an object')
            if group is not None and 'defaults' in group and not isinstance(group['defaults'], dict):
                raise ScenarioError(f'station_groups.{group_id}.defaults must be an object')
            group_role_defaults = group_defaults.get(role, {}) if isinstance(group_defaults, dict) else {}
            if isinstance(group_defaults, dict) and role in group_defaults and not isinstance(group_role_defaults, dict):
                raise ScenarioError(f'station_groups.{group_id}.radio_defaults.{role} must be an object')
            if payload_key in system and system[payload_key] is None:
                raise ScenarioError(f'radio_systems.{system_id}.{payload_key} cannot be null; omit it to inherit')
            resolved_payload, payload_provenance = _merge_with_provenance((
                ("global.radio_defaults." + role, global_role_defaults),
                ((f"station_groups.{group_id}.radio_defaults.{role}") if group_id is not None
                 else "station_group.none", group_role_defaults),
                (f"stations.{virtual_id}.{role}", station_level_payload),
                (f"radio_systems.{system_id}.{role}", payload),
            ))
            station_record[payload_key] = dict(resolved_payload)
            if 'antenna' in radio_defaults and not isinstance(radio_defaults['antenna'], dict):
                raise ScenarioError('radio_defaults.antenna must be an object')
            global_antenna_defaults = radio_defaults.get('antenna', {})
            group_antenna_defaults = group_defaults.get('antenna', {}) if isinstance(group_defaults, dict) else {}
            if isinstance(group_defaults, dict) and 'antenna' in group_defaults and not isinstance(group_antenna_defaults, dict):
                raise ScenarioError(f'station_groups.{group_id}.radio_defaults.antenna must be an object')
            antenna_override = system.get('antenna', {})
            if 'antenna' in system and not isinstance(antenna_override, dict):
                raise ScenarioError(f'radio_systems.{system_id}.antenna must be an object; omit it to inherit')
            merged_antenna, antenna_provenance = _merge_with_provenance((
                ("global.radio_defaults.antenna", global_antenna_defaults),
                ((f"station_groups.{group_id}.radio_defaults.antenna") if group_id is not None
                 else "station_group.none", group_antenna_defaults),
                (f"stations.{virtual_id}.antenna", station_level_antenna),
                (f"radio_systems.{system_id}.antenna", antenna_override),
            ))
            configuration_provenance[system_id] = {
                **{f"{role}.{key}": value for key, value in payload_provenance.items()},
                **{f"antenna.{key}": value for key, value in antenna_provenance.items()},
            }
            if merged_antenna:
                station_record['antenna'] = merged_antenna
            elif 'antenna_id' in system:
                station_record['antenna'] = {'antenna_id': system['antenna_id']}
                configuration_provenance[system_id]['antenna.antenna_id'] = (
                    f'radio_systems.{system_id}.antenna_id')
            stations[virtual_id] = station_record
            if role == 'receiver':
                if group is not None:
                    member_point_ids = group['point_ids']
                else:
                    member_point_ids = system.get('point_ids', [])
                    if not isinstance(member_point_ids, list) or not member_point_ids:
                        # A single receiver can also be attached through the
                        # existing terrestrial_points.receiver_station_ids field.
                        member_point_ids = [p.id for p in points if virtual_id in p.receiver_station_ids]
                for point_id in member_point_ids:
                    if point_id not in point_ids:
                        raise ScenarioError(f'radio_systems.{system_id} references unknown terrestrial point {point_id!r}')
                    group_point_receivers.setdefault(point_id, []).append(virtual_id)
        if group_point_receivers:
            points = [GroundPoint(p.id, p.longitude_deg, p.latitude_deg, p.height_m,
                                  tuple(dict.fromkeys((*p.receiver_station_ids, *group_point_receivers.get(p.id, [])))),
                                  p.allowed) for p in points]
        satellite_configs = _object_section('satellites')
        for sat_id, sat_config in satellite_configs.items():
            if not isinstance(sat_config, dict):
                raise ScenarioError(f'satellites.{sat_id} must be an object')
            if 'physical_properties' in sat_config and not isinstance(sat_config['physical_properties'], dict):
                raise ScenarioError(f'satellites.{sat_id}.physical_properties must be an object')
            if 'radio_systems' in sat_config and not isinstance(sat_config['radio_systems'], list):
                raise ScenarioError(f'satellites.{sat_id}.radio_systems must be an array')
        antennas = _object_section('antennas')
        propagation = _object_section('propagation')
        clutter = _object_section('clutter')
        monte_carlo = _object_section('monte_carlo')
        study_config = _object_section('study')
        protection = raw.get('protection_criteria', [])
        links = raw.get('links', [])
        if not isinstance(protection, list) or not all(isinstance(x, dict) for x in protection):
            raise ScenarioError('protection_criteria must be an array of objects')
        if not isinstance(links, list) or not all(isinstance(x, dict) for x in links):
            raise ScenarioError('links must be an array of objects')
        return cls(raw, source_path, str((raw.get('scenario') or {}).get('name', 'unnamed')),
                   trajectory, metadata, ledger, body, radius, orientation,
                   str(selection.get('satellite_parent', body)), sat_ids,
                   tuple(points), stations, assignments, allowed, pointing_overrides,
                   groups, selected_group, tuple(dict(x) for x in terrestrial_raw),
                   radio_systems, antennas, propagation, clutter, monte_carlo,
                   tuple(protection), tuple(links), study_config, satellite_configs, station_groups,
                   configuration_provenance)

    def configuration_report(self) -> dict[str, Any]:
        """Return resolved radio settings alongside leaf-level provenance."""
        report = {}
        for system_id, system in self.radio_systems.items():
            station_id = str(system.get('station_id', ''))
            station = self.stations.get(station_id, {})
            role = str(system.get('role', '')).casefold()
            report[system_id] = {
                "station_id": station_id,
                "role": role,
                "radio": dict(station.get(role, {}) or {}),
                "antenna": dict(station.get('antenna', {}) or {}),
                "provenance": dict(self.configuration_provenance.get(system_id, {})),
            }
        return report

    def effective_pointing(self, station_id: str, study=None):
        """Resolve base pointing, then scenario override, then study override."""
        if station_id not in self.stations:
            raise ScenarioError(f'Unknown station ID {station_id!r}')
        antenna = self.stations[station_id].get('antenna', {}) or {}
        base = antenna.get('pointing', antenna.get('boresight'))
        result = None if base is None else dict(base)
        for overrides in (self.pointing_overrides,
                          () if study is None else study.pointing_overrides):
            for override in overrides:
                if station_id in map(str, override.get('station_ids', [])):
                    result = dict(override['pointing'])
        return result

@dataclass(frozen=True)
class StudyRecipe:
    raw: dict[str, Any]
    source_path: Path | None
    name: str
    chunk_frames: int
    seed: int
    service_elevation_min_deg: float
    victim_visibility_min_deg: float
    realizations: int
    assignment_sampling: str
    max_position_quantization_m: float
    pointing_overrides: tuple[dict[str, Any], ...]
    execution_precision: str

    @classmethod
    def from_json(cls, source, *, planet_definition=None):
        raw, path = _read_json(source)
        if raw.get('schema') != 'satellitic.study' or raw.get('schema_version') not in (1, 2):
            raise ScenarioError("Expected schema='satellitic.study', schema_version=1 or 2")
        study, execution = raw.get('study', {}), raw.get('execution', {})
        vis = raw.get('visibility', {})
        chunk, seed = execution.get('chunk_frames', 128), execution.get('seed', 0)
        precision = execution.get('precision', 'auto')
        if precision not in ('auto', 'float32', 'float64'):
            raise ScenarioError("execution.precision must be 'auto', 'float32' or 'float64'")
        mc = execution.get('realizations', 100)
        if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1: raise ScenarioError('chunk_frames must be positive integer')
        if isinstance(seed, bool) or not isinstance(seed, int): raise ScenarioError('seed must be integer')
        if isinstance(mc, bool) or not isinstance(mc, int) or mc < 1: raise ScenarioError('realizations must be positive integer')
        sampling = execution.get('assignment_sampling', 'per_frame')
        max_quant = _number((raw.get('geometry') or {}).get('max_position_quantization_m', 1.0),
                            'geometry.max_position_quantization_m')
        if max_quant <= 0: raise ScenarioError('geometry.max_position_quantization_m must be > 0')
        pointing_overrides = tuple(raw.get('pointing_overrides', []))
        for oi, override in enumerate(pointing_overrides):
            if not isinstance(override, dict) or not override.get('station_ids') or not isinstance(override.get('pointing'), dict):
                raise ScenarioError(f'pointing_overrides[{oi}] requires station_ids and pointing')
        if sampling != 'per_frame': raise ScenarioError("Bootstrap v2 supports assignment_sampling='per_frame'")
        service = _number(vis.get('service_elevation_min_deg'), 'visibility.service_elevation_min_deg')
        victim = _number(vis.get('victim_visibility_min_deg', 0.0), 'visibility.victim_visibility_min_deg')
        if not -90 <= service <= 90 or not -90 <= victim <= 90: raise ScenarioError('Elevation limits must be in [-90,90] degrees')
        return cls(raw, path, str(study.get('name', study.get('id', 'unnamed'))), chunk, seed,
                   service, victim, mc, sampling, max_quant, pointing_overrides, precision)
