"""Read static TRJ1/TRJX trajectories without importing SGP4 or simulator code.

All positions and velocities are read from the simulation trajectory.  The
reader intentionally supports only fixed particle counts and requires stored
positions.  TRJX is parsed as little-endian, as specified by the file format.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import struct
from typing import Iterator

import numpy as np


class TrajectoryError(ValueError):
    """Invalid or unsupported trajectory or sidecar."""


@dataclass(frozen=True)
class TrajectoryBatch:
    frame_start: int
    frame_stop: int
    time_s: np.ndarray
    positions_m: np.ndarray       # (nframe, nparticle, 3), resolved execution dtype
    velocities_m_s: np.ndarray | None  # resolved execution dtype
    masses_kg: np.ndarray | None      # resolved execution dtype
    frame_types: np.ndarray | None
    particle_indices: np.ndarray  # global TRJ particle indices represented on axis 1


class TrajectorySource:
    FLAG_POS = 1 << 0
    FLAG_VEL = 1 << 1
    FLAG_MASS = 1 << 2
    FLAG_TYPE = 1 << 3
    FLAG_DYN = 1 << 4
    FLAG_FLOAT64 = 1 << 5

    def __init__(self, trajectory, metadata=None, ledger=None, *, precision="auto"):
        """Open a trajectory and resolve its execution dtype exactly once.

        ``precision`` is ``"auto"`` (match the on-disk floating-point format),
        ``"float32"`` or ``"float64"``.  The storage dtype remains available
        as ``position_dtype``; ``execution_dtype`` controls arrays yielded by
        ``iter_batches``.  Promoting float32 storage cannot restore precision
        already lost during writing, which is why quantization checks use the
        lower precision of storage and execution.
        """
        if precision not in ("auto", "float32", "float64"):
            raise TrajectoryError("precision must be 'auto', 'float32' or 'float64'")
        self.requested_precision = precision
        self.path = Path(trajectory).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.metadata_path = Path(metadata).expanduser().resolve() if metadata else self.path.with_suffix('.meta.json')
        self.ledger_path = Path(ledger).expanduser().resolve() if ledger else self.path.with_suffix('.ledger.json')
        self.metadata = self._load_json(self.metadata_path, required=False)
        self.ledger = self._load_json(self.ledger_path, required=False)
        self._open_memmap()
        resolved = self.position_dtype.name if precision == "auto" else precision
        self.execution_dtype = np.dtype("<f8" if resolved == "float64" else "<f4")
        self.execution_precision = self.execution_dtype.name
        self.effective_precision_dtype = np.dtype(
            "<f4" if (self.position_dtype.itemsize < 8 or self.execution_dtype.itemsize < 8)
            else "<f8"
        )
        self._load_particle_index()
        self._validate_sidecars()

    @staticmethod
    def _load_json(path: Path, required: bool) -> dict:
        if not path.exists():
            if required:
                raise FileNotFoundError(path)
            return {}
        with path.open('r', encoding='utf-8') as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            raise TrajectoryError(f'Expected JSON object in {path}')
        return obj

    def _open_memmap(self):
        size = self.path.stat().st_size
        with self.path.open('rb') as f:
            magic = f.read(4)
            if magic == b'TRJ1':
                # Legacy TRJ1 uses the original native struct layout.
                header = f.read(16)
                if len(header) != 16:
                    raise TrajectoryError('Truncated TRJ1 header')
                n, nt, dt = struct.unpack('=iid', header)
                if n <= 0 or nt < 0:
                    raise TrajectoryError('Invalid TRJ1 particle/frame count')
                ptypes = np.frombuffer(f.read(n), dtype=np.uint8).copy()
                offset = 4 + 16 + n
                expected = offset + nt * n * 3 * 4
                if size != expected:
                    raise TrajectoryError(f'TRJ1 size mismatch: expected {expected}, found {size}')
                self.version, self.flags = 1, self.FLAG_POS
                self.position_dtype = np.dtype('<f4')
                self.n_particles, self.n_frames, self.dt_frame = int(n), int(nt), float(dt)
                self.particle_types = ptypes
                self.positions = np.memmap(self.path, dtype='<f4', mode='r', offset=offset,
                                           shape=(nt, n, 3))
                self.velocities = self.masses = self.frame_types = None
                return
            if magic != b'TRJX':
                raise TrajectoryError(f'Unknown trajectory magic {magic!r}')
            header = f.read(24)
            if len(header) != 24:
                raise TrajectoryError('Truncated TRJX header')
            version, flags, n, nt, dt = struct.unpack('<iiiid', header)
            if version not in (2, 3):
                raise TrajectoryError(f'Unsupported TRJX version {version}; expected 2 or 3')
            if flags & self.FLAG_DYN:
                raise TrajectoryError('Dynamic particle count (FLAG_DYN) is not supported')
            if not (flags & self.FLAG_POS):
                raise TrajectoryError('TRJX must contain positions (FLAG_POS)')
            if n <= 0 or nt < 0:
                raise TrajectoryError('Invalid TRJX particle/frame count')
            ptypes = np.frombuffer(f.read(n), dtype=np.uint8).copy()
            if ptypes.size != n:
                raise TrajectoryError('Truncated TRJX particle-type table')
            offset = 4 + 24 + n

        self.version, self.flags = int(version), int(flags)
        self.position_dtype = np.dtype('<f8' if version >= 3 and flags & self.FLAG_FLOAT64 else '<f4')
        self.float_dtype = self.position_dtype
        itemsize = self.float_dtype.itemsize
        self.n_particles, self.n_frames, self.dt_frame = int(n), int(nt), float(dt)
        self.particle_types = ptypes
        # Each frame stores its fields consecutively: all positions, then all
        # velocities, masses and optional frame types.  Therefore offsets are
        # within a frame, not offsets to whole-file field blocks.
        stride = n * 3 * itemsize
        if flags & self.FLAG_VEL: stride += n * 3 * itemsize
        if flags & self.FLAG_MASS: stride += n * itemsize
        if flags & self.FLAG_TYPE: stride += n
        expected = offset + nt * stride
        if size != expected:
            raise TrajectoryError(f'TRJX size mismatch: expected {expected}, found {size}')
        raw = np.memmap(self.path, dtype=np.uint8, mode='r', offset=offset,
                        shape=(nt, stride))
        cursor = 0
        self.positions = self._field_view(raw, cursor, self.float_dtype, (n, 3))
        cursor += n * 3 * itemsize
        self.velocities = None
        self.masses = None
        self.frame_types = None
        if flags & self.FLAG_VEL:
            self.velocities = self._field_view(raw, cursor, self.float_dtype, (n, 3))
            cursor += n * 3 * itemsize
        if flags & self.FLAG_MASS:
            self.masses = self._field_view(raw, cursor, self.float_dtype, (n,))
            cursor += n * itemsize
        if flags & self.FLAG_TYPE:
            self.frame_types = self._field_view(raw, cursor, 'u1', (n,))
            cursor += n
        if not np.isfinite(self.dt_frame) or self.dt_frame <= 0:
            raise TrajectoryError('dt_frame must be positive and finite')

    @staticmethod
    def _field_view(raw, byte_offset, dtype, per_frame_shape):
        """Return a zero-copy view with an explicit per-frame byte stride."""
        dtype = np.dtype(dtype)
        shape = tuple(per_frame_shape)
        if len(shape) == 1:
            inner_strides = (dtype.itemsize,)
        elif len(shape) == 2:
            inner_strides = (shape[1] * dtype.itemsize, dtype.itemsize)
        else:
            raise TrajectoryError("Unsupported trajectory field rank")
        return np.ndarray(
            shape=(raw.shape[0],) + shape,
            dtype=dtype,
            buffer=raw,
            offset=byte_offset,
            strides=(raw.strides[0],) + inner_strides,
        )

    def _load_particle_index(self):
        """Merge ledger and metadata particle records by trajectory index.

        The ledger is authoritative for topology and physical properties; the
        metadata sidecar can contribute identifiers or simulator annotations
        absent from the ledger.  Trajectory indices remain the canonical key.
        """
        ledger_particles = self.ledger.get('particles') or []
        metadata_particles = self.metadata.get('particles') or []
        merged = {}
        for label, records in (('metadata', metadata_particles), ('ledger', ledger_particles)):
            if records and len(records) != self.n_particles:
                raise TrajectoryError(f'{label} particle list length does not match trajectory')
            for record in records:
                if not isinstance(record, dict) or 'index' not in record:
                    raise TrajectoryError(f'{label} particle records require an index')
                idx = int(record['index'])
                if not 0 <= idx < self.n_particles:
                    raise TrajectoryError(f'Invalid {label} particle index {idx}')
                merged.setdefault(idx, {}).update(record)
        self.particles = [merged.get(i, {'index': i}) for i in range(self.n_particles)]
        self.particle_ids = {}
        for p in self.particles:
            idx = int(p['index'])
            for value in (p.get('name'), p.get('id')):
                if value is None:
                    continue
                key = str(value)
                prior = self.particle_ids.get(key)
                if prior is not None and prior != idx:
                    raise TrajectoryError(f'Duplicate particle identifier {key!r}')
                self.particle_ids[key] = idx

    def _validate_sidecars(self):
        for label, obj in (('metadata', self.metadata), ('ledger', self.ledger)):
            count = obj.get('particle_count')
            if count is not None and int(count) != self.n_particles:
                raise TrajectoryError(f'{label} particle_count does not match trajectory')
        units = self.ledger.get('units', {})
        if units and units.get('position') != 'm':
            raise TrajectoryError("Ledger position unit must be 'm'")
        # Validate topology indices once. Group resolution must never silently
        # reinterpret a ledger-local/order index as a TRJ column index.
        topology = self.ledger.get('interaction_ledger', {}).get('satellite_parent_links', [])
        if topology is not None and not isinstance(topology, list):
            raise TrajectoryError('interaction_ledger.satellite_parent_links must be an array')
        for link in topology or []:
            if not isinstance(link, dict) or 'parent_name' not in link:
                raise TrajectoryError('Each satellite-parent link requires parent_name')
            parent_name = str(link['parent_name'])
            if parent_name not in self.particle_ids:
                raise TrajectoryError(
                    f"Ledger parent {parent_name!r} has no matching particle in the TRJ/sidecars"
                )
            if 'parent_index' in link and int(link['parent_index']) != self.particle_ids[parent_name]:
                raise TrajectoryError(
                    f"Ledger parent_index for {parent_name!r} does not match its TRJ particle index"
                )
            if 'parent_index' in link and not 0 <= int(link['parent_index']) < self.n_particles:
                raise TrajectoryError(f'Invalid parent_index in satellite-parent link for {parent_name!r}')
            children = link.get('satellite_indices', [])
            if not isinstance(children, list):
                raise TrajectoryError(f'satellite_indices for {parent_name!r} must be an array')
            for child in children:
                idx = int(child)
                if not 0 <= idx < self.n_particles:
                    raise TrajectoryError(
                        f'Invalid satellite TRJ particle index {idx} in parent link {parent_name!r}'
                    )

    def estimate_relative_position_quantization_m(self, absolute_positions) -> float:
        """Estimate subtraction resolution from the stored floating-point dtype."""
        values = np.asarray(absolute_positions)
        scale = float(np.max(np.abs(values))) if values.size else 0.0
        if self.effective_precision_dtype == np.dtype('<f4'):
            ulp = float(np.spacing(np.float32(scale))) if scale else float(np.finfo(np.float32).tiny)
        else:
            ulp = float(np.spacing(np.float64(scale))) if scale else float(np.finfo(np.float64).tiny)
        # Conservative estimate for quantization of both absolute vectors.
        return 2.0 * np.sqrt(3.0) * abs(ulp)

    def iter_batches(self, chunk_frames: int = 128, *, particle_indices=None) -> Iterator[TrajectoryBatch]:
        """Yield frame batches, optionally reading only selected TRJ particle columns.

        ``particle_indices`` always refers to global particle indices in the TRJ
        header.  When supplied, the particle axis of each returned field follows
        exactly that order and ``batch.particle_indices`` records the mapping.
        This prevents callers from confusing local subset offsets with global
        trajectory indices and avoids materialising unrelated particle columns.
        """
        if isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int) or chunk_frames < 1:
            raise ValueError('chunk_frames must be a positive integer')
        if particle_indices is None:
            indices = np.arange(self.n_particles, dtype=np.int64)
        else:
            raw = np.asarray(particle_indices)
            if raw.ndim != 1 or raw.dtype.kind not in 'iu':
                raise ValueError('particle_indices must be a one-dimensional integer array')
            indices = raw.astype(np.int64, copy=False)
            if indices.size == 0:
                raise ValueError('particle_indices cannot be empty')
            if np.any(indices < 0) or np.any(indices >= self.n_particles):
                raise IndexError('particle_indices contains an index outside the TRJ particle axis')
            if np.unique(indices).size != indices.size:
                raise ValueError('particle_indices must not contain duplicates')
        for start in range(0, self.n_frames, chunk_frames):
            stop = min(start + chunk_frames, self.n_frames)
            sl = slice(start, stop)
            # Slice frames first (a memmap view), then gather only requested
            # columns. The returned dense batch is O(T * selected_particles),
            # not O(T * all_particles).
            positions = self.positions[sl][:, indices, :]
            velocities = None if self.velocities is None else self.velocities[sl][:, indices, :]
            masses = None if self.masses is None else self.masses[sl][:, indices]
            frame_types = None if self.frame_types is None else self.frame_types[sl][:, indices]
            yield TrajectoryBatch(
                start, stop,
                np.arange(start, stop, dtype=np.float64) * self.dt_frame,
                np.asarray(positions, dtype=self.execution_dtype),
                None if velocities is None else np.asarray(velocities, dtype=self.execution_dtype),
                None if masses is None else np.asarray(masses, dtype=self.execution_dtype),
                None if frame_types is None else np.asarray(frame_types),
                indices.copy(),
            )

    def particle_index(self, identifier: str) -> int:
        try:
            return self.particle_ids[str(identifier)]
        except KeyError as exc:
            raise TrajectoryError(f"Particle {identifier!r} not found in ledger/metadata") from exc

    def selected_satellite_indices(self, parent_name: str, satellite_ids=()) -> np.ndarray:
        links = self.ledger.get('interaction_ledger', {}).get('satellite_parent_links', [])
        parent_links = [x for x in links if str(x.get('parent_name')) == str(parent_name)]
        if not parent_links:
            raise TrajectoryError(f'No satellite-parent link for {parent_name!r}')
        available = {int(i) for link in parent_links for i in link.get('satellite_indices', [])}
        if not satellite_ids:
            return np.asarray(sorted(available), dtype=np.int64)
        indices = []
        for sat_id in satellite_ids:
            idx = self.particle_index(sat_id)
            if idx not in available:
                raise TrajectoryError(f'{sat_id!r} is not a satellite of {parent_name!r}')
            indices.append(idx)
        return np.asarray(indices, dtype=np.int64)

    def primary_body_index(self, body_name: str) -> int:
        return self.particle_index(body_name)

    def _particle_type_id(self, index: int):
        """Return sidecar type_id, falling back to the TRJ header type table."""
        value = self.particles[index].get('type_id')
        if value is not None:
            return int(value)
        return int(self.particle_types[index])

    def resolve_satellite_group(self, group: dict) -> np.ndarray:
        """Resolve a declarative satellite-group selector against sidecars.

        Supported selectors: parent, ids, types, type_ids, include, exclude,
        ``where`` (exact equality against merged particle-record fields),
        ``name_contains`` (case-insensitive substring), and ``name_prefix``.
        Parent membership comes from the ledger interaction topology.
        """
        if not isinstance(group, dict):
            raise TrajectoryError('Satellite group must be an object')
        selection = group.get('selection', group)
        if not isinstance(selection, dict):
            raise TrajectoryError('Satellite group selection must be an object')
        candidates = set(range(self.n_particles))
        parent = selection.get('parent')
        if parent is not None:
            links = self.ledger.get('interaction_ledger', {}).get('satellite_parent_links', [])
            parent_links = [x for x in links if str(x.get('parent_name')) == str(parent)]
            if not parent_links:
                raise TrajectoryError(f'No satellite-parent link for group parent {parent!r}')
            parent_particle_index = self.particle_ids.get(str(parent))
            if parent_particle_index is None:
                raise TrajectoryError(
                    f'Group parent {parent!r} has a ledger link but no matching TRJ particle identifier'
                )
            parent_indices = {int(link['parent_index']) for link in parent_links if 'parent_index' in link}
            if parent_indices and parent_indices != {parent_particle_index}:
                raise TrajectoryError(f'Ledger parent index mismatch for {parent!r}')
            candidates &= {int(i) for link in parent_links for i in link.get('satellite_indices', [])}
        ids = selection.get('ids')
        if ids is not None:
            if not isinstance(ids, list):
                raise TrajectoryError('Satellite group selection.ids must be an array')
            try:
                candidates &= {self.particle_index(str(x)) for x in ids}
            except TrajectoryError:
                raise
        types = selection.get('types')
        if types is not None:
            if not isinstance(types, list):
                raise TrajectoryError('Satellite group selection.types must be an array')
            wanted = {str(x).casefold() for x in types}
            candidates &= {i for i, p in enumerate(self.particles)
                           if str(p.get('type', '')).casefold() in wanted}
        type_ids = selection.get('type_ids')
        if type_ids is not None:
            if not isinstance(type_ids, list):
                raise TrajectoryError('Satellite group selection.type_ids must be an array')
            wanted_ids = {int(x) for x in type_ids}
            candidates &= {i for i in range(self.n_particles)
                           if self._particle_type_id(i) in wanted_ids}
        where = selection.get('where', {})
        if not isinstance(where, dict):
            raise TrajectoryError('Satellite group selection.where must be an object')
        for key, expected in where.items():
            candidates &= {i for i, p in enumerate(self.particles) if p.get(key) == expected}
        name_prefix = selection.get('name_prefix')
        if name_prefix is not None:
            if not isinstance(name_prefix, str) or not name_prefix:
                raise TrajectoryError('Satellite group selection.name_prefix must be a non-empty string')
            prefix = name_prefix.casefold()
            candidates &= {i for i, particle in enumerate(self.particles)
                           if str(particle.get('name', particle.get('id', ''))).casefold().startswith(prefix)}
        name_tags = selection.get('name_contains')
        if name_tags is not None:
            if isinstance(name_tags, str):
                name_tags = [name_tags]
            if (not isinstance(name_tags, list) or not name_tags
                    or any(not isinstance(tag, str) or not tag.strip() for tag in name_tags)):
                raise TrajectoryError(
                    'Satellite group selection.name_contains must be a non-empty string or array of strings'
                )
            tags = tuple(tag.casefold() for tag in name_tags)
            candidates &= {i for i, particle in enumerate(self.particles)
                           if any(tag in str(particle.get('name', '')).casefold() for tag in tags)}
        include = selection.get('include', [])
        exclude = selection.get('exclude', [])
        for key, values in (('include', include), ('exclude', exclude)):
            if not isinstance(values, list):
                raise TrajectoryError(f'Satellite group selection.{key} must be an array')
        candidates |= {self.particle_index(str(x)) for x in include}
        # Include is an additive convenience, not a way to bypass the group
        # predicates. Re-apply all declarative constraints before exclusions.
        if parent is not None:
            candidates &= {int(i) for link in parent_links for i in link.get('satellite_indices', [])}
        if ids is not None:
            candidates &= {self.particle_index(str(x)) for x in ids}
        if types is not None:
            candidates &= {i for i, p in enumerate(self.particles)
                           if str(p.get('type', '')).casefold() in wanted}
        if type_ids is not None:
            candidates &= {i for i in range(self.n_particles)
                           if self._particle_type_id(i) in wanted_ids}
        for key, expected in where.items():
            candidates &= {i for i, p in enumerate(self.particles) if p.get(key) == expected}
        if name_prefix is not None:
            candidates &= {i for i, particle in enumerate(self.particles)
                           if str(particle.get('name', particle.get('id', ''))).casefold().startswith(prefix)}
        if name_tags is not None:
            candidates &= {i for i, particle in enumerate(self.particles)
                           if any(tag in str(particle.get('name', '')).casefold() for tag in tags)}
        candidates -= {self.particle_index(str(x)) for x in exclude}
        # A group must resolve to satellites, not the primary body or moons.
        candidates = {i for i in candidates
                      if str(self.particles[i].get('type', '')).casefold() == 'satellite'
                      or self._particle_type_id(i) == 3}
        return np.asarray(sorted(candidates), dtype=np.int64)

    def sidecar_summary(self) -> dict:
        """Small deterministic inventory useful for preflight validation."""
        type_counts = {}
        for particle in self.particles:
            kind = str(particle.get('type', 'unknown'))
            type_counts[kind] = type_counts.get(kind, 0) + 1
        links = self.ledger.get('interaction_ledger', {}).get('satellite_parent_links', [])
        return {
            'trajectory': str(self.path),
            'format_version': self.version,
            'particle_count': self.n_particles,
            'frame_count': self.n_frames,
            'frame_interval_s': self.dt_frame,
            'storage_precision': self.position_dtype.name,
            'metadata_loaded': bool(self.metadata),
            'ledger_loaded': bool(self.ledger),
            'particle_type_counts': type_counts,
            'satellite_parents': [str(x.get('parent_name')) for x in links],
        }
