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
        particles = self.ledger.get('particles') or self.metadata.get('particles') or []
        self.particles = particles
        self.particle_ids = {}
        if particles:
            if len(particles) != self.n_particles:
                raise TrajectoryError('Sidecar particle list length does not match trajectory')
            for p in particles:
                idx = int(p['index'])
                if not 0 <= idx < self.n_particles:
                    raise TrajectoryError(f'Invalid particle index {idx}')
                name = p.get('name', p.get('id'))
                if name is not None:
                    key = str(name)
                    if key in self.particle_ids:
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

    def iter_batches(self, chunk_frames: int = 128) -> Iterator[TrajectoryBatch]:
        if isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int) or chunk_frames < 1:
            raise ValueError('chunk_frames must be a positive integer')
        for start in range(0, self.n_frames, chunk_frames):
            stop = min(start + chunk_frames, self.n_frames)
            sl = slice(start, stop)
            yield TrajectoryBatch(
                start, stop,
                np.arange(start, stop, dtype=np.float64) * self.dt_frame,
                np.asarray(self.positions[sl], dtype=self.execution_dtype),
                None if self.velocities is None else np.asarray(self.velocities[sl], dtype=self.execution_dtype),
                None if self.masses is None else np.asarray(self.masses[sl], dtype=self.execution_dtype),
                None if self.frame_types is None else self.frame_types[sl],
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
