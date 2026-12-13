lic_ = """
   Copyright 2026 Richard Tjörnhammar

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""
from .init import *
import numpy as np
from datetime import datetime
import struct
import json
import os
from .constants import celestial_types, bUseJax

try:
    import jax
    import jax.numpy as jnp
except (ImportError, OSError):
    jax = None
    jnp = np

# Historical callers use both names in the Monte-Carlo reader helpers.
numpy = np

TYPE_PLANET     = celestial_types['Planet']
TYPE_STAR       = celestial_types['Star']
TYPE_MOON       = celestial_types['Moon']
TYPE_SATELLITE  = celestial_types['Satellit']
TYPE_OTHER      = celestial_types['Other']
TYPE_DEBRIS     = celestial_types['Debris']

class TrajectoryManagerLegacy:
    def __init__(self, filename, particle_types, dt_frame):
        import pickle as pwrite
        self.pwrite_    = pwrite
        self.filename_  = filename
        self.f          = open( self.filename_ , "wb" )

        particle_type   = np.asarray(particle_types, dtype=np.uint8)
        self.N          = particle_type.size
        self.dt_frame   = dt_frame
        self.N_steps_written = 0

        # ---- header ----
        self.f.write(b"TRJ1")

        # Placeholder N_steps = 0
        self.f.write(struct.pack("iid", self.N, 0, dt_frame))
        self.f.write(particle_type.tobytes())

    def write_step(self, r_np):
        r32 = np.asarray(r_np, dtype=np.float32, order="C")
        self.f.write(r32.tobytes())
        self.N_steps_written += 1

    def write_cdp( self, run_system ) :
        # Output some celestial dynamics parameters
        # and initial state
        # Needs a read/load function later...
        # state_var = pickle.load(f)
        #
        ofile = open(self.filename_.replace('.trj','.cdp'),'wb')
        self.pwrite_.dump( run_system.phase_state(), ofile )
        if run_system.satellites_object is not None :
            self.pwrite_.dump( run_system.ledger.satellites_objects , file=ofile )
        ofile.close()


    def close(self):
        # Seek back and update N_steps
        self.f.seek(4)  # after magic
        self.f.write(struct.pack("iid",
                             self.N,
                             self.N_steps_written,
                             self.dt_frame))
        self.f.close()
        
    def read_trj(self,traj_file) :
        with open(traj_file, "rb") as f:
            magic = f.read(4)
            assert magic == b"TRJ1"

            N, Nt, dt_frame = struct.unpack("iid", f.read(8))

            particle_type = np.frombuffer(
                f.read(N), dtype=np.uint8
            )
            data = np.frombuffer(f.read(), dtype=np.float32)
            traj = data.reshape(Nt, N, 3)
        
        print("""position of particle i at timestep t in : traj[t, i]
planets = traj[:, particle_type == TYPE_PLANET]
sats    = traj[:, particle_type == TYPE_SATELLITE]""" )
        return traj, particle_type, dt_frame ,N ,Nt

    def read_trj_memmap( self, filename, N=None ) :
        f = open(filename, "rb")
        magic = f.read(4)
        assert magic == b"TRJ1"

        N_, Nt, dt = struct.unpack("iid", f.read(16))
        if N is None :
            N = N_

        particle_type = np.frombuffer(f.read(N), dtype=np.uint8)

        offset = 4 + 16 + N
        traj = np.memmap(
            filename,
            dtype=np.float32,
            mode="r",
            offset=offset,
            shape=(Nt, N, 3)
        )

        return traj, particle_type, dt, N, Nt


class TrajectoryManager:

    # ---- format constants ----
    MAGIC_V1 = b"TRJ1"   # legacy
    MAGIC_VX = b"TRJX"   # new

    FLAG_POS  = 1 << 0
    FLAG_VEL  = 1 << 1
    FLAG_MASS = 1 << 2
    FLAG_TYPE = 1 << 3
    FLAG_DYN  = 1 << 4
    # TRJX v3: all floating-point frame fields (positions, velocities, masses)
    # use little-endian float64 when this flag is set; otherwise float32.
    FLAG_FLOAT64 = 1 << 5

    def __init__(self, filename, particle_types=None, dt_frame=1.0,
                 version=3, flags=None, dynamic=False, precision="float64",
                 particle_names=None, metadata=None):
        import pickle as pwrite
        self.pwrite_    = pwrite

        self.filename_ = filename
        # A manager constructed without a particle table is a reader unless
        # dynamic=True explicitly requests a dynamic-particle writer.  This
        # avoids truncating an existing trajectory before open_for_read().
        self._read_mode = particle_types is None and not dynamic
        self.f = None

        # Sidecar metadata is deliberately kept outside the binary trajectory.
        # Names can be supplied explicitly or captured by write_cdp().
        self.particle_names = (
            None if particle_names is None else [str(x) for x in particle_names]
        )
        self.metadata = dict(metadata or {})
        self._metadata_written = False

        self.version = int(version)
        self.dt_frame = dt_frame
        if self.version not in (1, 2, 3):
            raise ValueError("Trajectory version must be 1, 2 or 3")
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be 'float32' or 'float64'")
        if self.version == 2 and precision == "float64":
            # v2 has no dtype marker and is defined as float32.
            precision = "float32"
        if self.version == 1:
            precision = "float32"
        self.precision = precision
        self.float_dtype = np.dtype("<f8" if precision == "float64" else "<f4")
        self.N_steps_written = 0
        self.bUseJax = bUseJax
        if self._read_mode:
            return
        self.f = open(filename, "wb")

        if self.version == 1:
            # ---- legacy mode ----
            self.N = len(particle_types)
            self.flags = self.FLAG_POS

            self.f.write(self.MAGIC_V1)
            self.f.write(struct.pack("iid", self.N, 0, dt_frame))

            pt = np.asarray(particle_types, dtype=np.uint8)
            self._initial_particle_types = pt.copy()
            self.f.write(pt.tobytes())

        else:
            # ---- new format ----
            self.f.write(self.MAGIC_VX)

            if flags is None:
                flags = self.FLAG_POS

            if dynamic:
                flags |= self.FLAG_DYN
                self.N = -1
            else:
                self.N = len(particle_types)

            if self.version >= 3:
                if self.precision == "float64":
                    flags |= self.FLAG_FLOAT64
                else:
                    flags &= ~self.FLAG_FLOAT64
            elif flags & self.FLAG_FLOAT64:
                raise ValueError("FLAG_FLOAT64 is only valid for TRJX v3")

            self.flags = flags

            Nt_placeholder = 0

            self.f.write(struct.pack(
                "iiiid",
                int(version),
                int(flags),
                int(self.N),
                int(Nt_placeholder),
                float(dt_frame)
            ))

            if not dynamic and particle_types is not None:
                pt = np.asarray(particle_types, dtype=np.uint8)
                self._initial_particle_types = pt.copy()
                self.f.write(pt.tobytes())

    def open_for_read(self):
        """Open TRJ1 or TRJX v2/v3 using memory-mapped frame fields."""
        self.f = open(self.filename_, "rb")
        magic = self.f.read(4)

        if magic == self.MAGIC_V1:
            self.version = 1
            self.N, self.Nt, self.dt_frame = struct.unpack("iid", self.f.read(16))
            self.flags = self.FLAG_POS
            self.particle_types = np.frombuffer(self.f.read(self.N), dtype=np.uint8)
            self.offset = self.f.tell()
            self.float_dtype = np.dtype("<f4")
            self.positions = np.memmap(
                self.filename_, dtype=self.float_dtype, mode="r",
                offset=self.offset, shape=(self.Nt, self.N, 3)
            )
            self.velocities = self.masses = self.frame_types = None
            self.data = self.positions
            return self

        if magic != self.MAGIC_VX:
            raise ValueError("Unknown trajectory format")

        self.version, self.flags, self.N, self.Nt, self.dt_frame = struct.unpack(
            "<iiiid", self.f.read(24)
        )
        if self.version not in (2, 3):
            raise ValueError(f"Unsupported TRJX version {self.version}")
        if self.flags & self.FLAG_DYN:
            raise ValueError("Dynamic particle count is not supported by memmap reader")
        self.particle_types = np.frombuffer(self.f.read(self.N), dtype=np.uint8)
        self.offset = self.f.tell()
        self.float_dtype = np.dtype(
            "<f8" if self.version >= 3 and self.flags & self.FLAG_FLOAT64 else "<f4"
        )
        itemsize = self.float_dtype.itemsize
        stride = self.N * 3 * itemsize
        if self.flags & self.FLAG_VEL:
            stride += self.N * 3 * itemsize
        if self.flags & self.FLAG_MASS:
            stride += self.N * itemsize
        if self.flags & self.FLAG_TYPE:
            stride += self.N
        raw = np.memmap(
            self.filename_, dtype=np.uint8, mode="r", offset=self.offset,
            shape=(self.Nt, stride)
        )
        cursor = 0
        self.positions = self._view_frame_field(raw, cursor, self.float_dtype, (self.N, 3))
        cursor += self.N * 3 * itemsize
        self.velocities = None
        self.masses = None
        self.frame_types = None
        if self.flags & self.FLAG_VEL:
            self.velocities = self._view_frame_field(raw, cursor, self.float_dtype, (self.N, 3))
            cursor += self.N * 3 * itemsize
        if self.flags & self.FLAG_MASS:
            self.masses = self._view_frame_field(raw, cursor, self.float_dtype, (self.N,))
            cursor += self.N * itemsize
        if self.flags & self.FLAG_TYPE:
            self.frame_types = self._view_frame_field(raw, cursor, np.dtype("u1"), (self.N,))
        self.data = self.positions
        return self

    @staticmethod
    def _view_frame_field(raw, byte_offset, dtype, shape_per_frame):
        """Create a zero-copy view while respecting each frame's byte stride."""
        dtype = np.dtype(dtype)
        shape_per_frame = tuple(shape_per_frame)
        if len(shape_per_frame) == 1:
            inner_strides = (dtype.itemsize,)
        elif len(shape_per_frame) == 2:
            inner_strides = (shape_per_frame[1] * dtype.itemsize, dtype.itemsize)
        else:
            raise ValueError("Unsupported trajectory field rank")
        return np.ndarray(
            shape=(raw.shape[0],) + shape_per_frame,
            dtype=dtype,
            buffer=raw,
            offset=byte_offset,
            strides=(raw.strides[0],) + inner_strides,
        )

    def get_frame(self, t, field="pos"):
        if field in ("pos", "positions", "r"):
            return self.positions[t]
        if field in ("vel", "velocities", "v") and self.velocities is not None:
            return self.velocities[t]
        if field in ("mass", "masses", "m") and self.masses is not None:
            return self.masses[t]
        if field in ("type", "types") and self.frame_types is not None:
            return self.frame_types[t]
        raise ValueError("Field not available")

    def get_frame_batch(self, indices):
        frames = [self.get_frame(int(t)) for t in indices]
        return np.stack(frames)

    def get_frame_jax(self, t):
        # Preserve the stored precision; JAX x64 is enabled by satellitic.constants.
        return jnp.asarray(self.get_frame(t))

    def get_frame_batch_jax(self, indices):
        return jnp.asarray(self.get_frame_batch(indices))

    def sample_frames(self, key, batch_size):
        Nt = self.Nt
        if bUseJax:
            idx = jax.random.randint(key, (batch_size,), 0, Nt)
        else:
            idx = numpy.random.randint(0, Nt,(batch_size,))
        return self.get_frame_batch_jax(idx)

    def get_sat_subset(self, t, indices):
        return self.data[t, indices, :3]

    def precompute_masks(self, type_id):
        if not hasattr(self, "particle_types"):
            return None
        return np.where(self.particle_types == type_id)[0]

    def iter_frames(self, step=1):
        for t in range(0, self.Nt, step):
            yield self.get_frame(t)

    #
    # Description
    #
    def description(self):
       desc_= """

# For canonical simulations you can define:
tm = TrajectoryManager(
    "sim.trj",
    particle_types=types,
    dt_frame=1.0,
    version=3,
    precision="float64",
    flags=(
        TrajectoryManager.FLAG_POS |
        TrajectoryManager.FLAG_VEL |
        TrajectoryManager.FLAG_MASS
    )
)

# For grand canonical simulations you can specify:
tm = TrajectoryManager(
    "dyn.trj",
    dt_frame=1.0,
    version=3,
    precision="float64",
    flags=TrajectoryManager.FLAG_POS | TrajectoryManager.FLAG_TYPE,
    dynamic=True
)

minimal write functional
tm.write_step(r, types=types_step)

# For reading in a JAX MonteCarlo loop :

reader = TrajectoryManager("file.trj")
reader.open_for_read()

gs_pos = latlon_to_ecef(lat, lon)

key = jax.random.PRNGKey(0)

for i in range(Nmc):

    key, sub = jax.random.split(key)

    # Read operation here
    sat_pos = reader.sample_frames(sub, batch_size=8)

    IN = jax.vmap(snapshot_kernel, in_axes=(None,0,None,None))(
        gs_pos, sat_pos, eirp, noise
    ) 

       """
    # --------------------------------------------------
    # WRITE
    # --------------------------------------------------
    def write_step(self, r, v=None, m=None, types=None):
        f = self.f

        if self.version == 1:
            r32 = np.asarray(r, dtype=np.float32, order="C")
            f.write(r32.tobytes())
            self.N_steps_written += 1
            return

        dtype = self.float_dtype
        r = np.asarray(r, dtype=dtype, order="C")
        if r.ndim != 2 or r.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")

        if self.flags & self.FLAG_DYN:
            N = r.shape[0]
            f.write(struct.pack("<i", N))
        else:
            N = self.N
            if r.shape[0] != N:
                raise ValueError(f"Expected {N} particle positions, received {r.shape[0]}")

        f.write(r.tobytes(order="C"))

        if self.flags & self.FLAG_VEL:
            if v is None:
                raise ValueError("Velocity output is enabled but no velocities were supplied")
            v = np.asarray(v, dtype=dtype, order="C")
            if v.shape != (N, 3):
                raise ValueError(f"velocities must have shape ({N}, 3)")
            f.write(v.tobytes(order="C"))

        if self.flags & self.FLAG_MASS:
            if m is None:
                raise ValueError("Mass output is enabled but no masses were supplied")
            m = np.asarray(m, dtype=dtype, order="C")
            if m.shape != (N,):
                raise ValueError(f"masses must have shape ({N},)")
            f.write(m.tobytes(order="C"))

        if self.flags & self.FLAG_TYPE:
            if types is None:
                raise ValueError("Per-frame type output is enabled but no types were supplied")
            t = np.asarray(types, dtype=np.uint8, order="C")
            if t.shape != (N,):
                raise ValueError(f"types must have shape ({N},)")
            f.write(t.tobytes(order="C"))

        self.N_steps_written += 1

    def write_batch(self, r, v=None, m=None, types=None):
        """Write several static-particle frames with one buffered file write.

        The batch layout is byte-for-byte identical to repeated ``write_step``
        calls.  Inputs are host arrays; device-to-host transfer should be
        performed once by the simulator before calling this method.
        """
        dtype = self.float_dtype
        positions = np.asarray(r, dtype=dtype, order="C")
        if positions.ndim != 3 or positions.shape[2] != 3:
            raise ValueError("batched positions must have shape (frames, N, 3)")
        n_frames, n_particles, _ = positions.shape
        if n_frames == 0:
            return

        # Dynamic TRJX stores a particle count before every frame.  Retain the
        # established per-frame writer for this less common format.
        if self.flags & self.FLAG_DYN:
            if self.version == 1:
                raise ValueError("TRJ1 does not support dynamic particle counts")
            velocities = None if v is None else np.asarray(v)
            masses = None if m is None else np.asarray(m)
            frame_types = None if types is None else np.asarray(types)
            for i in range(n_frames):
                mi = masses if masses is None or masses.ndim == 1 else masses[i]
                ti = frame_types if frame_types is None or frame_types.ndim == 1 else frame_types[i]
                self.write_step(
                    positions[i],
                    None if velocities is None else velocities[i],
                    mi,
                    ti,
                )
            return

        if n_particles != self.N:
            raise ValueError(
                f"Expected {self.N} particle positions per frame, received {n_particles}"
            )

        if self.version == 1:
            self.f.write(np.asarray(positions, dtype=np.float32, order="C").tobytes())
            self.N_steps_written += n_frames
            return

        velocities = None
        if self.flags & self.FLAG_VEL:
            if v is None:
                raise ValueError("Velocity output is enabled but no velocities were supplied")
            velocities = np.asarray(v, dtype=dtype, order="C")
            if velocities.shape != (n_frames, n_particles, 3):
                raise ValueError(
                    f"batched velocities must have shape ({n_frames}, {n_particles}, 3)"
                )

        masses = None
        if self.flags & self.FLAG_MASS:
            if m is None:
                raise ValueError("Mass output is enabled but no masses were supplied")
            masses = np.asarray(m, dtype=dtype, order="C")
            if masses.shape == (n_particles,):
                pass
            elif masses.shape != (n_frames, n_particles):
                raise ValueError(
                    f"masses must have shape ({n_particles},) or "
                    f"({n_frames}, {n_particles})"
                )

        frame_types = None
        if self.flags & self.FLAG_TYPE:
            if types is None:
                raise ValueError("Per-frame type output is enabled but no types were supplied")
            frame_types = np.asarray(types, dtype=np.uint8, order="C")
            if frame_types.shape != (n_frames, n_particles):
                raise ValueError(
                    f"batched types must have shape ({n_frames}, {n_particles})"
                )

        itemsize = dtype.itemsize
        position_bytes = n_particles * 3 * itemsize
        velocity_bytes = position_bytes if velocities is not None else 0
        mass_bytes = n_particles * itemsize if masses is not None else 0
        type_bytes = n_particles if frame_types is not None else 0
        frame_stride = position_bytes + velocity_bytes + mass_bytes + type_bytes

        # Build the existing frame-interleaved TRJX layout in one contiguous
        # buffer: positions, optional velocities, masses and types per frame.
        payload = bytearray(n_frames * frame_stride)
        position_view = np.ndarray(
            (n_frames, n_particles, 3), dtype=dtype, buffer=payload,
            offset=0,
            strides=(frame_stride, 3 * itemsize, itemsize),
        )
        position_view[...] = positions
        offset = position_bytes

        if velocities is not None:
            velocity_view = np.ndarray(
                (n_frames, n_particles, 3), dtype=dtype, buffer=payload,
                offset=offset,
                strides=(frame_stride, 3 * itemsize, itemsize),
            )
            velocity_view[...] = velocities
            offset += velocity_bytes

        if masses is not None:
            mass_view = np.ndarray(
                (n_frames, n_particles), dtype=dtype, buffer=payload,
                offset=offset,
                strides=(frame_stride, itemsize),
            )
            if masses.ndim == 1:
                mass_view[...] = masses[None, :]
            else:
                mass_view[...] = masses
            offset += mass_bytes

        if frame_types is not None:
            type_view = np.ndarray(
                (n_frames, n_particles), dtype=np.uint8, buffer=payload,
                offset=offset,
                strides=(frame_stride, 1),
            )
            type_view[...] = frame_types

        self.f.write(payload)
        self.N_steps_written += n_frames

    def _metadata_filename(self):
        """Return the JSON sidecar path corresponding to this trajectory."""
        root, _ = os.path.splitext(self.filename_)
        return root + ".meta.json"

    def _capture_particle_metadata(self, run_system):
        """Capture stable particle names/types from the existing run system."""
        try:
            phase = run_system.phase_state()
        except Exception:
            return

        # Starsystem.phase_state() returns r, v, m, types, names.
        if isinstance(phase, (tuple, list)) and len(phase) >= 5:
            phase_types, phase_names = phase[3], phase[4]
            if self.particle_names is None and phase_names is not None:
                self.particle_names = [str(x) for x in np.asarray(phase_names).tolist()]
            if phase_types is not None:
                self._phase_particle_types = np.asarray(phase_types, dtype=np.uint8).tolist()

    def _write_metadata(self):
        """Write compact, human-readable metadata without touching the TRJ file."""
        type_names = {int(value): str(key) for key, value in celestial_types.items()}
        particle_types = getattr(self, "particle_types", None)
        # The static type vector is also available as the constructor argument;
        # keep a copy for the sidecar (the TRJ header remains authoritative).
        if particle_types is None:
            particle_types = getattr(self, "_initial_particle_types", None)
        if particle_types is None:
            particle_types = getattr(self, "_phase_particle_types", None)

        if particle_types is not None:
            particle_types = [int(x) for x in np.asarray(particle_types).tolist()]

        n_particles = self.N if self.N >= 0 else None
        particles = None
        if n_particles is not None and (self.particle_names is not None or particle_types is not None):
            particles = []
            for i in range(n_particles):
                item = {"index": i}
                if self.particle_names is not None and i < len(self.particle_names):
                    item["id"] = self.particle_names[i]
                if particle_types is not None and i < len(particle_types):
                    type_id = particle_types[i]
                    item["type_id"] = type_id
                    item["type"] = type_names.get(type_id, "unknown")
                particles.append(item)

        flag_names = []
        for bit, name in (
            (self.FLAG_POS, "positions"), (self.FLAG_VEL, "velocities"),
            (self.FLAG_MASS, "masses"), (self.FLAG_TYPE, "per_frame_types"),
            (self.FLAG_DYN, "dynamic_particles"),
            (self.FLAG_FLOAT64, "float64_fields"),
        ):
            if self.flags & bit:
                flag_names.append(name)

        document = {
            "metadata_schema_version": 1,
            "trajectory_file": os.path.basename(self.filename_),
            "format": "TRJ1" if self.version == 1 else "TRJX",
            "format_version": int(self.version),
            "flags": flag_names,
            "floating_point_dtype": self.float_dtype.name,
            "particle_count": n_particles,
            "frame_count": int(self.N_steps_written),
            "dt_frame_seconds": float(self.dt_frame),
            "dynamic": bool(self.flags & self.FLAG_DYN),
            # These are intentionally explicit unknowns until the simulator's
            # coordinate convention and epoch are formally supplied.
            "coordinate_frame": "unspecified_simulation_frame",
            "position_unit": "unspecified",
            "start_time_utc": None,
            "particles": particles,
        }
        document.update(self.metadata)

        path = self._metadata_filename()
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(document, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_path, path)
        self._metadata_written = True

    def write_cdp( self, run_system ) :
        self._capture_particle_metadata(run_system)
        # Output some celestial dynamics parameters
        # and initial state
        # Needs a read/load function later...
        # state_var = pickle.load(f)
        #
        ofile = open(self.filename_.replace('.trj','.cdp'),'wb')
        self.pwrite_.dump( run_system.phase_state(), ofile )
        if run_system.satellites_object is not None :
            self.pwrite_.dump( run_system.ledger.satellites_objects , file=ofile )
        ofile.close()

    # --------------------------------------------------
    # CLOSE
    # --------------------------------------------------
    def close(self):
        self.f.seek(0)

        if self.version == 1:
            self.f.seek(4)
            self.f.write(struct.pack(
                "iid",
                self.N,
                self.N_steps_written,
                self.dt_frame
            ))
        else:
            self.f.seek(4)
            self.f.write(struct.pack(
                "iiiid",
                self.version,
                self.flags,
                self.N,
                self.N_steps_written,
                self.dt_frame
            ))

        self.f.close()
        self._write_metadata()

    # --------------------------------------------------
    # READ
    # --------------------------------------------------
    def read_trj(self, filename):
        with open(filename, "rb") as f:
            magic = f.read(4)

            # ---- legacy ----
            if magic == self.MAGIC_V1:
                N, Nt, dt = struct.unpack("iid", f.read(16))
                pt = np.frombuffer(f.read(N), dtype=np.uint8)
                data = np.frombuffer(f.read(), dtype=np.float32)
                traj = data.reshape(Nt, N, 3)
                return {"r": traj}, pt, dt, N, Nt

            # ---- new ----
            elif magic == self.MAGIC_VX:
                version, flags, N, Nt, dt = struct.unpack("iiiid", f.read(24))
                dynamic = bool(flags & self.FLAG_DYN)
                dtype = np.dtype("<f8" if version >= 3 and flags & self.FLAG_FLOAT64 else "<f4")
                itemsize = dtype.itemsize
                particle_type = None
                if not dynamic and N > 0:
                    particle_type = np.frombuffer(
                        f.read(N), dtype=np.uint8
                    )
                steps = []

                for _ in range(Nt):
                    if dynamic:
                        N_step = struct.unpack("i", f.read(4))[0]
                    else:
                        N_step = N

                    r = np.frombuffer(
                        f.read(itemsize * 3 * N_step),
                        dtype=dtype
                    ).reshape(N_step, 3)

                    step = {"r": r}
                    if flags & self.FLAG_VEL:
                        v = np.frombuffer(
                            f.read(itemsize * 3 * N_step),
                            dtype=dtype
                        ).reshape(N_step, 3)
                        step["v"] = v

                    if flags & self.FLAG_MASS:
                        m = np.frombuffer(
                            f.read(itemsize * N_step),
                            dtype=dtype
                        )
                        step["m"] = m

                    if flags & self.FLAG_TYPE:
                        t = np.frombuffer(
                            f.read(N_step),
                            dtype=np.uint8
                        )
                        step["type"] = t
                    steps.append(step)

                return steps, particle_type, dt, N, Nt

            else:
                raise ValueError("Unknown trajectory format")

    def read_trj_memmap_v2(self, filename):
        import numpy as np
        import struct

        f = open(filename, "rb")
        magic = f.read(4)

        # ---------------------------
        # LEGACY (TRJ1)
        # ---------------------------
        if magic == self.MAGIC_V1:
            N, Nt, dt = struct.unpack("iid", f.read(16))
            pt = np.frombuffer(f.read(N), dtype=np.uint8)
            offset = 4 + 16 + N

            traj = np.memmap(
                filename,
                dtype=np.float32,
                mode="r",
                offset=offset,
                shape=(Nt, N, 3)
            )
            return {"r": traj}, pt, dt, N, Nt

        # ---------------------------
        # NEW FORMAT (TRJX)
        # ---------------------------
        elif magic == self.MAGIC_VX :

            version, flags, N, Nt, dt = struct.unpack("iiiid", f.read(24))
            if flags & self.FLAG_DYN:
                raise ValueError("Memmap not possible for dynamic trajectories")

            # ---- particle types (optional global) ----
            particle_type = None
            header_size = 4 + 24

            if N > 0:
                particle_type = np.frombuffer(
                    f.read(N), dtype=np.uint8
                )
                header_size += N

            # ---- compute stride ----
            dtype = np.dtype("<f8" if version >= 3 and flags & self.FLAG_FLOAT64 else "<f4")
            itemsize = dtype.itemsize
            stride = 0

            has_vel  = bool(flags & self.FLAG_VEL)
            has_mass = bool(flags & self.FLAG_MASS)
            has_type = bool(flags & self.FLAG_TYPE)

            offset_r = stride
            stride += 3 * itemsize * N

            if has_vel:
                offset_v = stride
                stride += 3 * itemsize * N
            else:
                offset_v = None

            if has_mass:
                offset_m = stride
                stride += itemsize * N
            else:
                offset_m = None

            if has_type:
                offset_t = stride
                stride += 1 * N
            else:
                offset_t = None

            # ---- memmap raw block ---- 
            raw = np.memmap(
                filename,
                dtype=np.uint8,
                mode="r",
                offset=header_size,
                shape=(Nt, stride)
            )

            # ---- views ----
            def view_field(offset, field_dtype, shape_per_step):
                if offset is None:
                    return None
                field_dtype = np.dtype(field_dtype)
                shape_per_step = tuple(shape_per_step)
                if len(shape_per_step) == 1:
                    inner_strides = (field_dtype.itemsize,)
                else:
                    inner_strides = (shape_per_step[1] * field_dtype.itemsize,
                                     field_dtype.itemsize)
                return np.ndarray(
                    shape=(Nt,) + shape_per_step,
                    dtype=field_dtype,
                    buffer=raw,
                    offset=offset,
                    strides=(raw.strides[0],) + inner_strides,
                )

            result = {}
            result["r"] = view_field(offset_r, dtype, (N, 3))
            if has_vel:
                result["v"] = view_field(offset_v, dtype, (N, 3))
            if has_mass:
                result["m"] = view_field(offset_m, dtype, (N,))
            if has_type:
                result["type"] = view_field(offset_t, np.uint8, (N,))

            return result, particle_type, dt, N, Nt

        else:
            raise ValueError("Unknown trajectory format")
           



def read_tles(filename):
    """Read TLE records; requires the optional ``sgp4`` extra."""
    from sgp4.api import Satrec
    sats = []
    with open(filename) as f:
        lines = f.readlines()
    i=0
    while i + 2 < len(lines):
        name = lines[i].strip()
        l1   = lines[i+1].strip()
        l2   = lines[i+2].strip()
        sats.append((name, Satrec.twoline2rv(l1, l2)))
        i+=3

    return sats

def tle_to_state(name,sat, epoch):
    """Propagate a TLE; requires the optional ``sgp4`` extra."""
    from sgp4.conveniences import jday_datetime
    jd, fr = jday_datetime(epoch)
    e, r, v = sat.sgp4(jd, fr)

    if e == 0:
        r = np.array(r) * 1000.0   # km → m
        v = np.array(v) * 1000.0   # km/s → m/s
        return r, v
    elif e != 0:
        print(f"Skipping {name}: SGP4 error {e}")
        return None,None


def tles_to_states(sats, epoch):
    r_list = []
    v_list = []
    names  = []

    Nskipped = 0
    for name, sat in sats:
        r, v = tle_to_state( name, sat, epoch)
        if r is None or v is None :
            Nskipped+=1
            continue
        r_list.append(r)
        v_list.append(v)
        names.append(name)
    print('Skipped',Nskipped,'due to epoch error (degraded orbit information)')

    return (
        np.stack(r_list),
        np.stack(v_list),
        names
    )


def fetch_tle_group_celestrak(group: str, timeout: int = 30) -> str:
    import requests

    url = f"https://celestrak.com/NORAD/elements/gp.php?GROUP={group}&FORMAT=tle"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.text

def parse_tle_text(raw: str) -> List[Tuple[str,str,str]]:
    desc_ = """
    Parse TLE text (3-line blocks: name, line1, line2).
    Returns list of (name, line1, line2).
    Robust to extra blank lines.
    """
    lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip() != ""]
    tles = []
    i = 0
    while i + 2 < len(lines):
        name = lines[i].strip()
        l1 = lines[i+1].strip()
        l2 = lines[i+2].strip()
        if l1.startswith("1 ") and l2.startswith("2 "):
            tles.append((name, l1, l2))
            i += 3
        else:
            i += 1
    return tles

def load_local_tles(filepath: str) -> List[Tuple[str,str,str]]:
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        data = f.read()
    return parse_tle_text(data)

def download_tle_data (
    out_dir: str = "tle_downloads",
    groups: List[str] = ALL_CELESTRAK_GROUPS,
):
    os.makedirs(out_dir, exist_ok=True)
    # gather TLEs from CelesTrak primary
    tles  = []
    names = []

    for g in groups:
        try:
            print(f"Fetching TLEs for group '{g}' from CelesTrak...")
            raw = fetch_tle_group_celestrak(g)
            tles_group = parse_tle_text(raw)
            names.append( f"{out_dir+'/'}{g}TLE.txt" )
            print(f"  parsed {len(tles_group)} TLEs from {g}")
            fo = open(f"{out_dir+'/'}{g}TLE.txt","w")
            print ( raw , file=fo )
            fo.close()
            tles.extend(tles_group)
        except Exception as e:
            print(f"  failed to fetch {g} from CelesTrak: {e}; continuing")

def gather_tle_data (
    out_dir: str = "tle_downloads",
    groups: List[str] = ALL_CELESTRAK_GROUPS,
    local_tle_file: str = "tle_local.txt",
):
    os.makedirs(out_dir, exist_ok=True)
    # gather TLEs from CelesTrak primary
    tles  = []
    names = []

    for g in groups:
        try:
            print(f"Fetching TLEs for group '{g}' from CelesTrak...")
            raw = fetch_tle_group_celestrak(g)
            tles_group = parse_tle_text(raw)
            names.append( f"{out_dir+'/'}{g}TLE.txt" )
            print(f"  parsed {len(tles_group)} TLEs from {g}")
            fo = open(f"{out_dir+'/'}{g}TLE.txt","w")
            print ( raw , file=fo )
            fo.close()
            tles.extend(tles_group)
        except Exception as e:
            print(f"  failed to fetch {g} from CelesTrak: {e}; continuing")
    fo = open(local_tle_file,"w")
    fo .close()
    fo = open(local_tle_file,"a")
    for name in names :
        print ( name , ':', os.path.getsize(name) )
        with open(name,"r") as input :
            try:
                for line in input :
                    if len(line.replace(" ","").replace("\n","")) > 0 :
                        print ( line.replace( "\n" , "" ) , file=fo )
            except Exception as err:
                continue
    fo.close()

def collate_tle_data(
    out_dir: str        = "tle_downloads",
    groups: List[str]   = ALL_CELESTRAK_GROUPS,
    local_tle_file: str = "tle_local.txt",
):
    os.makedirs(out_dir, exist_ok=True)
    # gather TLEs from CelesTrak primary
    tles  = []
    names = []
    fo = open(local_tle_file,"w")
    fo .close()
    fo = open(local_tle_file,"a")
    for g in groups :
        name = f"{out_dir+'/'}{g}TLE.txt"
        print ( name , ':', os.path.getsize(name) )
        with open(name,"r") as input :
            try:
                for line in input :
                    if len(line.replace(" ","").replace("\n","")) > 0 :
                        print ( line.replace( "\n" , "" ) , file=fo )
            except Exception as err:
                continue
    fo.close()

def main(argv=None):
    """Small command-line interface for trajectory inspection and TLE updates."""
    import argparse

    parser = argparse.ArgumentParser(description="Satellitic trajectory and TLE utilities")
    sub = parser.add_subparsers(dest="command")
    inspect = sub.add_parser("inspect", help="print TRJ1/TRJX trajectory header information")
    inspect.add_argument("trajectory")
    download = sub.add_parser("download-tles", help="download and collate configured CelesTrak TLE groups")
    download.add_argument("--out-dir", default="tle_downloads")
    download.add_argument("--local-file", default=LOCAL_TLE_FALLBACK)
    download.add_argument("--groups", nargs="+", default=CELESTRAK_GROUPS)
    args = parser.parse_args(argv)

    if args.command == "inspect":
        reader = TrajectoryManager(args.trajectory).open_for_read()
        try:
            print(f"File: {args.trajectory}")
            print(f"Format: {'TRJ1' if reader.version == 1 else f'TRJX v{reader.version}'}")
            print(f"Particles: {reader.N}")
            print(f"Frames: {reader.Nt}")
            print(f"Frame interval: {reader.dt_frame:g} s")
            print(f"Flags: {reader.flags}")
        finally:
            if reader.f is not None:
                reader.f.close()
        return 0

    if args.command == "download-tles":
        download_tle_data(out_dir=args.out_dir, groups=args.groups)
        collate_tle_data(out_dir=args.out_dir, groups=args.groups, local_tle_file=args.local_file)
        return 0

    # Retain the historical no-argument module execution behaviour.
    download_tle_data()
    collate_tle_data()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

