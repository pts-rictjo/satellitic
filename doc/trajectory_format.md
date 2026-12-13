# Trajectory file formats

`TrajectoryManager` writes a compact binary trajectory and a separate `.meta.json`
sidecar. Particle topology remains in the ledger sidecar.

## Supported versions

| Format | Numeric frame fields | Status |
|---|---|---|
| `TRJ1` | float32 positions | Legacy read/write compatibility |
| `TRJX` v2 | float32 positions, velocities and masses | Read compatibility; can still be written explicitly |
| `TRJX` v3 | float32 or float64 positions, velocities and masses | Current format |

New `TrajectoryManager` instances write TRJX v3 with float64 frame fields by
default. The simulator entry points also select v3/float64 explicitly.

```python
from satellitic.iotools import TrajectoryManager

writer = TrajectoryManager(
    "run.trj",
    particle_types=particle_types,
    dt_frame=dt_frame,
    flags=(TrajectoryManager.FLAG_POS |
           TrajectoryManager.FLAG_VEL |
           TrajectoryManager.FLAG_MASS),
    version=3,                 # current format
    precision="float64",      # default; use "float32" to reduce file size
)
```

Simulator run parameters can override the default with either
`"trajectory precision": "float32"` or
`"trajectory_precision": "float32"`. The default is float64.

TRJX v3 keeps the existing 28-byte header and frame-major field ordering. Bit 5
(`FLAG_FLOAT64`) in the flags word selects little-endian float64 for all numeric
frame fields. If the bit is clear, numeric frame fields are little-endian
float32. Per-frame type values remain uint8. TRJX v2 has no precision flag and
is always interpreted as float32.

For a fixed particle count, each frame is stored as:

1. positions `(N, 3)`;
2. velocities `(N, 3)`, when `FLAG_VEL` is set;
3. masses `(N,)`, when `FLAG_MASS` is set;
4. per-frame types `(N,)`, when `FLAG_TYPE` is set.

The global particle-type table follows the header, as before. Metadata records
the floating-point dtype in `floating_point_dtype` and includes
`float64_fields` in the flag list when applicable.

## Reading

`TrajectorySource` reads TRJ1, TRJX v2 and TRJX v3 directly using memory maps.
`TrajectoryManager` also supports `open_for_read()`. Constructing a manager
without `particle_types` selects reader mode and does not truncate the file:

```python
reader = TrajectoryManager("run.trj")
reader.open_for_read()
positions = reader.get_frame(0)
```

JAX frame conversion preserves the stored dtype. The package enables JAX x64
when JAX is available, so float64 trajectories can be passed into float64 JAX
kernels without an intermediate float32 conversion.


## Analysis execution precision

`TrajectorySource` and `VisibilityAnalyzer` resolve the calculation dtype once
when a trajectory is opened. A study recipe may set `execution.precision` to:

- `"auto"` (default): use the dtype declared by the trajectory header;
- `"float32"`: convert each requested frame chunk to float32;
- `"float64"`: convert each requested frame chunk to float64.

For example:

```json
"execution": {
  "chunk_frames": 128,
  "precision": "auto"
}
```

The analysis result reports both `trajectory_storage_precision` and
`execution_precision`. The effective precision used for the relative-position
quantization guard is the lower of those two precisions. Promoting a float32
trajectory to float64 improves subsequent arithmetic but cannot reconstruct
coordinate bits discarded when the trajectory was written. For large absolute
coordinates, the quantization guard may therefore reject a float32 input even
when the requested execution dtype is float64; use a float64 TRJX v3 file or a
coordinate origin close to the bodies being analysed.

JAX float64 support is enabled once at package import, before Satellitic's
JAX-backed modules are imported. Per-workflow dtype selection is then explicit
in the arrays passed to kernels; the package does not repeatedly toggle JAX's
global precision mode while a run is in progress. Float32 remains available
for memory-sensitive workflows and older trajectory files.
