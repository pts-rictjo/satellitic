# Codebase sanity audit and TRJ precision update

**Audited snapshot:** `satellitic-main-2.zip` (the repository snapshot supplied for this work).

## Summary

The TRJX v3 format already has a sound on-disk precision discriminator: bit 5
(`FLAG_FLOAT64`) selects little-endian float64 for positions, velocities and
masses; with the bit clear those fields are float32. TRJ1 and TRJX v2 remain
float32 formats. The main defect was not a missing file-format capability but
inconsistent precision handling in the input and numerical interfaces.

This update makes the storage and execution precision explicit and separate.
It also removes conflicting JAX precision toggles and repairs the legacy
JAX-backed trajectory read path.

## Precision policy

`TrajectorySource(..., precision="auto")` resolves execution precision once,
after reading the trajectory header:

- TRJ1 / TRJX v2 -> float32;
- TRJX v3 without `FLAG_FLOAT64` -> float32;
- TRJX v3 with `FLAG_FLOAT64` -> float64.

The caller may override the execution dtype with `precision="float32"` or
`precision="float64"`. `iter_batches()` converts only the requested chunk and
keeps the original memory-mapped storage dtype available as `position_dtype`.
The effective precision used by the relative-position quantization check is
the lower precision of storage and execution. This prevents a float32 file
from being treated as high-precision merely because it was promoted to
float64 after loading.

The analysis study JSON accepts the same setting at `execution.precision`.
The resolved value and original storage precision are included in the analysis
result. The default `auto` is backward-compatible with existing recipes.

## Numerical backend policy

JAX float64 is enabled once when the `satellitic` package is imported, before
its JAX-backed submodules are loaded. Kernels receive arrays in the selected
dtype; the package no longer tries to change the process-wide JAX precision
mode from several unrelated modules. The older visibility API now derives its
dtype from the input trajectory/manager or accepts an explicit `precision`
argument. Collision result buffers and the reduction padding path no longer
force coordinates to float32.

The float32 casts in the mapping/embedding workflows remain intentional
memory/performance choices and are not changed into float64 computation.

## Findings fixed in this update

1. `TrajectoryManager.get_frame_jax()` referenced `jnp` without importing it.
   Importing `satellitic.iotools` and calling that method raised `NameError`.
   The module now imports `jax.numpy` when available and uses NumPy as fallback.
2. JAX precision was toggled from `constants.py`, `gravity.py`,
   `collisions.py`, `external/simulation.py`, and conflicting environment
   variables in mapping modules. The environment assignments were also
   ineffective when made after JAX had already been imported. Precision setup
   is now centralized at package import.
3. The older `visibility_percentiles` API explicitly converted all inputs and
   frame chunks to float32, including float64 trajectory input. It now
   preserves the inferred dtype or accepts `precision="float32"|"float64"`.
4. Collision diagnostic arrays were always float32, even when the state vectors
   were float64. They now follow the input state dtype.
5. The reduction padding path explicitly downcast coordinate values to
   float32. It now preserves the input dtype.
6. `pyproject.toml` declared version 0.2.1 while `satellitic.__version__`
   reported 0.2.0. The package version constant is now aligned to 0.2.1.

## Audit findings retained as known issues

- A full default `pytest` collection is currently blocked by stale tests:
  `src/satellitic/validation/test_gravity_validation.py` and
  `tests/test_gravity_validation.py` import `satellitic.gravity_validation`,
  which does not exist in this snapshot. `tests/test_zonal_harmonics.py`
  imports the absent `satellitic.simulation` module. These are pre-existing
  test/API-layout mismatches and were not hidden by deleting or weakening the
  tests.
- The old pointwise gravity-validation tests still import the removed root
  module `satellitic.gravity_validation`; the in-package compatibility module
  now exposes the current orbital validator, and `doc/gravity_validation.md`
  documents that workflow. The stale duplicate tests still need deliberate
  migration.
- The README contained import paths for removed top-level `simulation` and
  `constellation` modules. Its examples now use the maintained
  `satellitic.external` modules and identify the `[external]` extra. One
  self-import in the external constellation module was also corrected.
- `TrajectorySource` intentionally supports fixed-particle-count TRJ1/TRJX
  trajectories only. Dynamic-particle TRJX files remain unsupported by this
  analysis adapter; the core `TrajectoryManager` retains its separate dynamic
  writer path.
- `TrajectoryManagerLegacy.read_trj_memmap()` is a TRJ1-only legacy reader.
  New TRJX readers should use `TrajectoryManager.read_trj_memmap_v2()` or
  `TrajectorySource`.
- The analysis geometry bootstrap still uses a spherical primary body and a
  uniform-rotation orientation model. This is a geometry-model limitation,
  not a numeric precision limitation.
- No wheel was built because `hatchling` and `build` are not installed in the
  audit environment. `ruff` was also unavailable, so no Ruff result is
  claimed.

## Validation performed

- `python -m compileall -q src/satellitic tests`: passed.
- Precision-focused TRJ and analysis tests: 18 passed.
- Broader available suite, excluding the three stale/broken test modules
  described above: 38 passed.
- TRJX v3 float32 and float64 were exercised through `TrajectorySource`,
  `TrajectoryManager.open_for_read()`, `read_trj()`,
  `read_trj_memmap_v2()`, and JAX frame conversion.
- TRJX v2 compatibility was tested; TRJ1 decoding remains float32 by format
  definition.
- Float32 and float64 were exercised through the legacy visibility API; the
  resulting JAX elevation arrays retained the selected dtype.
- Package import smoke test passed and `satellitic.__version__` reports 0.2.1.

The tests establish dtype decoding and propagation through the tested APIs;
they do not claim that float32 storage can retain sub-metre relative precision
at astronomical absolute coordinate magnitudes. The quantization guard is
intended to detect that limitation rather than mask it.
