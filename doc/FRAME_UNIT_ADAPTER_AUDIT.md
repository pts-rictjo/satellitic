# Trajectory frame and unit adapter — implementation audit

Date: 2026-12-17  
Source baseline: `satellitic-0.3.13-profiled-vectorized.zip`  
Scope: `main_simulator`, TRJ/TRJX metadata and ledger, analysis frame conversion,
radio-link pipeline coordinate ingress.

## Findings from source inspection

`main_simulator.py` accepts exactly four values for `coordinate_frame`:
`barycentric`, `most_massive`, `inertial`, and `ssb_icrf`.

- `barycentric` leaves positions unchanged and subtracts the full-system
  centre-of-mass velocity. The frame origin metadata is named
  `system_barycentre_velocity_reference`.
- `most_massive` subtracts the initial state of the most massive particle.
- `inertial` is a no-op with generic inertial origin metadata.
- `ssb_icrf` is a no-op with `solar_system_barycenter` origin metadata and is
  intended for imported Solar-System-Barycentric ICRF states.

All four retain inertial Cartesian axes. The simulator writes SI unit
metadata: `m`, `m/s`, `kg`, and `s`. The TRJ frame time axis is elapsed time
from frame zero; the inspected sidecar has no absolute UTC epoch. The user
provided NASA ephemeris validation context supports the provenance of the
Solar System state but does not add Earth-fixed orientation or epoch metadata
that are absent from this trajectory triplet.

## Implemented

1. Added `analysis.frames.TrajectoryFrameAdapter` and public exports.
2. Validates agreement between metadata and ledger frame descriptors.
3. Resolves the selected frame from `ledger.run_parameters.coordinate_frame`,
   with conservative inference from the origin descriptor for older sidecars.
4. Recognizes the four simulator modes above. Unknown modes emit a
   `RuntimeWarning`; conversion is fail-closed. The radio-link pipeline turns
   this into a `RadioLinkError` rather than proceeding with ambiguous vectors.
5. Validates inertial Cartesian axes and explicit SI units. No implicit unit
   conversion is performed.
6. Converts selected global TRJ particle columns to target-body-centred
   inertial positions and velocities by subtracting the target body's state.
   This preserves the inertial axes and does not assume the target body is the
   coordinate origin.
7. Body-fixed conversion requires an explicit orientation mapping containing
   `spin_axis_inertial` and `angular_rate_rad_s`; optional
   `prime_meridian_angle_rad` defaults to zero. No Earth-fixed orientation is
   guessed from a spin-axis vector.
8. Integrated the adapter into `RadioLinkAnalyzer`. The link pipeline now
   calculates link geometry from body-centred inertial vectors, while retaining
   absolute inertial positions where required by result contracts and
   avoidance operators.
9. Updated simulator coordinate-frame documentation and analysis README.

## Uploaded trajectory triplet check

The supplied six-frame, 11,083-particle TRJX v3 trajectory was opened through
`TrajectorySource` and `TrajectoryFrameAdapter`.

- Resolved mode: `ssb_icrf`.
- Origin: `solar_system_barycenter`, index `-1`.
- Axes: `inertial_cartesian`.
- Units: position `m`, velocity `m/s`, time `s`; storage dtype `float64`.
- Metadata and ledger frame descriptors agree.
- Earth is a normal particle, not the coordinate origin.
- Sparse selected-column extraction of Earth plus A0/B0/D0 produced body-relative
  distances of 6,903,136.6 m, 6,968,136.6 m, and 7,428,136.6 m respectively
  in frame zero. This confirms that subtracting the Earth state is necessary
  and that the selected global TRJ indices are honoured.

## Tests and checks

- `tests/test_analysis_frames.py`: 5 tests cover relative state subtraction,
  unknown-frame warning/fail-closed behaviour, SI unit rejection, metadata vs
  ledger conflict, and explicit orientation requirements.
- Focused analysis and trajectory tests: **76 passed, 3 skipped**.
- `compileall` for `src/satellitic/analysis`: passed.
- Full pytest collection remains blocked by the pre-existing missing module
  `satellitic.gravity_validation`, imported by
  `src/satellitic/validation/test_gravity_validation.py`. This is not caused by
  the frame adapter and was not changed in this iteration.

## Remaining limitations / acceptance gates

- `body_fixed` currently uses the existing uniform-spin orientation operator.
  High-accuracy Earth orientation (UT1, polar motion, precession/nutation, and
  epoch/time-scale conversion) is not implemented by this adapter.
- The inspected triplet has no absolute start epoch/time scale. Its elapsed
  simulation time cannot be treated as UTC or TDB. Weather-time-dependent
  propagation must remain blocked until an epoch/time-scale contract exists.
- The simulator's NASA comparison validation is a separate physical-state
  validation. It does not validate this analysis transform or radio-link
  geometry; those need independent reference tests.
- `VisibilityAnalyzer` and baseline-only paths have not yet been refactored to
  require this adapter. This change gates the radio-link pipeline specifically.
- No P.619/P.452 numerical propagation changes were made here.
