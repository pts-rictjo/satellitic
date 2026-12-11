# Solar-system validation

`validate_solar_system(definition, ...)` validates the end-to-end simulator
path rather than a separate propagation implementation.

## Procedure

1. Run `main_simulator` once for each requested timestep, always using the
   same `SolarSystemDefinition` initial conditions and `coordinate_frame="ssb_icrf"`.
2. Write float64 positions and velocities to TRJX. Frame zero is the initial
   state; subsequent frames are separated by `output_interval_days`.
3. Read the trajectory through `TrajectoryManager` and use the ledger sidecar
   to resolve particle names and masses.
4. Query Horizons for each body's geometric SSB-relative ICRF vectors at all
   output epochs in one request per body.
5. Calculate position/velocity residuals, heliocentric fractional position
   error, Earth-Moon relative-state error, Newtonian energy/momentum drift,
   timestep convergence, and osculating heliocentric orbital elements.
6. Write JSON, CSV, and PNG results.

## Example

```python
from satellitic import load_solar_system, validate_solar_system

solar = load_solar_system(epoch_tdb_jd=2460000.5)
report = validate_solar_system(
    solar,
    output_dir="solar_system_validation",
    duration_days=35,
    output_interval_days=1,
    timestep_seconds=(300, 150, 75),
)
```

Each timestep has its own subdirectory (`dt_300s`, etc.) containing
`solar_system.trjx`, its trajectory metadata sidecar, and
`solar_system.ledger.json`. The root output directory contains:

- `report.json`: configuration, per-run conservation summaries, and per-body
  maximum/final/initial Horizons residuals.
- `state_errors.csv`: residuals at every saved epoch for every body, plus a
  separate Moon-relative-to-Earth series.
- `timestep_convergence.csv`: final-state differences against the coarsest
  requested timestep.
- `orbital_elements.csv`: initial/final heliocentric osculating elements.
- `position_error.png`, `velocity_error.png`, `energy_drift.png`, and
  `momentum_drift.png`.

## Interpretation

- Initial-frame residuals should be close to numerical/serialization precision.
  A significant initial residual indicates a frame, epoch, target, or body
  identity mismatch before integration is assessed.
- Horizons residuals include both numerical error and force-model differences.
  The current baseline is Newtonian point-mass gravity; JPL ephemerides include
  a more comprehensive dynamical model.
- Halving the timestep should reduce the timestep-sensitive component of the
  velocity-Verlet error approximately quadratically while that error dominates.
  Do not expect an exact factor of four once model differences dominate.
- Energy and momentum drift are internal Newtonian point-mass conservation
  diagnostics. Good conservation does not, by itself, prove agreement with
  Horizons. If additional non-point-mass or non-conservative forces are enabled,
  the reported point-mass energy is not the complete conserved energy.
- Inclinations in `orbital_elements.csv` are referenced to the ICRF XY plane,
  not the ecliptic plane.

The Horizons API selects its planetary ephemeris internally; the current API
request does not allow the caller to pin a specific DE-series release.
