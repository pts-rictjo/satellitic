# Trajectory triplet diagnostics

`analysis.trajectory_diagnostics` provides read-only statistical and physical
summaries for a fixed-particle TRJ1/TRJX trajectory and its optional
`.meta.json` and `.ledger.json` sidecars. It uses `TrajectorySource` and reads
trajectory frames in batches; it does not rewrite or modify any triplet file.

## Python

```python
from satellitic.analysis import analyze_trajectory

report = analyze_trajectory(
    "run.trjx",
    chunk_frames=64,
    include_particle_statistics=True,
    include_energy=True,  # optional; disabled by default
)
```

The report is JSON serializable. Use `write_trajectory_diagnostics_report`
from `satellitic.analysis` to save it.

## Command line (until the unified CLI is introduced)

```bash
python -m satellitic.analysis.trajectory_diagnostics run.trjx
python -m satellitic.analysis.trajectory_diagnostics run.trjx \
    --output reports/run.json --include-particles --chunk-frames 64 --energy
```

The default output is `run.trjx.diagnostics.json`. Sidecars are discovered by
replacing the trajectory suffix with `.meta.json` and `.ledger.json`; use
`--metadata` and `--ledger` to override those paths.

## Report contents and conventions

- Per-frame population mean, maximum and RMS speed; population position radius;
  and finite-difference acceleration summaries.
- If masses are available, centre-of-mass motion, linear and angular momentum.
  Energy diagnostics (kinetic, Newtonian pair potential, total point-mass energy
  and satellite-parent specific orbital energy) are opt-in with `include_energy=True`
  or the CLI flag `--energy`.
- If the ledger contains satellite-parent links, relative distance and speed,
  specific angular momentum, and two-body specific orbital energy.
- Mean, population standard deviation (`ddof=0`), Fisher-Pearson population
  skewness, Fisher excess kurtosis, extrema and RMS.
- Running-average initial/final values, change, linear slope versus elapsed
  time, and maximum deviation from the final running average.

The running average is an unweighted cumulative frame average. The current
fixed-frame TRJ1/TRJX format supplies a constant frame interval, so this is
also a uniform-time sample average. If variable-time trajectories are added,
the time-weighted estimator must be introduced explicitly rather than silently
reusing this definition.

Per-particle statistics are included automatically for systems with at most 32
particles; use `--include-particles` to force them for larger systems or
`--no-particles` to omit them. They use online moment and running-average
accumulation and therefore do not retain a full frames-by-particles matrix.
System-level time series retain only O(number of frames) values.

Velocity is read from the trajectory when present. If absent, it is estimated
from positions using finite differences with overlap across read batches.
Acceleration is always a finite-difference estimate from velocity; it is not
the simulator's internal force/acceleration output.

Energy diagnostics are disabled by default. When explicitly enabled, exact
Newtonian pair potential is O(N²) per frame. It is calculated only when
complete finite masses are available and particle count does not exceed
`max_energy_particles` (default 256). Increase that limit deliberately for
larger systems. The calculation uses `G=6.674e-11`, matching the current
`constants_solar_system` value in satellitic. Time-varying mass fields are
rejected rather than silently approximated by the first frame.

The point-mass total energy is not a complete conserved-energy measure for
runs with J2, SRP, other perturbations, collisions or other non-Newtonian
forces. Position magnitudes are relative to the stored coordinate origin;
they are not automatically planet-centred. Momentum and angular momentum
are likewise reported about the stored global origin. These are diagnostics,
not pass/fail physical validation criteria.
