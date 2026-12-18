# 0.3.34

- Added read-only trajectory-triplet diagnostics based on `TrajectorySource`.
- Added population kinematic statistics, system momentum and angular momentum,
  centre-of-mass motion, and mass-gated Newtonian energy diagnostics.
- Added satellite-parent relative orbital distance, speed, specific angular
  momentum and two-body specific orbital energy summaries.
- Added mean, population standard deviation, skewness, excess kurtosis, RMS,
  extrema and running-average drift diagnostics.
- Added online per-particle moment and running-average summaries (automatic for small systems; opt-in for large populations).
- Added a temporary module CLI (`python -m satellitic.analysis.trajectory_diagnostics`)
  pending the unified `satellitic` command.
- Added tests for stored and reconstructed velocity paths, energy gating,
  sidecar topology, chunk-size invariance and read-only behaviour.

- Made all energy diagnostics opt-in (`include_energy=True` / CLI `--energy`);
  the default report avoids pair-potential work and omits kinetic/orbital energy metrics.
