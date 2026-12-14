# Analysis consolidation — 0.2.4

This development release consolidates two compatible analysis increments:

- The generalized schema and geometry-only baseline work: schema v1/v2 input,
  `terrestrial_points` with `ground_points` compatibility, satellite groups,
  merged metadata/ledger particle records, preflight reporting, and independent
  NCO/NVIS baseline statistics.
- The radio calculation foundation: pointing helpers, antenna patterns,
  endpoint geometry, spectral coupling, link-budget/PFD/noise calculations,
  linear-power interference aggregation, I/N and I/S, and optional pyitu
  adapters.

## Important boundaries

The radio calculations are reusable primitives, not yet an end-to-end
trajectory-driven radio/interference pipeline. Scenario sections for radio
systems, antennas, propagation, clutter, Monte Carlo variables, links and
protection criteria are parsed/retained, but most are not yet executed by a
unified calculation graph. PFD/EPFD regulatory compliance workflows are not
validated by this release. The P.676/P.838 adapters require optional pyitu and
have not been validated here against an installed pyitu release.

The geometry-only `BaselineAnalyzer` remains independent of stations, radio
frequencies, antennas and propagation. NCO is the count above the configured
minimum service elevation; NVIS is the count above the configured visibility
elevation. These are geometric counts, not frequency-filtered co-channel NCO
or interference results.

The spectral coupling helper now rejects a partially configured mask pair:
TX emission and RX filter masks must either both be supplied or both omitted.
This prevents silently ignoring one side's configured spectral response.

## Validation performed for this archive

- Analysis tests: 26 passed, 1 skipped (optional pyitu integration).
- Broader available suite: 56 passed, 1 skipped, 1 deselected. The full suite
  cannot collect two existing gravity-validation modules because
  `satellitic.gravity_validation` is absent from this source tree. One existing
  zonal-harmonics test was deselected because `satellitic.simulation` is absent.
- No GPU/ROCm tests or end-to-end radio pipeline validation were performed.
