# Deterministic atmospheric path integration (0.3.5)

This increment completes the practical pre-P.618 P.676 path workflow for
trajectory chunks. It does not implement P.618 or turn climatological fields
into instantaneous weather.

## Components

- `build_spherical_atmospheric_rays()` constructs straight-line rays and
  equal-length midpoint segments from `LinkGeometryBatch`.
- `AtmosphereRegionManager` plans regional source tiles for the current ray
  footprint, handles antimeridian crossings by splitting into eastern and
  western source-grid tiles, keeps a bounded in-memory LRU, and delegates
  persistent caching to `source.load_cached_region()` when available.
- `PyITUAtmosphereRayProvider` accepts either one preloaded
  `AtmosphericField` or an `AtmosphereRegionManager`. With a manager, it first
  estimates the horizontal footprint using a conservative 100 km shell,
  loads the required tiles, discovers their common vertical coverage, then
  rebuilds the ray at that coverage. An explicit higher top is rejected.
- `run_p676_segment_convergence()` evaluates a selected sequence of segment
  counts and reports the maximum and RMS change between adjacent resolutions.
- Optional near-surface bridging is available through
  `lower_boundary_extension_max_m`. It is disabled by default. When enabled,
  the provider sets the target to the lowest actual ray-segment midpoint for
  each segment-count run and asks pyitu to extend each tile column independently.
  The method and per-column distances are included in each campaign case report.
- `benchmark_p676_backends()` times the complete provider + P.676 call for
  NumPy and JAX, including sampling and the current host synchronisation.

## Example

```python
from pyitu.atmosphere import ERA5Annex3Source
from satellitic.analysis import (
    AtmosphereRegionManager,
    PyITUAtmosphereRayProvider,
    make_pyitu_p676_batch_adapter,
    run_p676_segment_convergence,
    benchmark_p676_backends,
)

source = ERA5Annex3Source(
    "/data/p835_annex3/month_07",
    period="07",
    cache_dir="/data/p835_annex3/cache",
)
regions = AtmosphereRegionManager(
    source,
    margin_deg=0.5,
    max_cached_tiles=8,
    max_longitude_span_deg=180.0,
)
provider = PyITUAtmosphereRayProvider(
    regions,
    reference_radius_m=6_371_000.0,
    atmosphere_top_km=None,  # use common vertical coverage of loaded tiles
    segment_count=64,
    # Optional; disabled by default. Requires pyitu >= 0.12.5.
    lower_boundary_extension_max_m=None,
)

adapter = make_pyitu_p676_batch_adapter(provider)
convergence = run_p676_segment_convergence(
    geometry,
    provider,
    frequency_hz=20e9,
    segment_counts=(16, 32, 64, 128, 256),
    tolerance_db=0.01,
)
benchmark = benchmark_p676_backends(
    geometry, provider, frequency_hz=20e9,
    segment_count=64, repeats=5,
)
```

The `geometry` argument above is the `LinkGeometryBatch` supplied by the
study/link pipeline. The adapter can be registered against a deterministic
P.676-13 propagation profile as in `STUDY_EXECUTION_0.3.0.md`.

## Tile-planning behaviour

- Latitude and longitude bounds are aligned to the source's advertised grid
  resolution before loading.
- A footprint crossing ±180° is split into two regions. The source continues
  to use its native monotonic longitude axis; no wrapped or non-monotonic field
  is manufactured.
- A footprint whose minimum enclosing longitude span exceeds
  `max_longitude_span_deg` is rejected. Reduce trajectory chunk size rather
  than accidentally loading a near-global map for a local path batch.
- In-memory tile caching is LRU-bounded. If the source offers
  `load_cached_region`, its own persistent cache is used as well.
- Every valid ray segment must be covered by at least one prepared tile.
  Uncovered samples are errors, never silently zero attenuation.


## Near-surface coverage policy

The normal pyitu sampler is strict: a ray sample below any contributing ERA5
column's lowest valid model level is rejected. This is intentional and remains
the default. If a study explicitly accepts a short lower-boundary approximation,
set `lower_boundary_extension_max_m` to a finite non-negative distance. The
provider then uses the minimum valid ray-midpoint altitude as the extension
target for that segment-count run. It does not infer or alter the ground-station
antenna altitude.

The pyitu bridge holds the lowest jointly valid temperature and water-vapour
density constant and continues total pressure hydrostatically using moist
virtual temperature. This is a documented engineering approximation, not an
ITU-R P.835 extrapolation and not a substitute for ERA5 surface fields. Any
column whose gap exceeds the configured maximum remains invalid; it is not
clipped. Campaign JSON records the target altitude, configured limit, method,
per-column gaps and number of columns extended. Compare runs with the option
disabled and enabled before adopting the approximation.

## Numerical convergence

The path integral is a midpoint quadrature over a piecewise interpolated
atmospheric field. `run_p676_segment_convergence()` reports differences
between adjacent segment counts, but a small difference is only evidence of
numerical stability for that geometry, field, frequency and interpolation
configuration. It is not normative validation of P.676 or of the ERA5 data.

For a study, check representative cases spanning frequency, elevation,
latitude, season and terrain height. Low-elevation/grazing paths and sharp
vertical gradients generally deserve the highest segment counts. Select a
segment count only after the maximum change between the two finest tested
resolutions is below the study's attenuation-error budget.

`benchmark_p676_backends()` performs a warm-up before timing JAX so compilation
is not included in the reported repeated-call timings. Its result still
includes atmospheric sampling and host synchronisation because the current
`RadioLinkAnalyzer` consumes NumPy arrays. A device-resident streaming pipeline
would need a separate benchmark.

## Deliberate boundary before P.618

The completed scope is deterministic gaseous attenuation along a supplied
straight-line path using P.676-13 and a P.835/ERA5-style atmospheric field.
The ERA5 Annex 3 product is a 1991–2020 climatology. It is not current weather,
and the resulting attenuation must not be interpreted as a time-coincident
rain fade or a statistical exceedance value.

Not included:

- P.618 total attenuation statistics or its exceedance-percentage semantics;
- P.837 rain-rate climatology, P.839 rain height, or P.840 cloud statistics;
- scintillation or statistical multipath/fade distributions;
- refractive ray bending, ellipsoidal Earth, terrain, or adaptive quadrature;
- automatic splitting of a long trajectory stream into operationally optimal
  chunks (the manager plans tiles for the batch it is given).

Those are separate physical/statistical layers. In particular, P.618 should
be introduced only after its input recommendations, time percentages,
meteorological semantics and combination rules have been implemented and
validated explicitly.

## Validation performed

The release tests exercise synthetic fields, field coverage rejection,
regional tile loading, antimeridian crossing, cache reuse, segment-count
convergence plumbing and NumPy/JAX adapter agreement. These are software and
numerical plumbing tests, not independent normative validation against an
external P.676 implementation or official Annex 3 binary data.
