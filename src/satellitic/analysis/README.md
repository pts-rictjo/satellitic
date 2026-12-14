# `satellitic.analysis` bootstrap v2

This package performs trajectory-driven geometric visibility and co-frequency
satellite counting. It does **not** read TLEs and does **not** call SGP4. The
legacy TLE helpers remain available behind the optional `pip install .[external]`
extra; SGP4 is no longer imported by the core analysis or simulator initialisation.
Planet and satellite positions are read from the same TRJ1/TRJX trajectory;
satellite positions are made planet-relative by subtracting the planet-centre
position from the same frame.

## Coordinate convention

TRJX v2 (float32) and v3 (float32/float64) are read directly as little-endian, static-particle trajectory data. New simulator runs write TRJX v3 with float64 frame fields by default.
The current `main_simulator` ledger records positions in metres and the
simulation axes as inertial Cartesian. `coordinate_frame='barycentric'` in the
simulator currently changes the velocity reference but does not translate the
initial positions. Regardless of the selected Galilean origin, all particles
in one frame share the same Cartesian axes and origin, so `r_sat-r_planet` is
the correct planet-relative vector.

Ground LON/LAT/height positions are created in the planet-fixed frame. Their
orientation relative to the trajectory axes must be explicit. Bootstrap v2
supports a fixed inertial spin axis and uniform rotation:

```json
"body_orientation": {
  "model": "uniform_rotation",
  "spin_axis_inertial": [0, 0, 1],
  "angular_rate_rad_s": 0.00007292115,
  "prime_meridian_angle_rad": 0.0
}
```

The axis and prime-meridian angle at simulation frame zero must be consistent
with the simulated coordinate axes. The example values are illustrative, not
an asserted Earth orientation. The current model is spherical and does not yet
include precession, nutation, polar motion or ellipsoidal geodesy.

## Run

```python
from satellitic.analysis import AnalysisScenario, StudyRecipe, VisibilityAnalyzer

scenario = AnalysisScenario.from_json("examples/analysis_scenario.json")
study = StudyRecipe.from_json("examples/analysis_study.json")  # execution.precision: auto/float32/float64
result = VisibilityAnalyzer(scenario, study).run()
```

## Numeric precision

The study input `execution.precision` is resolved once from the TRJ header
when set to `"auto"`; it can also explicitly request `"float32"` or
`"float64"`. The result records both the stored and calculation precision.
Float64 promotion cannot recover information already quantized in a float32
trajectory, so the geometry quantization guard remains active.

## Counts

- `n_visible`: satellites above `victim_visibility_min_deg` as seen from each
  ground point (normally 0 degrees for geometric horizon visibility).
- `n_service_eligible`: satellites with elevation at least
  `service_elevation_min_deg` to that ground point.
- `n_cofreq_direct_eligible`: visible, co-frequency satellites which could
  serve that same ground point.
- `n_cofreq_possible`: visible, co-frequency satellites which can serve at
  least one permitted ground point in the scenario.
- `n_cofreq_active`: visible, co-frequency satellites which, in a Monte Carlo
  realization, selected one eligible ground point to serve.

Each satellite selects exactly one currently eligible allowed ground point
uniformly per frame and realization. The selected ground-point indices are
available from `VisibilityBatchResult.selected_target_index` for later beam
pointing and antenna-gain calculations. A value of -1 means the satellite has
no eligible serving point in that frame.

Frequency co-channel status is currently determined by overlap of the
transmitter and receiver frequency intervals. A missing bandwidth is treated
as zero-width (centre-frequency comparison). This is a bootstrap criterion;
future recipes should support channel masks and spectral overlap explicitly.

Percentiles are exact discrete count quantiles using the inverted-CDF method.
The analysis accumulates integer histograms rather than retaining every
Monte-Carlo sample in memory.

## Pointing configuration

The bootstrap also retains the independent `pointing.py` API from the first
iteration. Station definitions can carry `antenna.pointing`; scenario-level
`pointing_overrides` replace that configuration for selected station IDs, and
study-level overrides have higher precedence through
`AnalysisScenario.effective_pointing(station_id, study)`. Fixed and random
pointing vectors are supported; nadir, target and tracking require the next
geometry/attitude implementation. Pointing does not alter visibility/Nco counts
yet; it is retained for the subsequent antenna-gain stage.

## Current limitations

- Spherical body only.
- Uniform rotation around a fixed inertial axis only; no epoch/IAU orientation.
- Exactly one assigned transmitter station per satellite in this bootstrap.
- Uniform random target selection only; weighted target selection is a later
  extension.
- No antenna, PFD, EPFD, propagation or interference calculation yet.


## Generalized scenario input (schema version 2)

Scenario schema version 2 is accepted alongside version 1. Version 1 remains
supported without migration. Version 2 introduces explicit configuration
sections while preserving the existing trajectory-driven visibility API:

- `terrestrial_points` is the preferred name for `ground_points` (the latter
  remains a compatibility alias). Each point still references station IDs.
- `stations` contains radio-station definitions; `radio_systems` and
  `antennas` provide reusable configuration namespaces.
- `satellites` contains optional per-satellite physical/radio configuration.
- `satellite_groups` defines named population selectors. A group can select by
  ledger parent, particle IDs, particle `type`/`type_id`, exact particle-record
  fields (`where`), and explicit `include`/`exclude` lists. Group membership is
  resolved against the trajectory particle indices, using ledger topology and
  merged metadata/ledger particle records. Only records classified as
  satellites (`type == Satellite` or `type_id == 3`) are retained.
- `selection.satellite_group` selects a group for the existing visibility
  analyzer. `selection.satellite_ids`, when also present, further restricts
  that group.
- `propagation`, `clutter`, `monte_carlo`, `protection_criteria`, `links` and
  `study` are explicit, validated configuration containers. They are retained
  in the typed scenario for subsequent calculation-operator implementation;
  they do not yet execute propagation, clutter, randomized variables, radio
  link budgets, I/N, I/S or ACM capacity calculations.

The metadata and ledger are merged by particle index. Ledger values take
precedence where both files provide the same field; metadata fills missing
fields. Names and IDs are both indexed as identifiers. The ledger remains the
authoritative source for `satellite_parent_links`.

A minimal v2 example is provided at `examples/analysis_scenario_v2.json`.

## Geometry-only baseline: NCO and NVIS

A baseline count is available whenever the scenario has at least one
terrestrial point and a resolvable satellite population. It does not require
station definitions, radio frequencies, antenna patterns, propagation,
clutter or protection criteria:

```python
from satellitic.analysis import AnalysisScenario, BaselineAnalyzer

scenario = AnalysisScenario.from_json("examples/analysis_scenario_v2.json")
result = BaselineAnalyzer(scenario).run()
```

Optional scenario configuration:

```json
"baseline": {
  "minimum_elevation_deg": 10.0,
  "visibility_elevation_deg": 0.0
}
```

`minimum_elevation_deg` determines geometric service eligibility: a satellite
at or above this elevation can be transmitted to/from the terrestrial point.
The resulting count is `NCO` (the maximum geometrically eligible satellite
population per point and frame; it is not frequency-filtered co-channel NCO).
`visibility_elevation_deg` determines `NVIS`, the number of satellites visible
from the point. If omitted, it defaults to `minimum_elevation_deg`, as requested.
Set it to 0 degrees for horizon-based visibility while retaining a higher
service elevation threshold. Both default to 0 degrees when the `baseline`
section is omitted.

The result reports per-terrestrial-point mean, maximum and exact discrete
inverted-CDF percentiles p01, p05, p10, p25, p50, p75, p90, p95 and p99 over
trajectory frames. Histograms are accumulated incrementally, so the complete
frame-by-point-by-satellite elevation tensor is never retained. The selected
satellite population follows the scenario's ledger-backed parent/ID selection
or `selection.satellite_group`. TRJ storage precision and the relative-position
quantization guard are reported and enforced as in the other geometry analysis.

This baseline is intentionally separate from radio-aware co-frequency and
interference calculations. It provides the geometric population/coverage
reference against which those later analyses can be compared.


## Radio calculation foundation

`analysis.radio` provides frame-explicit local ENU transformations, tabulated
azimuth/elevation antenna patterns, rectangular or mask-integrated spectral
coupling, free-space path loss, received power, far-field PFD, thermal noise,
linear-power interference aggregation, and I/N and I/S ratios. Geometry inputs
must be expressed in one common Cartesian frame; the caller is responsible for
transforming trajectory inertial coordinates to ECEF when using local ENU
patterns. Ground station locations in the scenario remain geodetic.

The pyitu boundary is `apply_pyitu_attenuation(model=...)`. A model adapter must
return attenuation in dB and receives frequency, elevation, location and height
as named inputs. The callable is injected deliberately: a concrete P.676/P.618
adapter must be bound to the exact installed pyitu release and its public API;
there is no silent zero-loss fallback. The current increment does not yet add
end-to-end trajectory-to-radio evaluation or JAX kernels for these radio
operators.

For mask-based spectral coupling, TX `emission_mask` bins specify offset,
width and PSD in dBW/Hz; RX `filter_mask` bins specify offset, width and gain
dB. The result is integrated received spectral power (W) for the supplied
spectral-density reference. Without masks, the helper returns rectangular
occupied-band overlap in Hz.

### pyitu 0.12 integration

When `pyitu>=0.12.0` is installed, `pyitu_p676_batch` calls its NumPy P.676-13
batched path integrator (GHz, hPa, K, km), and
`pyitu_p838_rain_specific_attenuation` calls P.838-3 `rain_gamma` (GHz,
mm/h, dB/km). P.838 output is *specific attenuation*, not total path loss;
a rain-path model must supply the effective rain path length before it is used
in a link budget. P.676 requires atmospheric segment states or a prepared
atmosphere source; this increment exposes the batch kernel but does not yet
construct curved/refracted atmospheric rays from each satellite-ground link.

`inertial_to_body_fixed` implements the inverse Rodrigues rotation associated
with the scenario's fixed inertial spin axis and uniform rotation. It should be
used on trajectory positions before local ENU azimuth/elevation calculations.
The current body model remains the scenario's spherical/uniform-rotation model;
no ellipsoidal geodesy, precession, nutation or polar motion is implied.
