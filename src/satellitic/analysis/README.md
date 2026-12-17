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
width and absolute PSD in dBW/Hz; RX `filter_mask` bins specify offset, width
and power gain in dB. Mask bins are piecewise constant and bins within each
mask must not overlap (overlap would double-count power). Their intersections
are retained as separate frequency components rather than collapsed at the
transmitter centre frequency. Each mask-bin intersection is integrated using
Gauss-Legendre frequency quadrature (three points by default); a link may set
`spectral_quadrature_order` from 1 to 16. Wider bins near strong absorption
features should use a higher order and a convergence check.

The radio-link pipeline integrates received power in linear units over those
components. Free-space loss and any injected propagation model are evaluated
at each quadrature frequency within the actual TX/RX overlap. Legacy scalar propagation
callables are invoked once per component. `PropagationAdapter` can batch the
frequency vector when its implementation provides `evaluate_spectrum`; the
built-in `PyITUP676BatchAdapter` uses this path and samples the atmospheric ray
provider once for all spectral components.

Without masks, the pipeline retains a rectangular occupied-band approximation:
it scales total conducted TX power by the rectangular overlap fraction and
evaluates propagation at the centre of the overlap. This is a narrowband / flat
in-band approximation; it does not resolve frequency-dependent loss within a
rectangular channel. Antenna pattern gain is currently assumed constant across
the configured spectral components. Mask PSD values are absolute, not
normalised to `power_dbw`; the existing TX gain convention is retained (TX
antenna gain is added when `power_dbw` is present, while an EIRP-referenced PSD
can be supplied without it).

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

### Earth satellite groups and NGSO-GSO avoidance

A complete Earth satellite population can be defined without enumerating IDs:

```json
"satellite_groups": {
  "earth_satellites": {
    "selection": {"parent": "Earth", "types": ["Satellite"]}
  },
  "ngso_candidates": {
    "selection": {"parent": "Earth", "types": ["Satellite"], "name_contains": ["STARLINK", "ONEWEB"]}
  },
  "gso_population": {
    "selection": {"parent": "Earth", "types": ["Satellite"], "name_contains": "GEO"}
  }
},
"selection": {"satellite_group": "ngso_candidates"}
```

`name_contains` is a literal, case-insensitive substring match against the particle `name`. When a list is supplied, any matching substring is sufficient. The other selectors (parent, type, IDs and `where`) further constrain the population. `include` and `exclude` remain available for explicit exceptions; mandatory parent and name constraints are not bypassed by `include`.

The geometry-only baseline can optionally apply an NGSO-GSO avoidance angle:

```json
"baseline": {
  "minimum_elevation_deg": 10.0,
  "visibility_elevation_deg": 0.0,
  "ngso_gso_avoidance": {
    "angle_deg": 5.0,
    "gso_group": "gso_population",
    "reference": "terrestrial_points",
    "candidate_chunk_size": 8192,
    "backend": "auto"
  }
}
```

For each frame and terrestrial point, the baseline forms topocentric line-of-sight unit vectors to the selected NGSO candidates and the configured GSO group. An NGSO candidate is excluded from NCO/NVIS counts if its apparent angular separation from any GSO satellite is strictly smaller than `angle_deg`; a candidate exactly on the boundary is retained. The test is a maximum dot-product reduction between unit vectors, avoiding `arccos` and neighbour-list construction.

`backend` accepts `auto`, `jax`, or `numpy`. `auto` selects JAX when an accelerator device is available, and uses NumPy/BLAS on CPU (usually faster for this matrix workload); it falls back to NumPy if JAX cannot initialise. Explicit `backend: "jax"` is available for CPU/JAX benchmarking. The JAX implementation uses a compiled matrix operation and `lax.map` over observer and candidate chunks, with small chunk micro-batches to expose accelerator parallelism while bounding temporary memory. It uses float64 for angular arithmetic in a scoped JAX x64 context; this does not restore precision already lost in float32 TRJ storage. The NumPy implementation is the deterministic float64 reference. SciPy is not required or imported. `candidate_chunk_size` controls the candidate block size and therefore the memory/performance trade-off.

The trajectory reader accepts global TRJ particle indices and gathers only the requested particle columns into each dense frame batch. Both analyzers request only their candidate satellites plus the primary body; when avoidance is enabled, they additionally request only the configured GSO comparison group. Each batch carries the corresponding global `particle_indices`, and analyzers explicitly map global indices to local batch-axis offsets. This is important: group indices always remain global TRJ columns, never offsets into a previously filtered array. Parent links are checked against the TRJ/sidecar particle index, and child indices are range-validated before selection.

The avoidance filter is disabled when `ngso_gso_avoidance` is omitted. In the baseline it filters NCO/NVIS counts as before. In the radio-aware `VisibilityAnalyzer`, it filters only co-frequency radio-link eligibility (`n_cofreq_direct_eligible`, `n_cofreq_possible`, and `n_cofreq_active`); geometric visibility and service-eligibility counts remain unchanged. The reference is each terrestrial point, not the Earth centre or an NGSO satellite.

For the radio-link pipeline, place the same configuration in the study recipe (top-level `ngso_gso_avoidance`, or under `radio_link.ngso_gso_avoidance`):

```json
"ngso_gso_avoidance": {
  "angle_deg": 5.0,
  "gso_group": "gso_population",
  "candidate_chunk_size": 8192,
  "backend": "auto"
}
```

The candidate population is the scenario's `selection.satellite_group`; `gso_group` names the comparison population in `scenario.satellite_groups`. Both groups are resolved against global TRJ particle indices. The reader gathers the sorted union of the primary body, candidate group and comparison group, then maps each population to the sparse batch's local particle axis. Unrelated trajectory columns are not read. The per-batch `VisibilityBatchResult.avoidance_keep_mask` is shaped `(frame, terrestrial_point, selected_candidate)`.

The operator is also available independently of the analyzers for subsequent link-budget and interference stages:

```python
from satellitic.analysis import apply_ngso_gso_avoidance

link_mask, diagnostics = apply_ngso_gso_avoidance(
    link_eligibility, ngso_positions, gso_positions, observer_positions,
    angle_deg=5.0, candidate_chunk_size=8192, backend="auto",
)
```

All position arrays use shape `(frame, object, 3)` and must share one Cartesian frame and units. The returned link mask combines the caller's eligibility mask with the angular-exclusion mask. `diagnostics` reports the actual backend and population dimensions. The lower-level `angular_avoidance_keep_mask` returns the mask and diagnostics without combining it with a link mask. The implementation uses chunked maximum-dot-product reductions, JAX/XLA when an accelerator is available (or explicitly requested), and a NumPy float64 reference/fallback. No SciPy dependency or neighbour-list construction is involved.

## Scenario-driven radio-link pipeline (0.2.8)

The first connected satellite-to-ground radio pipeline is exposed as
`RadioLinkAnalyzer`. It consumes the same `AnalysisScenario`, `StudyRecipe`,
`TrajectorySource` and global particle indices as the visibility analyzers:

```python
from satellitic.analysis import AnalysisScenario, StudyRecipe, RadioLinkAnalyzer

scenario = AnalysisScenario.from_json('examples/analysis_scenario_v2.json')
study = StudyRecipe.from_json('examples/analysis_study.json')
# Add one or more satellite_to_ground definitions to scenario.links.
engine = RadioLinkAnalyzer(scenario, study, propagation_models={})
print(engine.preflight_report())
for batch in engine.iter_results():
    print(batch.interference_dbw, batch.in_db)
```

A link entry has the following form:

```json
{
  "id": "ngso_to_fs_rx",
  "type": "satellite_to_ground",
  "role": "interference",
  "satellite_group": "ngso_candidates",
  "transmitter_radio_system_id": "NGSO_TX_SYSTEM",
  "receiver_radio_system_id": "FS_RX_SYSTEM",
  "ground_point_ids": ["site_1"]
}
```

When radio-system IDs are used, `radio_systems[id]` must declare the matching
`role` and `station_id`; each selected satellite must list the transmitter
system ID in its `satellites[id].radio_systems` array. Direct
`transmitter_station_id` / `receiver_station_id` references are also accepted.
Reusable antenna definitions can be referenced by `station.antenna.antenna_id`
or by a string antenna reference.

The transmitter station needs `transmitter.frequency_hz`,
`transmitter.bandwidth_hz`, and either conducted `transmitter.power_dbw` or
already-formed `transmitter.eirp_dbw`. The receiver station needs
`receiver.frequency_hz` and `receiver.bandwidth_hz`; optional
`receiver.noise_figure_db` is included in thermal noise. A conducted power
input receives the TX antenna gain; an EIRP input does not receive TX gain a
second time. Inline `station.antenna.pattern` definitions use the existing
isotropic, constant or azimuth/elevation grid evaluator.

The current coordinate conventions are explicit: ground receive directions
are evaluated in local ENU, and satellite transmit patterns in a deterministic
nadir/along-track frame (relative TRJ velocity defines along-track when
available). This is not a substitute for a spacecraft attitude quaternion;
attitude-driven antenna frames and boresight-relative pointing are subsequent
work. Grid pattern coordinates are absolute in the stated local frame.

Eligibility is role-dependent. Wanted links require victim visibility,
service elevation and permission for the satellite to serve the terrestrial
point. Interference links require victim visibility and an active configured
transmitter; they are not excluded merely because the satellite is not allowed
to serve that victim or is below the wanted-service elevation threshold. This
reflects that a satellite serving another location can still illuminate the
victim receiver.

NGSO-GSO avoidance is calculated as a separate geometric mask. Its
`effect` defaults to `service_only`: it constrains wanted/service eligibility
but does not imply that an NGSO transmitter has stopped radiating. Set
`baseline.ngso_gso_avoidance.effect: transmitter_suppression` only when the
scenario explicitly assumes that the avoidance mechanism physically
suppresses emissions. In that mode the mask applies to both wanted and
interference links. `wanted_eligible_mask` and
`interference_eligible_mask` expose the role-specific results;
`radio_eligible_mask` is their union. The independently resolved GSO group is
still removed from the NGSO candidate population to avoid double-counting.

Without masks, spectral overlap scales conducted TX power by the rectangular
band-overlap fraction. If TX `emission_mask` and RX `filter_mask` are both
provided, their integrated PSD overlap (watts) is used; providing only one is
an error. Interfering links are summed in linear power before dB conversion.
Links marked `role: "wanted"` are aggregated separately and used for I/S;
interference links are used for I/N. Thermal noise is calculated in the
receiver bandwidth.

Propagation models are injected as callables:

```python
engine = RadioLinkAnalyzer(
    scenario, study,
    propagation_models={"p676_path": my_pyitu_path_adapter},
)
```

The callable receives frequency (Hz), elevation (degrees), site latitude and
longitude (degrees), and site height (metres), and must return attenuation in
dB broadcastable to `(frame, selected_satellite)`. This is the intended bridge
to `pyitu` P.676/P.618/P.840 adapters. The engine does not invent an
atmospheric profile: the caller must supply a prepared `pyitu` field/path
adapter. Missing requested models and invalid attenuation are hard errors,
not zero-loss fallbacks.

### Scope and limitations of this first connected pipeline

- Supports trajectory-driven satellite-to-ground links. Ground-to-ground and
  satellite-to-satellite link construction are not yet implemented.
- Spherical body and uniform rotation retain the existing bootstrap geometry
  assumptions; no ellipsoidal geodesy, terrain, refractivity bending or
  precession/nutation/polar motion.
- Satellite antenna orientation is nadir/along-track, not full spacecraft
  attitude. Fixed receiver pointing in `local_enu` is transformed into a
  boresight-relative pattern frame with an explicit roll convention; unsupported
  receiver pointing models fail rather than being ignored. Satellite TX pointing
  overrides are not yet transformed into an attitude/beam-relative frame. Pattern
  grids use boresight-relative angles for this fixed RX mode and absolute local
  frame angles otherwise.
- Propagation is a strict injected adapter. The study execution layer now
  includes spherical straight-line atmospheric ray segmentation and a
  preloaded-field bridge to pyitu P.676-13. The `AtmosphereRegionManager`
  adds regional tile planning, antimeridian splitting and bounded tile caching.
  Refractive ray bending and P.618/P.619 operators remain future work.
- Multiple distinct receiver stations at the same ground point are rejected
  rather than silently aggregated into one victim. Use one receiver identity
  per point in this pipeline slice.
- Monte Carlo antenna/pointing distributions and short-/long-term protection
  criteria are not yet sampled/evaluated by this pipeline. It reports per-frame
  I/N and I/S arrays and aggregate descriptive statistics.

### Deterministic FS receive-pointing sweep

`pointing_sweep.py` provides a deterministic coarse azimuth/elevation sweep
followed by local refinement. It is intended for FS victim orientation
sensitivity and worst-case direction searches; it does not change visibility,
Nco selection, natural PFD, or transmitter eligibility.

```python
from satellitic.analysis import sweep_receiver_pointing

sweep = sweep_receiver_pointing(
    fs_antenna_pattern,
    incoming_azimuth_deg,       # (time, link), local ENU
    incoming_elevation_deg,     # (time, link), local ENU
    received_power_before_rx_gain_dbw,
    azimuth_range_deg=(0, 360),
    elevation_range_deg=(5, 90),
    azimuth_step_deg=2,
    elevation_step_deg=1,
    objective_percentile=99.9,
    refine_levels=2,
)
print(sweep.diagnostics)
```

The input power must be the received power before receive-antenna gain; NaN
marks ineligible links. The operator applies the antenna pattern in a defined
boresight-relative frame, sums simultaneous interferers in linear power, then
scores the temporal percentile of the per-frame aggregate. The result retains
all evaluated orientations and scores, plus the coarse grid. Use progressively
finer coarse steps and compare results to establish angular convergence; local
refinement is not a proof of a global optimum for a coarse or multimodal
response. The same operator can now be enabled as an integrated `RadioLinkAnalyzer`
second pass using `study.pointing_sweep`. The analyzer derives incoming local-ENU
angles and post-propagation interference power before RX antenna gain from the
actual trajectory/link pipeline, then evaluates the configured FS antenna pattern
for each candidate boresight. It reports per-orientation I/N, the best orientation,
the objective percentile, and batch time bounds. Example study configuration:

```json
{
  "pointing_sweep": {
    "enabled": true,
    "azimuth_range_deg": [0, 360],
    "elevation_range_deg": [5, 90],
    "azimuth_step_deg": 2,
    "elevation_step_deg": 1,
    "objective_percentile": 100,
    "refine_levels": 2,
    "refine_factor": 5,
    "top_k": 4
  }
}
```

The integrated `run()` sweep is evaluated over the complete trajectory, not
as a collection of batch-local objectives. Stationary station antenna patterns
and receiver noise are compiled once and accessed through station/ground-point
lookups. Time-varying azimuth, elevation and pre-RX power are spooled to temporary
binary files and accessed through read-only memory maps; the sweep evaluates
these in `time_chunk_size` blocks (default 4096). This avoids retaining the full
time × link arrays in RAM while preserving the exact full-trajectory temporal
objective. Configure `temporary_directory` under `study.pointing_sweep` to select
the scratch filesystem. Scratch disk use remains proportional to frames × links;
the per-frame aggregate series remains proportional to frames. A supplied
per-transmitter PFD mask is currently incompatible with the sweep and is rejected
explicitly, because candidate-dependent mask clipping must be applied inside
the orientation evaluation before the two operators can be combined. Nvis, Nco
and natural PFD remain separate baseline outputs and are not changed by enabling
the sweep. Local refinement is not a proof of a global optimum for a coarse or
multimodal response.


## Compiled study execution layer (0.3.0)

The versioned `satellitic.study` input accepts schema version 2 with typed
propagation profiles and link assignments. Compile a scenario and study using
`RadioStudyRunner`; it resolves propagation profiles against the optional
`pyitu.registry`, validates recommendation editions/status, prepares a
precision-aware `PropagationContext`, and checks that every assigned profile
has an injected adapter before trajectory streaming.

`StudyResult` wraps the radio-link report with a reproducibility manifest and
can be written with `write_json()`. `PropagationOutput` carries attenuation,
model/mode/edition, component outputs and diagnostics. Existing callable
propagation models remain supported for backward compatibility.

The `make_pyitu_p676_batch_adapter(ray_provider)` helper connects the current
pyitu NumPy or JAX P.676 spatial batch integrator. The provider constructs spherical straight-line ray segments, samples a
prepared field or a region manager, and supplies atmospheric states to P.676.
`run_p676_segment_convergence()` and `benchmark_p676_backends()` support
resolution checks and NumPy/JAX timing. The current frame-wise radio analyzer
only accepts deterministic attenuation. Statistical and stochastic modes are represented in the schema
but are rejected by this executor until their dedicated aggregation and
realization operators are implemented. See
`doc/STUDY_EXECUTION_0.3.0.md` for the interface contract and example.

See `doc/ATMOSPHERIC_RAY_INTEGRATION_0.3.2.md` for regional tile planning,
antimeridian handling, convergence checks, backend benchmarking and the
explicit boundary before P.618.

## Terrain diffraction adapter (contract v1.0)

`make_pyitu_terrain_diffraction_adapter(profile_provider)` connects pyitu terrain diffraction to a study propagation profile. Supported profile model identifiers are:

- `itu-r-p.526-16-delta-bullington` — provider returns `profile_distance_km`, `terrain_height_m_amsl`, `tx_antenna_height_agl_m` and `rx_antenna_height_agl_m`.
- `itu-r-p.619-6-p.526-16-slant-path-diffraction` — provider returns `terrain_distance_km`, `terrain_height_m_amsl`, `ray_height_km_amsl`, `apparent_elevation_deg` and `slant_path_length_km`.

The radio pipeline supplies `frequency_hz`; the adapter converts it to GHz for pyitu. The provider supplies one profile per adapter invocation, so terrain acquisition and coordinate/ray geometry remain application responsibilities. `PropagationOutput.terrain_diffraction` carries the frozen v1.0 metadata object; model-specific numerical details remain in diagnostics. Spectrum evaluation returns one contract object per frequency.

Negative apparent elevation is disabled by default. It requires `profile.parameters.allow_negative_elevation=true` and a provider-supplied, independently validated refracted ray profile. This is an explicit engineering gate, not a claim that arbitrary negative-elevation geometries are valid.

## Time-aware statistics

`analysis.statistics.TemporalStatisticsOperator` is the reusable statistics
operator for trajectory-sampled metrics. It reports frame exceedance and
elapsed-time exceedance separately; protection criteria configured with
`time_percentage` are evaluated against the elapsed-time result, not the
fraction of stored frames.

The operator requires finite, strictly increasing timestamps. A continuous
interval contributes only when both endpoint values are present (not NaN) and
the interval is not classified as a trajectory gap. By default, an interval
longer than three times the median sample interval is a gap. Set
`study.statistics.max_gap_s` to use an explicit limit; `gap_factor` controls
the default detector (default 3.0). Gaps are excluded from both the numerator
and denominator of time exceedance. `coverage_percentage` reports the
continuous observed duration divided by the full first-to-last trajectory
span; `unobserved_interval_count` and `unobserved_duration_s` also expose
intervals excluded because of a gap or missing endpoint value, so missing coverage is visible rather than silently treated as clear
or interfering time. Protection criteria require complete time coverage by
default; if any gaps or missing metric intervals remain, `passed` is `null`
rather than an unjustified pass/fail. Set
`study.statistics.require_complete_coverage` to `false` only when an
observed-interval-only decision is explicitly intended.

Within each continuous interval, threshold crossings are linearly interpolated
between endpoint values. The reported time exceedance is the fraction of
continuous observed duration above the threshold. A single-frame trajectory
has frame statistics but no measurable time percentage; time-based protection
criteria therefore have `passed: null` until at least one valid interval is
available.

Frame percentiles use NumPy's deterministic `inverted_cdf` estimator. The
time-weighted percentiles use the same weighted inverted-CDF convention, with
half of each valid interval's duration assigned to each endpoint sample.
This is a reproducible duration-weighted empirical estimator, not a continuous
value-distribution quantile. The analysis result records the estimator and gap
configuration. `TemporalStatisticsOperator` can also be used independently
for other sampled metrics.

Example:

```python
from satellitic.analysis import TemporalStatisticsOperator

stats = TemporalStatisticsOperator(
    percentiles=(50, 95, 99), max_gap_s=30.0
)
result = stats.evaluate(
    timestamps_s=[0.0, 1.0, 2.0, 12.0],
    values=[-20.0, -5.0, 5.0, 10.0],
    threshold=0.0,
)
print(result.as_dict())
```

## Propagation result contract

See [`doc/PROPAGATION_RESULT_CONTRACT.md`](../../../doc/PROPAGATION_RESULT_CONTRACT.md)
for the structural adapter contract, supported result modes and current
statistical-execution boundary.

### Primary I/N and optional ACM I/S diagnostic

The default statistics request is now I/N only. I/S can still be requested
explicitly as a generic statistic, but the ACM I/S diagnostic is a separate,
opt-in analysis configured under `protection.diagnostics.acm_is`. It is not
run unless `enabled: true` and both `modulation` and `coding_rate` are supplied.
The selected mode must exist in each participating receiver's `acm_modes`
list and include a finite `required_cn_db`; there is no implicit QAM mode or
threshold. The diagnostic reports I/S, C/N before and after interference,
ACM margin before and after interference, and consumed margin. It does not
alter the primary I/N protection criteria or pass/fail results.

Example receiver mode declaration:

```yaml
receiver:
  acm_modes:
    - modulation: 256-QAM
      coding_rate: "3/4"
      required_cn_db: 26.0
```

Example study opt-in:

```yaml
protection:
  diagnostics:
    acm_is:
      enabled: true
      modulation: 256-QAM
      coding_rate: "3/4"
```

### User-supplied elevation-dependent PFD masks

A study may supply `protection.pfd_mask` as an ordered set of arrival-elevation
knots. Levels are in dB(W/m²)/MHz at the victim location. The current
interpolation is linear between knots, with endpoint hold outside the supplied
range. Elevation is measured above the local horizon. At least two strictly
increasing knots in [0°, 90°] are required.

```json
"protection": {
  "pfd_mask": {
    "interpolation": "linear",
    "points": [
      {"elevation_deg": 0, "pfd_dbw_m2_mhz": -125},
      {"elevation_deg": 10, "pfd_dbw_m2_mhz": -121},
      {"elevation_deg": 15, "pfd_dbw_m2_mhz": -105},
      {"elevation_deg": 90, "pfd_dbw_m2_mhz": -105}
    ]
  }
}
```

When this object is present, the supplied mask is used directly and mask
assessment/derivation is bypassed. It caps interference-role link power after
propagation and directional receive gain, using the receiver effective
aperture, bandwidth and receiver loss to convert the PFD limit to receiver
input power. Wanted links are not capped. Results contain the exact mask and
`mask_assessment.status = "skipped_user_mask_supplied"`. No population-growth
scaling factor or X(N) rule is embedded. Without a supplied mask, this feature
does not invent one; mask derivation remains a separate study step.

### Full-trajectory FS receive-pointing objective

When `study.pointing_sweep.enabled` is true, `RadioLinkAnalyzer.run()` performs
one deterministic azimuth/elevation optimization over the complete trajectory,
not a per-batch maximum. The default `objective_time_basis: "time"` uses the
shared endpoint-duration weighted inverted-CDF percentile estimator and the
study temporal gap policy. Set it to `"frame"` for an unweighted frame
percentile. The selected orientation also reports the maximum sampled-frame
interference and its trajectory timestamp. One-frame runs fall back to a frame
objective because no temporal duration can be inferred.

The current exact full-run implementation retains pre-receiver-gain link
angles and powers across batches; memory scales with frames × ground points ×
candidate satellites. It should not yet be treated as a bounded-memory option
for multi-million-frame studies. The sweep remains independent of Nvis, Nco and
natural PFD, and remains incompatible with the current per-transmitter PFD-mask
operator pending candidate-dependent mask integration.

### Performance profiling and candidate batching

Set `study.performance.profiling: true` to include stage timings in the
`RadioLinkAnalyzer.run()` result. Geometry, avoidance, antenna/spectral setup,
propagation-adapter execution, link-budget arithmetic and aggregation are
reported separately. See `docs/PERFORMANCE_PROFILE.md` for the stage definitions
and the current NumPy optimization benchmark.

The satellite-to-ground geometry stage is vectorized across ground points and
candidate satellites. Full-trajectory receive-pointing candidate scoring uses
bounded vectorized batches; tune `study.pointing_sweep.candidate_batch_size`
(default 8) together with `time_chunk_size` to control temporary memory.

## Trajectory coordinate-frame adapter

`TrajectoryFrameAdapter` validates the frame declaration in the metadata and
ledger before analysis consumes trajectory vectors. It recognizes the
`main_simulator` modes `ssb_icrf`, `inertial`, `barycentric`, and
`most_massive`; unknown or missing declarations emit a `RuntimeWarning` and
fail closed when a coordinate conversion is attempted. Metadata/ledger frame
conflicts and non-SI units are errors; no implicit unit conversion is made.

The adapter converts selected global TRJ particle columns from the source
inertial frame to a target-body-centred inertial frame by subtracting that
body's position and velocity at each frame. It preserves the inertial axes.
A further body-fixed rotation is only available when the caller supplies an
explicit orientation model (inertial spin axis, angular rate, and optional
prime-meridian angle). It does not infer a geographic orientation from a
spin-axis vector alone.

Trajectory positions, velocities, and frame times are SI (`m`, `m/s`, `s`).
The current TRJ batch time axis is elapsed simulation time from frame zero;
it is not an absolute UTC/TDB epoch. Earth-fixed station geometry and
weather-time alignment therefore still require a separately declared epoch,
time scale, and orientation model.
