# AI 1.10 / WP 5C methodology and implementation audit log

**Audit date:** 2026-12-17  
**Source archive:** `satellitic-pfd-mask-0.3.13.zip`  
**Package metadata:** `satellitic` 0.3.13 (`pyproject.toml`)  
**Audit status:** first-pass source trace completed; fixed local-ENU receive boresight integration implemented and tested; broader station-role and satellite-attitude work remains open.

This log is a durable record of findings, decisions, open questions and verification. It is intentionally not a declaration that WP 5C methods are authoritative. Published contributions are treated as reproducible study cases and evidence of practice; physical validity, numerical validity and sensitivity are assessed independently.

## 1. Audit principles

1. **Reproduce without endorsing.** A published method must be representable as a named configuration, but must not become an implicit default merely because it was used in a contribution.
2. **Separate geometry, operations and radio effects.** Visibility, service eligibility, beam assignment, emissions and victim interference are distinct states.
3. **No silent defaults for consequential physics.** Missing pointing, antenna attitude, power, receiver noise, propagation or mask semantics must be explicit, rejected, or handled by a declared sensitivity case.
4. **Preserve provenance.** Every stochastic result must retain its seed, sampling policy, selected population and configuration hash or equivalent manifest.
5. **No population scaling law.** Do not introduce an X(N) correction. Population effects must be computed through experiments with explicit populations and selection rules.
6. **Keep natural PFD independent.** Unmasked natural PFD characterization must be available independently of candidate emission masks and protection evaluation.
7. **Do not conflate standards compliance with model availability.** A pattern or propagation recommendation outside its stated scope may be used only as an explicit sensitivity/engineering assumption with a warning and provenance.

## 2. Source baseline and verification

The supplied archive is internally named `satellitic-0.3.12` as a directory, but its `pyproject.toml` declares package version **0.3.13**. The earlier preliminary note that package metadata identified 0.3.12 was incorrect; the package metadata is authoritative for this archive.

Command used:

```bash
PYTHONPATH=src python -m pytest -q tests/analysis tests/test_atmospheric_ray_geometry.py
```

Result:

```text
63 passed, 14 skipped in 1.13s
```

A first attempt without `PYTHONPATH=src` failed during collection because this is a `src/` layout and the package was not installed in the environment. That was an invocation/environment issue, not a source test failure. The passing result above is the valid baseline for the focused analysis and atmospheric geometry tests; it is not the full project test suite.

## 3. Implementation trace: confirmed findings

### 3.1 Scenario and station parsing

- `analysis/scenario.py` stores stations as dictionaries and exposes `effective_pointing(station_id, study)`.
- Pointing precedence is station antenna `pointing`/`boresight`, then scenario overrides, then study overrides.
- Station transmitter and receiver dictionaries are used by `RadioLinkAnalyzer` to obtain RF parameters.
- `radio_systems` can identify a transmitter/receiver station, and satellite configs can list radio-system IDs.
- Satellite configuration is parsed and validated for selected fields, but parsing a physical satellite parameter does not by itself prove it enters the RF link budget.

**Finding:** the data model is flexible but not yet a strict role-aware space-station / Earth-station / FS-station model. The actual link calculation is driven by station `transmitter` and `receiver` dictionaries. Separate Earth-station operational behaviour (tracking, gateway/user terminal role, association with a serving satellite/beam) is not implemented as a distinct link endpoint model.

### 3.2 Pointing and antenna gains

- `analysis/pointing.py` resolves fixed and random direction samples. Random uniform sampling uses uniform azimuth and uniform sine of elevation, which is uniform in solid angle over the specified angular domain.
- `AnalysisScenario.effective_pointing()` resolves configuration and overrides.
- `analysis/link_pipeline.py` calculates TX gain using `_local_satellite_angles()` in a deterministic nadir/along-track frame.
- RX gain is evaluated using the absolute local ENU azimuth/elevation of the incoming path.
- Before this increment, the link pipeline did not call `effective_pointing()` or `resolve_pointing()` when evaluating either antenna gain. The current increment now applies fixed receiver pointing in `local_enu` to the RX pattern. The boresight-relative frame uses the direction of increasing azimuth as its local x-axis and the upward tangent as its y-axis, fixing roll explicitly. The configured boresight maps to pattern coordinates (0°, 0°).

**Remaining finding:** TX pointing is still not integrated. TX gain remains evaluated in a deterministic nadir/along-track frame and does not model spacecraft attitude or arbitrary beam boresight. Random, target, tracking and non-local-ENU receiver pointing are deliberately rejected by the new integration rather than silently ignored.

**Required follow-up:** add sampled receiver pointing and explicit sweep/refinement operators; define satellite attitude/beam-frame conventions and apply them to TX patterns only after that convention is tested.

### 3.3 Population, visibility and selection

- The visibility and link pipeline preserve global trajectory indices for selected satellite populations.
- The link pipeline distinguishes wanted-link eligibility from interference-link eligibility. Interference is not suppressed merely because a satellite is not permitted to serve the victim ground point.
- NGSO-GSO avoidance has separate service-only and transmitter-suppression interpretations.
- The current radio link path does not implement a general Nco selection operator with selectable random fixed-count, minimum angular separation, equal-angular-separation and all-eligible modes.

**Finding:** the distinction between visibility, service and interference is a strong foundation. However, Nco selection methodology must become a separately configurable operator and must not be conflated with visibility or serving permission.

### 3.4 Radio-link and station parameter use

- Link definitions resolve a transmitter station and receiver station and require transmitter/receiver RF frequency and bandwidth.
- TX power/EIRP, losses, antenna pattern, receiver bandwidth and receiver noise properties are used in the link budget.
- Satellite metadata/configuration is used to select satellites declaring a radio system, but the code trace does not show general use of all satellite physical properties (e.g. attitude, beam state, per-satellite power control) in the RF calculation.
- Multiple receiver station identities at one ground point are rejected rather than silently combined.

**Finding:** some station RF fields are operationally consumed; a generic statement that all space-station and Earth-station parameters are used would be incorrect. The parameter data-flow audit must enumerate each field as consumed, validation-only, provenance-only or currently unused.

### 3.5 Spectrum, propagation and protection

- Rectangular spectral overlap and paired TX emission/RX filter masks are supported.
- Mask-bin overlap is validated to avoid double counting.
- Interferers are aggregated in linear power before conversion to dB.
- Injected propagation adapters are supported; missing requested adapters fail rather than silently assuming zero loss.
- The current `RadioLinkAnalyzer` accepts deterministic attenuation only. Non-deterministic/statistical results are rejected pending dedicated study operators.
- Short-/long-term protection evaluation and stochastic antenna/pointing Monte Carlo are documented as incomplete in the analysis README.
- Supplied PFD mask processing caps per-satellite received power at the victim and converts it to receiver input power. This is not equivalent to an aggregate-PFD constraint applied after summing all satellites.

**Finding:** the current mask semantics must be named precisely as a per-satellite cap in the present implementation. An aggregate mask requires a separate operator and tests; it must not be silently inferred from the same configuration field.

## 4. Methodology comparison matrix

The following methods should be supported as alternatives where physically meaningful. None is automatically the uniquely correct answer.

| Topic | Reproduction options | Independent validity/sensitivity checks |
|---|---|---|
| Nco selection | Random fixed count; minimum angular separation; equal angular separation; all eligible | Selection bias, seed sensitivity, angular clustering, time continuity, system scheduling plausibility |
| Non-Nco beams | Random Earth-surface targets; explicit target distribution; operational target/beam state | Beam visibility, Earth intersection, sidelobe contribution, target population and dwell-time sensitivity |
| FS pointing | Fixed az/el; regular azimuth/elevation grid; worst-case search; statistical distribution | Coverage of maxima, angular resolution convergence, roll assumptions, operational antenna alignment |
| Earth-station role | Gateway; user terminal; feeder link; associated beam target; collocated station | Avoid double-counting, correct endpoint/link direction, tracking and association consistency |
| GSO population | Explicit discrete arc; operational GSO set | Arc spacing convergence, orbital longitude selection, worst-case azimuth coverage |
| Propagation | Free-space; P.676; P.452; P.619 combinations as appropriate | Recommendation scope, atmosphere source, path geometry, frequency/height validity, deterministic/statistical interpretation |
| PFD constraints | Per-satellite; per-beam; aggregate at victim | Apply at correct reference surface and bandwidth; sum in linear units; verify order of operations |
| Earth geometry | Spherical; WGS84 geodetic | Coordinate datum, local vertical, ellipsoid-vs-sphere sensitivity, frame transformations |
| Temporal sampling | Fixed cadence; adaptive/event-focused | Convergence of exceedance percentiles, missed short events, aliasing and runtime |

## 5. Agreed modelling decisions

- Treat WP 5C compilation studies as named benchmark recipes, not as defaults or truth.
- Keep the PTB reference case separate from other WP 5C reference configurations; do not combine their frequencies, site heights, Nco values, populations or propagation assumptions into a hybrid.
- Retain Nvis, Nco and natural PFD as baseline outputs before mask/protection stages.
- Do not use population scaling such as X(N).
- Do not silently interpret an Earth station as an additional victim receiver.
- Do not use random-only pointing as the universal default.
- Use deterministic sweeps and refinement for unknown FS victim pointing; use tracking for a defined Earth-station-to-satellite association; use Earth-surface target distributions for Earth-pointed satellite beams.
- Keep short-/long-term I/N as primary AI 1.10 criteria; I/S, ACM and FDP/capacity effects remain secondary supporting diagnostics.

## 6. Open implementation tasks, ordered

### A. Parameter data-flow ledger

Create a machine-readable or tabular field ledger for each station and satellite parameter. Each field must be classified as `consumed`, `validated_only`, `provenance_only`, `unused`, or `unsupported`. Add tests that demonstrate a consumed field changes a relevant physical output and an unsupported field raises or produces an explicit warning.

### B. Antenna frame and pointing integration

- Define a right-handed local antenna frame and boresight/roll convention.
- Convert incoming/outgoing LOS into antenna-relative azimuth/elevation.
- Integrate `effective_pointing()` and `resolve_pointing()` into link execution.
- Support deterministic per-run and per-frame samples with explicit seeds.
- Add spacecraft attitude support separately from the nadir/along-track fallback.
- Add invariance tests: rotate boresight and verify gain changes as expected; isotropic patterns remain invariant; zero-offset boresight reproduces current reference angles.

### C. Explicit station roles and endpoint graph

- Model space-station transmitter, Earth-station terminal/gateway, and FS victim receiver as distinct roles.
- Make link direction and endpoint roles explicit.
- Ensure Earth stations are not implicitly aggregated as victims.
- Ensure all configured transmitter parameters (including per-satellite overrides) have a defined precedence and provenance.

### D. Nco and beam-state operators

- Add independent Nco selection strategies and record selected global TRJ indices per frame or reproducible selection state.
- Preserve unselected visible transmitters for non-Nco interference modelling.
- Add target assignment models for explicit targets, random Earth-surface targets, and operational beam states.
- Test deterministic replay and correct global-index mapping.

### E. PFD and protection semantics

- Rename/document the current cap as per-satellite.
- Implement aggregate PFD constraints as a separate pre/post-aggregation operator according to the actual mask definition.
- Keep natural unmasked PFD outputs.
- Add tests for order-of-operations and linear-power aggregation.

### F. Temporal and propagation assessment

- Add explicit statistical propagation operators rather than mixing them into deterministic attenuation.
- Evaluate exceedance percentages with coverage/gap diagnostics and convergence tests.
- Keep P.452/P.619 path geometry and applicability validation explicit.

## 7. Parameter data-flow ledger (first pass)

| Parameter / field | Current classification | Evidence / limitation |
|---|---|---|
| `transmitter.frequency_hz`, `bandwidth_hz` | consumed | Spectral coupling and link-budget calculation |
| `transmitter.power_dbw` / `eirp_dbw` | consumed | Conducted power receives TX gain; EIRP must not receive it twice |
| `transmitter.loss_db` / `receiver.loss_db` | consumed | Subtracted in the received-power calculation |
| `receiver.frequency_hz`, `bandwidth_hz` | consumed | Spectral overlap and receiver noise/reference bandwidth |
| `receiver.noise_figure_db` / temperature | consumed where configured | Thermal noise calculation |
| Station antenna pattern | consumed | TX in nadir/along-track; RX in absolute ENU unless fixed `local_enu` pointing is configured |
| Station `antenna.pointing` / `boresight` | partially consumed | Fixed RX local-ENU az/el only; override precedence is parsed; TX, random, target and tracking not yet consumed by link gain |
| `radio_systems[id].role`, `station_id` | consumed | Resolves station endpoint and checks transmitter/receiver role |
| Satellite `radio_systems` membership | consumed | Filters selected satellites to those declaring the TX system |
| Satellite physical/attitude/beam parameters | currently unused by generic link gain | No general attitude quaternion, beam state, per-satellite power control or beam-target transformation in current link calculation |
| `ground_points` location and height | consumed | Geometry, local angles and propagation adapter inputs |
| `ground_points.receiver_station_ids` | consumed | Receiver-to-ground-point association and consistency validation |
| Study pointing overrides | parsed / partially consumed | Used for fixed RX local-ENU pointing; unsupported models now fail explicitly at link evaluation |

This ledger is a first pass, not an exhaustive field-by-field inventory of every accepted JSON key. Additional fields must be traced before claiming that all station parameters are used.

## 8. Immediate next implementation increment

The next source change should extend the parameter ledger into exhaustive schema coverage and implement explicit station roles. Then add deterministic RX angular sweep/refinement and per-run/per-frame pointing samples. Do not apply the current pointing API to satellite TX antennas until a spacecraft attitude/beam-frame convention is implemented. Nco operators and PFD semantics follow as separate increments.

## 9. Change log

| Date | Change | Evidence/status |
|---|---|---|
| 2026-12-17 | Initial source audit and focused test baseline | Source inspected; baseline 63 passed, 14 skipped |
| 2026-12-17 | Fixed receive boresight integration | `link_pipeline.py` applies fixed local-ENU boresight-relative angles; tests cover boresight centring, azimuth sign and explicit rejection of unsupported pointing; 65 passed, 14 skipped |
| 2026-12-17 | Full-suite collection attempt | Blocked by existing import of missing `satellitic.gravity_validation` from `src/satellitic/validation/test_gravity_validation.py`; focused analysis suite and compileall remain clean |
| 2026-12-17 | Corrected archive/package version identification | `pyproject.toml` declares 0.3.13 |

## 2026-12-17 — Parameter data-flow audit, pass 1

### Scope

Traced the scenario/study JSON fields used by `AnalysisScenario`, `StudyRecipe`,
`StudyPlan`, `RadioLinkAnalyzer`, visibility baseline, pointing, antenna,
propagation, protection, and PFD-mask operators. The detailed ledger is in
`docs/PARAMETER_DATA_FLOW_AUDIT.md`.

### Important findings

- JSON parsing and preservation are not evidence of physical use. In particular,
  `satellites.*.physical_properties`, `clutter`, and `monte_carlo.variables` are
  currently accepted/preserved but do not alter the radio-link result.
- `satellites.*.radio_systems` is consumed only as a membership filter when a
  link names `transmitter_radio_system_id`; the broader radio-system model is
  not a general satellite RF configuration engine.
- Station `type` and `role` are not the operational role resolver. The link's
  `role` controls wanted/interference treatment; transmitter/receiver property
  blocks and radio-system references determine the actual link endpoints.
- Antenna pattern references are consumed. Fixed receiver `local_enu` pointing
  is integrated; random pointing can be sampled by `pointing.py` but is not yet
  integrated into `RadioLinkAnalyzer`. Satellite TX pattern coordinates remain
  nadir/along-track, not attitude/beam-frame.
- Scenario-level `propagation.models` is not the active propagation registry.
  The executed profiles and assignments are in the study JSON and are compiled
  by `StudyPlan`; adapters still need to be registered by the caller.
- `study.execution.realizations` is parsed as `StudyRecipe.realizations`, but
  the radio-link `run()` does not perform that many Monte Carlo realizations.
  `seed` is parsed but does not yet seed a full analysis-wide random process.
- The user-supplied PFD mask is applied as a per-transmitter received-power cap
  at the victim receiver. It is not an aggregate-PFD-after-summation constraint
  and does not constitute a mask derivation or a compliance assessment by
  itself. The result labels this as a user-supplied mask evaluation.
- Clutter is not applied. The spherical-body/uniform-rotation geometry remains
  the active geometry model; no ellipsoidal/WGS84 geodesy is applied here.

### Audit disposition

No WP5C method is elevated to normative truth by this audit. Unsupported
parameters are recorded as such and must be either implemented with tests,
rejected when they imply active physics, or explicitly marked as provenance-only.
The next implementation increment should be deterministic FS azimuth/elevation
sweep and local worst-case refinement, keeping visibility and natural PFD
baselines separate from protection masks.

### Verification — parameter audit pass 1

- `PYTHONPATH=src python -m pytest -q tests/analysis tests/test_atmospheric_ray_geometry.py` — **65 passed, 14 skipped**.
- `python -m compileall -q src tests` — passed.
- This increment is documentation/source-trace only; no numerical operator or physical result changed.


## 10. Integrated deterministic FS receive-pointing sweep (2026-12-17)

### Implementation

- Connected `sweep_receiver_pointing()` to `RadioLinkAnalyzer` through the optional `study.pointing_sweep` object.
- The analyzer now retains, for interference links only, post-propagation/free-space received power before receive-antenna gain, together with the actual incoming local-ENU azimuth/elevation. The sweep reuses the configured FS receive antenna pattern and sums simultaneous contributions in linear power.
- `iter_results()` exposes a per-ground-point result containing best azimuth/elevation, worst-case I/N, interference power, objective percentile, evaluated orientations and diagnostics.
- `run()` reports each batch's sweep and the worst batch/orientation per ground point. The default objective is the 100th percentile (batch maximum); the maximum over batch maxima is exact for the complete run. Percentiles below 100 are batch-local and are explicitly labelled as such, not represented as a global time percentile.
- The feature is opt-in. Nvis, Nco, natural PFD, visibility, service and transmitter eligibility are not modified by the sweep.

### Configuration and limitations

The feature is configured under `study.pointing_sweep` with `enabled`, azimuth/elevation ranges and steps, `objective_percentile`, `refine_levels`, `refine_factor` and `top_k`. The search uses the existing coarse-grid plus local-refinement operator. The coarse grid remains a material convergence parameter; refinement is not a proof of global optimality.

A supplied per-transmitter PFD mask is explicitly rejected when the sweep is enabled. The existing mask is applied per transmitter after receive gain, so the cap is candidate-boresight-dependent; applying it to pre-RX-gain aggregate power would be physically inconsistent. A future implementation must evaluate mask clipping per transmitter and per candidate orientation before aggregation.

### Verification

- Added an integration test that exercises the real `RadioLinkAnalyzer` trajectory/link pipeline, verifies sweep I/N against the existing fixed-orientation result for a constant-gain antenna, and checks the `run()` summary.
- Focused command: `PYTHONPATH=src python -m pytest -q tests/analysis tests/test_atmospheric_ray_geometry.py`
- Result: `70 passed, 14 skipped`.
- `python -m compileall -q src tests` passed.

### Interpretation

This increment makes the sweep a reproducible pipeline result, not a standalone utility. It does not yet solve spacecraft attitude/beam pointing, random receiver pointing, a globally time-weighted percentile across arbitrary chunk boundaries (except the exact 100th-percentile maximum), or candidate-dependent PFD-mask interaction. Those remain explicit follow-up work.

## 11. Full-trajectory FS pointing objective and timestamp attribution (2026-12-17)

### Implementation

- The pointing sweep now accepts the actual trajectory timestamps and supports a
  time-weighted objective using the same `TemporalStatisticsOperator` as the
  protection statistics. The configured `objective_percentile` is therefore
  no longer silently interpreted as an unweighted frame percentile when real
  timestamps are supplied.
- `objective_time_basis` can be `time` (default) or `frame`. Time weighting
  uses the documented endpoint-duration weighted inverted-CDF estimator and
  the configured gap policy. A one-frame run has no measurable duration and
  explicitly falls back to a frame objective.
- The selected orientation is evaluated again over every frame to report the
  worst observed interference frame and its trajectory timestamp, separately
  from the percentile objective. The result also reports temporal coverage,
  gap counts and valid duration.
- `RadioLinkAnalyzer.run()` now performs one global orientation search per
  receiver/ground point. The initial implementation concatenated the pre-RX
  arrays in RAM; the subsequent bounded-memory increment below replaces that
  retention with temporary memory-mapped spools and chunked evaluation. The
  full-trajectory result is exposed under
  `pointing_sweep.worst_result_by_ground_point`; the previous summary key is
  retained as a compatibility alias.
- Nvis, Nco, natural PFD, link eligibility and propagation calculations remain
  unchanged. The sweep still cannot be combined with the existing per-TX PFD
  mask operator because candidate-dependent mask application is not yet
  implemented.

### Resource and interpretation limits

- This section's original in-RAM limitation was superseded by audit entry 12.
- The timestamp attached to `worst_timestamp_s` is the actual sampled frame
  with the maximum interference for the globally selected orientation. It is
  not an interpolated continuous-time maximum.
- The time-weighted percentile is a sampled, endpoint-duration estimator; it
  does not imply a continuous physical model between samples. Gaps are handled
  by the configured temporal-statistics policy.

### Verification

- Added a test showing that irregular sample spacing can produce a different
  time-weighted and frame-weighted percentile, and that the worst timestamp is
  attributed to the correct frame.
- Focused command: `PYTHONPATH=src python -m pytest -q tests/analysis tests/test_atmospheric_ray_geometry.py`
- Result: **71 passed, 14 skipped**.
- `python -m compileall -q src tests` passed.

## 12. Stationary lookup and disk-backed full-trajectory sweep (2026-12-17)

### Design decision

- Stationary receiver/transmitter antenna patterns are compiled once per station
  into `_antenna_pattern_by_station`; the frame loop performs a station-ID lookup.
- Receiver thermal-noise values are calculated once per ground point and kept in
  `_noise_dbw_by_point`; the frame loop references this immutable array rather
  than rebuilding the values per batch.
- Other scenario constants (resolved link definitions, global trajectory indices,
  station IDs, ground-body geometry) remain analyzer-owned state and are not
  serialized into the time stream.
- Only genuinely time-varying sweep inputs (incoming azimuth, elevation and
  pre-RX-gain interference power) are appended to three temporary binary files
  per receiver/ground point. These are reopened as read-only NumPy memory maps.
- The full-trajectory sweep processes those maps in `time_chunk_size` blocks.
  Link-level temporary arrays are therefore bounded by chunk size × candidate
  satellites, rather than total frames × candidate satellites. The exact
  per-frame aggregate series (one scalar per frame) is retained for the exact
  configured temporal percentile and worst-frame attribution.
- Temporary storage is automatically removed after `run()` completes.
  `study.pointing_sweep.temporary_directory` can select the scratch filesystem;
  `time_chunk_size` defaults to 4096 and controls the RAM/disk-I/O tradeoff.

### Numerical and operational properties

- No histogram approximation or batch-percentile approximation is introduced.
  Candidate scores still use the same time-weighted endpoint-duration
  inverted-CDF estimator over the complete timestamp vector.
- Each batch is spooled in trajectory order. The link-axis length is checked
  between batches and each spool's byte length is checked against the final
  frame count before mapping, preventing silent shape/index drift.
- A ground point with no eligible interferers in one batch contributes NaN
  samples for that batch; it is not dropped from the full trajectory. A point
  with no eligible interferers over the entire run is reported as such.
- Static antenna patterns are also cached for the regular transmitter/receiver
  link calculations, not just for the sweep.

### Remaining limits

- Scratch usage is still O(frames × ground points × candidate satellites) on
  disk (three float64 values per time/link sample). This is intentional: it
  trades RAM pressure for sequential scratch I/O while preserving exact data.
- Per-orientation aggregate series and timestamps remain O(frames) in RAM;
  memory no longer scales with the full time × link matrix, but it is not
  strictly constant in trajectory duration.
- Candidate orientations are still evaluated serially. JAX/GPU batching or
  parallel candidate evaluation is a separate optimization and must preserve
  deterministic ranking and temporal weighting.
- A user should place `temporary_directory` on a filesystem with sufficient
  free space and preferably local high-throughput storage.

### Verification

- Added a memmap/chunk equivalence test comparing chunk sizes 3 and 100 over
  irregular timestamps and NaN eligibility. Candidate ordering and scores agree.
- Focused command: `PYTHONPATH=src python -m pytest -q tests/analysis tests/test_atmospheric_ray_geometry.py`
- Result: **72 passed, 14 skipped**.
- `python -m compileall -q src tests` passed.

## 13. Geometry/propagation profiling and vectorized candidate evaluation (2026-12-17)

### Profiling support

- Added opt-in `study.performance.profiling: true` instrumentation to
  `RadioLinkAnalyzer.run()`.
- The profile separates ground transform, satellite-ground geometry, avoidance,
  antenna/spectral setup, injected propagation adapter execution, link-budget
  arithmetic, population aggregation, per-batch pointing sweep and global
  full-trajectory pointing sweep.
- Output reports wall seconds, call counts, mean per call, last array shape and
  relative share of instrumented stage time. Disabled runs report null and do
  not add timer calls inside these stages.
- A test confirms that geometry and propagation stages are reported separately
  and that profiling is opt-in.

### Geometry vectorization

- Added bounded ground-point block processing in the satellite-to-ground
  geometry stage; each block vectorizes over candidate satellites. The default
  `geometry_ground_chunk_size` is 1 to retain low temporary-memory behavior;
  larger blocks are configurable for workload-specific tuning.
- Inertial-to-body-fixed LOS rotation and ENU projection operate over each
  bounded block. The spherical local-vertical elevation definition,
  eligibility masks and global satellite index ordering are preserved.
- Synthetic benchmark: 64 frames × 4 points × 1,024 satellites, seven
  repetitions, median 0.0507 s for block size 1 and 0.0550 s for block size 2.
  Returned distance/azimuth/elevation/LOS arrays were bitwise identical. This
  does not demonstrate a geometry speedup; block size 1 remains the default.

### Vectorized pointing candidates

- Candidate boresights are evaluated in bounded
  `candidate_batch_size × time_chunk_size × link_count` blocks.
- Exact time-weighted/frame-weighted percentile scoring remains unchanged;
  temporal statistics are still evaluated separately for each candidate.
- The final selected orientation is still re-evaluated for worst sampled frame
  and timestamp attribution.
- `candidate_batch_size` defaults to 8 and is configurable in
  `study.pointing_sweep`.
- Static per-link work is compiled outside the stream: global-to-local
  candidate-column maps, transmitter-assignment masks, permitted service-area
  masks, receiver pointing definitions, spectral-overlap components/frequency
  nodes, and propagation-adapter references. Batch processing uses these
  immutable lookups rather than rebuilding them for every frame batch.
- Added scalar-reference equivalence coverage, including a vertical boresight
  case, plus existing memmap/chunk equivalence tests.
- Synthetic CPU benchmark: 256 frames × 128 links × 240 orientations gave
  2.1278 s scalar, 1.8192 s vectorized batch 1, 1.2169 s batch 8, and 1.4588 s
  batch 32. This is an illustrative microbenchmark only.

### JAX decision

- JAX was deliberately not introduced into production geometry or sweep code.
  The current CPU/NumPy/memmap/adapter boundary means host-device transfer,
  compilation and synchronization must be included in any credible comparison.
- The NumPy vectorized path remains the numerical reference. A future JAX
  experiment should be limited to a profile-identified kernel and compared
  against NumPy with compilation and transfer costs reported separately.

### Verification

- Added profile tests for stage separation and opt-in behavior.
- Compiled invariant per-link data before streaming: candidate/global-local
  lookups, transmitter assignment masks, permitted service masks, receiver
  pointing, spectral components/frequency nodes and propagation adapter
  references. Receiver antenna patterns and receiver noise remain cached by
  station/point.
- Added vectorized candidate-score comparison against the scalar angle/gain
  reference over irregular timestamps and a tabulated antenna pattern.
- Focused command: `PYTHONPATH=src python -m pytest -q tests/analysis tests/test_atmospheric_ray_geometry.py`.
- Result: **75 passed, 14 skipped**; `python -m compileall -q src tests` passed.
- Full repository collection remains blocked by the known missing
  `satellitic.gravity_validation` module imported by
  `src/satellitic/validation/test_gravity_validation.py`; no full-suite pass is
  claimed.
