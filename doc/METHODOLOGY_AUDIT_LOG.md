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
