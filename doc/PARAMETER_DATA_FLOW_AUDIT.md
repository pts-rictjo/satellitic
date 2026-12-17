# Parameter data-flow audit — satellitic analysis

**Audit date:** 2026-12-17  
**Source baseline:** satellitic 0.3.13 (working tree extracted under
`satellitic-0.3.12`; package metadata declares 0.3.13).  
**Purpose:** distinguish JSON fields that affect numerical results from fields
that are only parsed, retained, validated, or not yet implemented.

This is a source-level audit, not a normative interpretation of WP 5C. A field
being present in a contribution or example does not establish that it is
physically correct, and a field being accepted by the parser does not establish
that it is applied.

## Status vocabulary

- **Consumed:** directly changes selection, geometry, link budget, propagation,
  eligibility, statistics, or protection output.
- **Validation / resolution only:** checked or resolved, but does not itself
  enter the numerical calculation beyond that check/resolution.
- **Provenance / retained:** preserved or reported, but not applied as physics.
- **Partial:** some fields or modes are used; others are not.
- **Not implemented:** accepted or preserved but currently has no calculation
  operator. Do not interpret as zero effect.

## Scenario JSON

| JSON path / field | Status | Data-flow and limitation |
|---|---|---|
| `simulation.trajectory`, `.metadata`, `.ledger` | Consumed | Resolve TRJ and sidecar paths; `TrajectorySource` uses metadata/ledger for global particle indexing and batch reads. |
| `environment.primary_body` | Consumed | Resolves primary-body TRJ index and body-relative ground geometry. |
| `environment.reference_radius_m` | Consumed | Spherical ground-point radius. |
| `environment.body_orientation.model` | Validation / resolution only | Only `uniform_rotation` is accepted; selects the supported rotation interpretation. |
| `environment.body_orientation.spin_axis_inertial`, `.angular_rate_rad_s`, `.prime_meridian_angle_rad` | Consumed | Rotate body-fixed ground points into inertial coordinates. |
| `environment.body_shape` | Validation only | Only `sphere` is accepted. Ellipsoid/WGS84 is not implemented in this engine. |
| `selection.satellite_group`, `.satellite_ids`, `.satellite_parent` | Consumed | Selects population using TRJ metadata/ledger resolution. Group and explicit IDs are intersected/validated by trajectory selection logic. |
| `satellite_groups.*.selection.parent`, `.ids`, `.include`, `.exclude`, `.types`, `.type_ids`, `.name_contains`, `.where` | Partial | Group resolver supports the documented selectors in `TrajectorySource`; confirm any custom selector against its resolver before relying on it. |
| `stations.*.transmitter.frequency_hz`, `.bandwidth_hz` | Consumed | Spectral coupling and link budget inputs; positive values required. |
| `stations.*.transmitter.power_dbw` / `.eirp_dbw` | Consumed | Transmit power or EIRP input to received-power calculation. They are alternative link-budget representations; do not supply inconsistent values. |
| `stations.*.transmitter.loss_db` | Consumed | Applied in transmit link budget. |
| `stations.*.transmitter.emission_mask` | Consumed | Enables mask-integrated spectral quadrature; otherwise flat rectangular overlap at the overlap centre is used. |
| `stations.*.receiver.frequency_hz`, `.bandwidth_hz` | Consumed | Spectral overlap and receiver noise bandwidth. |
| `stations.*.receiver.noise_figure_db` | Consumed | Added to thermal noise calculation. |
| `stations.*.receiver.loss_db` | Consumed | Applied in receiver link budget. |
| `stations.*.antenna` / `.antenna_id` / `.pattern` | Partial | Inline or named antenna pattern is resolved and evaluated. Supported pattern type and coordinate frame are limited by `radio.antenna_gain_dbi` and the link pipeline. |
| `stations.*.antenna.pointing` / `.boresight` | Partial | Effective pointing resolution supports base, scenario override, and study override. Only fixed `local_enu` receive pointing with explicit azimuth/elevation is currently integrated into receive gain. |
| `stations.*.type`, `.role`, arbitrary descriptive properties | Provenance / retained | Not a general operational role resolver. Actual link direction is selected by link `role`; endpoints are selected by station references and transmitter/receiver blocks. |
| `satellite_station_assignments.*` | Consumed in visibility baseline; partial in radio pipeline | Maps satellites to transmitter stations for co-frequency eligibility. Radio links can instead specify a transmitter station or radio-system membership. |
| `satellite_allowed_ground_points.*` | Consumed | Restricts service eligibility to configured ground-point IDs. |
| `terrestrial_points.*.longitude_deg`, `.latitude_deg`, `.height_m` | Consumed | Spherical ground-point geometry. Height changes the radial location. |
| `terrestrial_points.*.receiver_station_ids` / `.stations` | Consumed | Associates a ground point with receiver station IDs and resolves link endpoints. |
| `terrestrial_points.*.allowed` | Consumed | Excludes disallowed points from eligible link selection. |
| `pointing_overrides.*.station_ids`, `.pointing` | Partial | Override precedence is implemented. Random/per-frame sampling is not yet connected to the radio gain calculation. |
| `satellites.*.radio_systems` | Partial | Used as a membership filter when a link references `transmitter_radio_system_id`. |
| `satellites.*.physical_properties` | Not implemented | Preserved but not used for attitude, antenna placement, spacecraft dimensions, beam geometry, or RF calculations. |
| `radio_systems.*.role`, `.station_id` | Partial | Used to resolve transmitter/receiver station IDs and check the declared direction. Not a complete RF system object. |
| `antennas.*.pattern` | Partial | Named antenna patterns are resolved. Satellite-specific attitude and beam-frame transformations are not implemented. |
| `propagation.models` | Provenance / legacy configuration | Not the active profile execution path. Use `study.propagation.profiles` and `.assignments`. |
| `clutter` | Not implemented | Retained but no clutter attenuation/operator is applied. `model: none` is the only safe no-effect declaration. |
| `monte_carlo.variables` | Not implemented | Retained but variables are not sampled/applied by `RadioLinkAnalyzer`. |
| `protection_criteria` | Partial | Parsed and evaluated for supported I/N and I/S types when threshold and time percentage are supplied. Other criterion types return `not_evaluable`. |
| `links.*.type`, `.role`, `.satellite_group`, station IDs, ground-point IDs | Consumed | Resolves satellite-to-ground link population and wanted/interference semantics. Only `satellite_to_ground` is implemented. |
| `links.*.spectral_quadrature_order` | Consumed | Controls quadrature for emission-mask spectral integration. |
| `links.*.propagation_profile` / `.propagation_model` | Consumed through `StudyPlan` | Resolves study profile assignment; legacy field is accepted as profile ID or adapter key. |
| `baseline.minimum_elevation_deg`, `.visibility_elevation_deg` | Consumed by visibility baseline | Baseline NCO/NVIS thresholds; independent from radio-link study visibility/service thresholds. |
| `baseline.ngso_gso_avoidance` / top-level `ngso_gso_avoidance` | Partial | Angular avoidance can constrain service eligibility or suppress transmitter emissions according to explicit `effect`. |

## Study JSON

| JSON path / field | Status | Data-flow and limitation |
|---|---|---|
| `visibility.service_elevation_min_deg` | Consumed | Wanted/service eligibility threshold. |
| `visibility.victim_visibility_min_deg` | Consumed | Interference victim visibility threshold. |
| `execution.chunk_frames` | Consumed | TRJ batch size. |
| `execution.precision` | Consumed | Selects trajectory execution precision; `auto` follows source precision policy. |
| `execution.assignment_sampling` | Validation only | Only `per_frame` is accepted; it does not select alternative modes today. |
| `execution.realizations` | Not implemented in radio analysis | Parsed as `StudyRecipe.realizations`, but `RadioLinkAnalyzer.run()` does not execute this number of realizations. |
| `execution.seed` | Partial / not connected globally | Parsed by `StudyRecipe`; not currently a run-wide random seed for radio-link Monte Carlo. |
| `geometry.max_position_quantization_m` | Validation / recipe metadata | Parsed and validated in `StudyRecipe`; not a general radio geometry accuracy control in `RadioLinkAnalyzer`. |
| `propagation.profiles.*.model`, `.edition`, `.mode`, `.backend`, `.adapter` | Consumed / validated | Compiled into propagation profiles; deterministic mode is the supported frame-value path. Statistical curves are not frame-level losses. |
| `propagation.profiles.*.parameters` | Partial | Passed to adapter through profile; the adapter determines which parameters have physical effect. Unknown parameters are not universally interpreted. |
| `propagation.profiles.*.environmental_data` | Consumed by adapter context | Passed through to adapter; not independently loaded or interpreted by the link pipeline. |
| `propagation.assignments` | Consumed | Maps link IDs or link types to profiles. |
| `statistics.metrics` | Consumed | Selects I/N and/or I/S summaries. |
| `statistics.percentiles` | Consumed | Computes requested percentiles. |
| `statistics.max_gap_s`, `.gap_factor` | Consumed | Temporal coverage/gap handling. |
| `statistics.require_complete_coverage` | Consumed | Controls whether protection result can be evaluated without complete temporal coverage. |
| `protection.criteria` | Partial | I/N and I/S threshold/exceedance criteria supported. Capacity/FDP criteria require separate implementation. |
| `protection.pfd_mask` | Consumed, but narrow meaning | Per-transmitter received-power cap at the victim; not aggregate PFD after summation and not a mask-compliance derivation. |
| `protection.ngso_gso_avoidance` | Partial | The current pipeline reads avoidance from scenario baseline/top-level, not a general study-level protection field. Do not assume this path is active. |

## Key physical-model boundaries

1. **Geometry:** spherical body plus uniform rotation. The implementation is not
   WGS84/ellipsoidal even if a study uses an Earth reference radius numerically
   equal to an equatorial radius.
2. **Receiver pointing:** fixed local ENU pointing is transformed to a defined
   boresight-relative frame. Random receiver pointing and per-frame sampling are
   not yet applied to link gains.
3. **Satellite antenna:** TX pattern angles are currently generated in a nadir /
   along-track frame. No spacecraft attitude quaternion, beam steering law, or
   target-point geometry is yet applied.
4. **Propagation:** the study profile and adapter contract are active, but the
   caller must provide/register an adapter. P.676 spatial integration requires
   atmospheric ray segments from a provider. Missing propagation is not silently
   treated as zero attenuation.
5. **PFD:** natural/unmasked PFD and aggregate PFD constraints must remain
   separately named and implemented. The current mask cap is a per-link power
   cap and must not be reported as aggregate mask compliance.
6. **Statistics:** current time-percentage evaluation uses elapsed-time
   threshold crossing and explicit coverage/gap diagnostics. It is not a
   stochastic propagation model or Monte Carlo confidence interval.
7. **Monte Carlo:** a configuration declaration is not an executed realization.
   Random pointing helper functions exist, but the end-to-end radio pipeline
   does not yet orchestrate realization sampling.

## Immediate follow-up actions

- Add a runtime configuration audit to preflight so configured-but-inactive
  sections are visible in every run manifest.
- Decide whether active clutter and Monte Carlo declarations should fail fast
  until operators exist, rather than merely being retained.
- Implement deterministic FS azimuth/elevation sweep and worst-case refinement.
- Implement random/per-frame pointing and satellite attitude/beam frames with
  explicit reproducibility and provenance.
- Split per-transmitter received-power caps from aggregate PFD constraints.
- Add output fields for natural PFD independent of any mask.
