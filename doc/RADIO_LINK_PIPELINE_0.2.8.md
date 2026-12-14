# Radio link pipeline 0.2.8

This release introduces `RadioLinkAnalyzer`, a first scenario-driven
satellite-to-ground link construction path. It shares the scenario, study,
trajectory reader, group resolver, global TRJ index mapping, visibility and
NGSO-GSO avoidance operator already used by the baseline analysis.

See `src/satellitic/analysis/README.md` under **Scenario-driven radio-link
pipeline (0.2.8)** for the input schema, API and physical scope/limitations.

## Audit invariants

- All resolved populations are global TRJ particle indices.
- The sparse read set is the union of the primary body, link candidate groups,
  and the independently resolved GSO comparison group.
- `TrajectoryBatch.particle_indices` is used to map global indices to the
  batch-local particle axis; unrelated TRJ columns are not read.
- GSO/candidate overlap is removed before the avoidance operation.
- Ground and satellite positions are differenced in the same inertial frame.
- Ground receive directions are rotated to body-fixed ENU; satellite transmit
  directions use a deterministic nadir/along-track local frame.
- Visibility, service, avoidance and per-link spectral eligibility remain
  distinct masks.
- Conducted power and EIRP have different TX-gain treatment.
- Interference and wanted signal populations are aggregated separately in
  linear power before conversion to dB.
- A requested propagation model must be supplied and return finite non-negative
  dB attenuation; no implicit zero-loss fallback is allowed.

The current geometry and atmospheric limitations are listed in the analysis
README. This is a connected first slice, not yet the complete end-to-end
regulatory study engine.
