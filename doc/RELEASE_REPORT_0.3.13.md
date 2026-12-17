# satellitic 0.3.13 — configurable elevation-dependent PFD mask

## Scope

This increment adds the `satellitic` side of the terrain/diffraction boundary. Propagation equations remain in `pyitu`; `satellitic` accepts profile-provider output and carries the stable `TerrainDiffractionResult` contract v1.0 through its propagation output.

## Implementation

- Added `PyITUTerrainDiffractionAdapter` and `make_pyitu_terrain_diffraction_adapter` in `satellitic.analysis.study`.
- Supported profile IDs:
  - `itu-r-p.526-16-delta-bullington` (terrestrial §4.5).
  - `itu-r-p.619-6-p.526-16-slant-path-diffraction` (Earth-space P.526 §4.6 using caller-supplied P.619 ray heights).
- The profile provider supplies one terrain/ray profile for each adapter invocation. This keeps DEM selection, datum handling, ray construction and geospatial transformations outside the propagation adapter.
- The adapter converts frequency from Hz to GHz and supports spectrum evaluation.
- `PropagationOutput.terrain_diffraction` carries the v1.0 contract object. Provider-supplied `data_quality` metadata is passed into that contract.
- Negative apparent elevation is disabled by default and requires `profile.parameters.allow_negative_elevation=true` plus caller-supplied validated ray heights.
- `pyitu` remains optional and is imported lazily.

## Tests

- `tests/` suite: 135 passed.
- `python -m compileall -q src tests`: passed.
- New tests cover terrestrial scalar and spectrum evaluation, v1.0 contract propagation, provider-supplied DEM quality metadata, and negative-elevation gating.

## Boundary and limitations

- No terrain raster sampling, datum conversion, refracted-ray construction or trajectory indexing is performed by this adapter. Those remain the responsibility of the profile provider and analysis geometry pipeline.
- One path profile is evaluated per adapter call; link/time batch profile construction is intentionally left to the provider.
- The adapter currently supports deterministic diffraction only. Statistical ducting/scintillation remains a separate propagation mechanism and is not mixed into terrain diffraction.

## AI 1.10 supplied elevation-dependent PFD mask support

- Added `study.protection.pfd_mask` with ordered `{elevation_deg, pfd_dbw_m2_mhz}` knots.
- A supplied mask is validated and applied directly as an arrival-elevation-dependent cap on aggregate per-satellite received power at each victim receiver. Linear interpolation is used between knots and endpoint values are held outside the knot range.
- Supplying a mask explicitly bypasses mask derivation/assessment; the result records `mask_assessment.status = skipped_user_mask_supplied` and serializes the exact supplied mask in `pfd_mask`.
- No built-in population scaling or `X(N)` correction is introduced.
- The cap is converted to receiver input power using receiver effective aperture, receiver bandwidth and configured receiver loss. It applies only to interference-role links, not wanted links.
- Validation: `PYTHONPATH=src pytest -q tests/analysis` — 58 passed, 3 skipped.

Example:

```json
{
  "protection": {
    "pfd_mask": {
      "interpolation": "linear",
      "points": [
        {"elevation_deg": 0.0, "pfd_dbw_m2_mhz": -125.0},
        {"elevation_deg": 5.0, "pfd_dbw_m2_mhz": -125.0},
        {"elevation_deg": 10.0, "pfd_dbw_m2_mhz": -121.0},
        {"elevation_deg": 15.0, "pfd_dbw_m2_mhz": -105.0},
        {"elevation_deg": 90.0, "pfd_dbw_m2_mhz": -105.0}
      ]
    },
    "criteria": [
      {"id": "long_term_in", "type": "interference_to_noise", "threshold_db": -10.0, "time_percentage": 20.0},
      {"id": "short_term_in", "type": "interference_to_noise", "threshold_db": 11.0, "time_percentage": 0.00128}
    ]
  }
}
```
