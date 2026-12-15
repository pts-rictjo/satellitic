# Atmospheric ray integration update (0.3.5)

This release adds an explicit, opt-in near-surface coverage policy to the
P.676 ray provider and validation campaign. It is designed for short gaps
between low ray-segment midpoints and the lowest valid P.835-7 Annex 3 ERA5
model levels.

## Configuration

`P676CampaignConfig.lower_boundary_extension_max_m` defaults to `None`, which
retains strict no-extrapolation. Set a finite non-negative value (for example
`20.0`) to permit a bridge no longer than that distance. The campaign uses the
lowest actual ray-segment midpoint as the target altitude for each segment
resolution; this does not infer or change the ground-station antenna altitude.

## Method and limitations

The pyitu 0.12.5 field helper extends each contributing horizontal column
independently. Temperature and water-vapour density are held at their lowest
jointly valid values; total pressure is continued hydrostatically using moist
virtual temperature. This is a documented engineering approximation, not an
ITU-R P.835-prescribed extrapolation, not a reconstruction of ERA5 surface
fields, and not a substitute for station meteorological measurements.
Columns beyond the configured maximum remain invalid. There is no clipping
or silent substitution.

The campaign JSON records the target altitude, configured distance, method,
per-column extension distances, rejected columns and segment resolution.
Strict mode remains the baseline and should be run alongside bridged mode.

## Verification

- `satellitic` test suite: 109 passed.
- `pyitu` atmospheric tests: 17 passed, including NumPy/JAX parity.
- `pyitu` non-JAX suite: 85 passed, 2 skipped (optional `itur` dependency
  unavailable), 37 deselected.
- A small 60 GHz Stockholm campaign using the uploaded four-column annual
  ERA5 extract failed in strict mode at the first 19.04 m midpoint, as
  expected. With a 20 m bridge, all eight segment resolutions completed;
  the 2048-segment case extended four columns by 8.79–15.98 m. The final
  1024-to-2048 attenuation change was 0.000318 dB for this vertical-ray smoke
  case. This is a software/path smoke test, not independent validation of
  the propagation model or proof that the approximation is suitable for all
  stations and geometries.
