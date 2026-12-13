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
