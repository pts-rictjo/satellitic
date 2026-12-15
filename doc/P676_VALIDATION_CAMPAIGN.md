# Clear-sky P.676-13 validation campaign

## Purpose and boundary

`P676CampaignConfig` and `run_p676_clear_sky_campaign` implement a reproducible validation harness outside the operational `StudyPlan` execution path. The campaign creates controlled virtual line-of-sight endpoints; it does not need a trajectory file, orbital propagation, satellite constellation, or a radio link budget. It reuses the existing spherical atmospheric ray builder, `PyITUAtmosphereRayProvider`, and P.676-13 batch adapter.

The default matrix is 3 stations × 4 azimuths × 6 elevations × 6 frequencies = **432 path/frequency cases**:

- Stockholm (59.33° N, 18.07° E), Singapore (1.35° N, 103.82° E), Tromsø (69.65° N, 18.96° E).
- Azimuths 0°, 90°, 180°, 270°; elevations 5°, 10°, 20°, 30°, 45°, 90°.
- Frequencies 1, 10, 22.235, 30, 60 and 80 GHz.
- Midpoint segment counts 16, 32, 64, 128, 256 and 512.

The frequency set samples a low-frequency baseline, the 22.235 GHz water vapour feature, the 60 GHz oxygen complex, and the 80 GHz E-band region. It is a coverage matrix, not a claim that those frequencies alone validate every P.676 spectral feature.

## Experiments

### A. Geometry / shell intersection

For each station and elevation, the ray builder's clipped path length is compared with the analytical spherical-shell intersection:

\[
L=-r_0\sin(e)+\sqrt{r_1^2-r_0^2\cos^2(e)},
\]

where `r0 = reference_radius + station_height` and `r1 = reference_radius + atmosphere_top`. The report records the maximum absolute path-length error. This validates straight-ray clipping only; it does not validate refractive bending, ellipsoidal Earth, terrain, or geodetic datum transformations.

### B. Horizontally homogeneous field

`run_homogeneous_azimuth_invariance_check` checks that equal-elevation rays through a horizontally uniform atmospheric field produce equal attenuation for different azimuths. The function requires the caller to supply a field known to be horizontally homogeneous. Do not apply this test to spatially varying ERA5 fields and interpret a non-zero spread as a model defect.

### C. Spatial atmosphere

The main campaign uses the supplied `AtmosphereSource`, normally `ERA5Annex3Source` for P.835-7 Annex 3 ERA5 1991–2020 climatological data. The default configuration leaves `atmosphere_top_km` as `null`, so the runner
uses the highest common valid vertical altitude in the loaded Annex 3 tile.
This matters because Annex 3 profiles do not necessarily reach 100 km. An
explicit numeric top is accepted only when the source covers it. The report
records the resolved top for every station/frequency case, plus source metadata
and, where available, the source fingerprint. The climatology is not instantaneous weather and does not validate rain, cloud attenuation, scintillation, or short-term fading.

### D. Independent P.676 reference

`compare_standard_profile_with_itur` is an explicit, optional matched-profile comparison against ITU-Rpy P.676-13 exact slant-path mode. It requires a P.835 standard-atmosphere profile beginning at sea level and the optional `itur` package. It is deliberately separate from the spatial ERA5 campaign: comparing an arbitrary spatial ERA5 ray with an internally generated standard profile would not be an apples-to-apples validation. The campaign report therefore marks this step `not_run` until a matched profile comparison is performed.

## Convergence criteria

The report compares each segment count with the next finer count. The final pair must satisfy both:

- absolute difference ≤ 0.01 dB;
- relative difference ≤ 0.1% (denominator floored at 1e-6 dB for numerical stability).

These are configurable engineering acceptance criteria, **not ITU-R requirements**. Convergence of numerical integration does not prove physical correctness or agreement with an independent implementation.

## Running against P.835-7 Annex 3 maps

Install `satellitic` and the separate `pyitu` package in the same environment. The Annex 3 binary map directory must contain `P.bin`, `T.bin`, `WV.bin` and `Z.bin` from the same official Part/period.

```bash
python examples/validation/run_p676_clear_sky_campaign.py \
  --atmosphere-dir /data/p835-annex3/annual \
  --period annual \
  --output results/p676-clear-sky-campaign.json \
  --backend numpy
```

Add `--independent-reference` to the same command to run the six matched
P.835-7 Annex 1 / ITU-Rpy cases and attach them to the report. This option
requires the optional `itur` package.

Use `--backend jax` only after the JAX backend and precision are configured in the environment. The default campaign is deliberately substantial; create a smaller JSON config for smoke tests or development iterations.

## Report interpretation

The JSON report contains the full input configuration, configuration SHA-256, atmosphere metadata, geometry errors, path-by-path attenuation at every segment count, successive absolute/RMS differences, and per-path convergence flags. `engineering_checks_passed` covers geometry and numerical convergence only. `overall_status` remains `incomplete_independent_reference_not_run` until the separate matched-profile comparison has been completed and attached to the validation record.

The campaign does not silently declare physical validation from convergence alone. The next meaningful validation step after a successful run is to prepare matched P.835 standard profiles and run the independent ITU-Rpy comparison at representative spectral and elevation cases.


## Lower-boundary coverage and sensitivity

The optional `lower_boundary_extension_max_m` configuration remains an
engineering approximation, not an ITU-R P.835 extrapolation. Each
`near_surface_extension` record now includes `sample_provenance`: the number
and fraction of valid ray samples whose vertical interpolation used a
synthetic lower-boundary level, plus the count of affected samples per ray.
This is distinct from the tile-level `extended_columns` and
`rejected_columns` inventories; those inventories are not evidence that a
particular ray sample used an extended value.

For a matched strict-versus-extended experiment, call
`run_lower_boundary_sensitivity(config, source, station_id=..., frequency_ghz=...)`.
It evaluates each selected ray independently at every configured segment
count. A ray is compared only if both strict native coverage and the extended
run complete. Strict failures are reported as unavailable rather than being
replaced with an extrapolated result. The reported difference is
`extended - strict` in dB. This isolates the boundary treatment while keeping
the source, geometry, frequency, backend and quadrature resolutions matched.
