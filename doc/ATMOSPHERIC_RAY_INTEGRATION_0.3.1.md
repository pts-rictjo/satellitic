# Atmospheric ray geometry and P.676 integration

This increment adds the first concrete atmospheric path geometry layer to
`satellitic` and connects it to the existing `pyitu` P.676-13 batch integrator.
It does not modify `pyitu`.

## Responsibilities

- `satellitic.analysis.ray_geometry` constructs straight-line rays through a
  spherical atmospheric shell from the already-resolved `LinkGeometryBatch`.
- `satellitic.analysis.atmosphere.PyITUAtmosphereRayProvider` samples a
  preloaded `pyitu.atmosphere.AtmosphericField` at those segment midpoints.
- `PyITUP676BatchAdapter` evaluates P.676-13 gaseous attenuation over the
  resulting atmospheric states and segment lengths.

The provider deliberately accepts a preloaded field. The caller should load or
cache the required regional tile before starting the trajectory analysis; no
binary-map I/O is performed inside the P.676 integration kernel. Every valid
ray sample must be covered by the tile.

## Geometry model

For each time/satellite pair, the builder:

1. Rotates the satellite position relative to the planet centre from the
   trajectory inertial frame into the body's uniformly rotating frame.
2. Forms the straight segment from the body-fixed ground point to the satellite.
3. Solves the ray/sphere intersection for radius
   `reference_radius_m + atmosphere_top_km * 1000`.
4. Clips the path to the first outward intersection, or to the satellite if it
   is inside the shell.
5. Divides the clipped path into a fixed number of equal-length segments and
   returns midpoint latitude, longitude, radial altitude and segment length.

The output arrays have shape `(time, satellite, segment)`. The default
`segment_count=64` is a starting discretisation, not a universal accuracy
claim. Check convergence at 32/64/128 or finer for the frequencies, elevation
angles and atmospheric gradients in the study.

Altitude is radial height above the scenario's spherical reference radius.
This is consistent with the current spherical-body analysis geometry; it is
not a geoid/orthometric AMSL conversion.

## Minimal use

```python
from pyitu.atmosphere import ERA5Annex3Source
from satellitic.analysis import (
    PyITUAtmosphereRayProvider,
    make_pyitu_p676_batch_adapter,
)

source = ERA5Annex3Source("/data/p835_annex3/month_07", period="07")
field = source.load_cached_region(
    latitude_bounds=(55.0, 60.0),
    longitude_bounds=(8.0, 25.0),
    margin_deg=0.5,
)

ray_provider = PyITUAtmosphereRayProvider(
    field,
    reference_radius_m=6_371_000.0,
    # Omit atmosphere_top_km to use the highest altitude common to the tile.
    segment_count=64,
)
p676_adapter = make_pyitu_p676_batch_adapter(ray_provider)
```

Inject `p676_adapter` into the study's propagation adapter map for a profile
whose model is `itu-r-p.676-13-annex-1`, mode is `deterministic`, and edition is
`13`. The link analyzer supplies its `LinkGeometryBatch` to the adapter.

The regional bounds above are illustrative only. They must be chosen to cover
all ray sample coordinates for the trajectory chunk(s) being analysed. If the
field does not cover a valid sample, the provider raises an error rather than
silently dropping atmospheric loss.

## Current limitations

- Spherical body and straight-line rays only; no ellipsoid, terrain horizon,
  refractive ray bending, or horizontally refracted path.
- Fixed segment count; adaptive segmentation and error-controlled quadrature
  are future work.
- The provider samples a preloaded field. Automatic regional tile planning,
  antimeridian splitting and long-study tile caching are not yet implemented.
- ERA5 Annex 3 is a 1991–2020 climatology, not instantaneous weather. Its
  vertical coverage can be below 100 km; auto mode uses the highest altitude
  common to every column in the prepared tile. No artificial upper-atmosphere
  tail is added.
- The current `RadioLinkAnalyzer` is NumPy-streamed. The adapter can invoke the
  pyitu JAX integrator, but atmospheric field sampling in this provider is
  currently NumPy and the result synchronizes back to NumPy at the adapter
  boundary.
- P.618 statistical attenuation and P.619 space/terrestrial propagation are
  not implemented by this increment.

## Validation

`tests/test_atmospheric_ray_geometry.py` covers vertical and oblique shell
intersection, segment-length conservation, midpoint altitude, body rotation,
invalid-ray masking, atmospheric field coverage and the end-to-end NumPy
P.676 adapter call using a synthetic atmospheric field. These tests validate
geometry and integration plumbing; they are not an independent normative
validation of P.676 or ERA5 Annex 3 data.
