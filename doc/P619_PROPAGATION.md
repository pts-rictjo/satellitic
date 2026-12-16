# P.619-6 propagation adapter

The optional `propagation` extra installs `pyitu` for analysis workflows. The
simulation-only installation remains independent of `pyitu`.

`PyITUP619GasAdapter` / `make_pyitu_p619_gas_adapter` connect the pyitu
P.619-6 Attachment C gaseous attenuation implementation to the existing
`PropagationContext` / `PropagationProfile` interface. Configure a profile
with model `itu-r-p.619-6-attachment-c-gases`, edition `6`, and register the
adapter under the profile id, adapter name or model id.

The caller supplies a `ray_provider` returning:

- `profile_height_km_amsl`
- `pressure_total_hpa`
- `temperature_k`
- `water_vapour_density_g_m3`
- `earth_elevation_deg` (scalar or `(time, satellite)` array)
- `space_station_altitude_km` (scalar or broadcast-compatible array)
- optional `earth_station_altitude_km` (otherwise taken from geometry's
  `ground_height_m`, falling back to zero only when no geometry is supplied)

The adapter uses the reciprocal Earth-to-space Attachment C formulation for
both uplink and downlink radio paths. It returns gaseous attenuation only;
the normal link budget continues to calculate free-space loss and antenna,
polarisation and spectral terms. It does not construct ray geometry or load
weather data itself.

P.619 support is partial. Negative Earth elevation, space/earth beam clearance
validation, beam spreading, scintillation, diffraction, clutter, building
entry, depolarization and precipitation scatter are not included. Do not treat
this adapter as a complete P.619 basic transmission-loss model.

Example:

```python
from satellitic.analysis import (
    PropagationProfile, PropagationContext, make_pyitu_p619_gas_adapter,
)

profile = PropagationProfile(
    id="p619-gas",
    model="itu-r-p.619-6-attachment-c-gases",
    edition="6",
)
adapter = make_pyitu_p619_gas_adapter(ray_provider)
context = PropagationContext(
    {"p619-gas": profile},
    {"p619-gas": adapter},
)
```

The P.619 gaseous model is valid in the recommendation's 0.1–100 GHz overall
scope; P.619 §2.3 directs that gaseous attenuation be ignored below 1 GHz.
The implementation rejects frequencies outside 0.1–100 GHz and requires
positive Earth-terminal elevation. The exact method and remaining limits are
recorded in pyitu's model registry and `docs/VALIDATION.md`.
