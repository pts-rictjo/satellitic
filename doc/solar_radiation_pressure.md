# Optional solar radiation pressure (SRP)

The current implementation adds a JAX-compatible cannonball SRP acceleration
to configured satellite particles. It does not change the gravitational
interaction ledger. The acceleration is

\[\mathbf a_{SRP}=P_0 C_R(A/m)(AU/d)^2\,\nu\,\hat{\mathbf s},\]

where `P0 = 4.560e-6 N/m^2`, `d` is Sun-to-satellite distance, and
`hat{s}` points from the Sun to the satellite (the acceleration is away from
the Sun). `nu` is either 1 or 0 for the selected shadow approximation.

## Configuration

Pass this in `run_parameters`:

```python
"solar_radiation_pressure": {
    "enabled": True,
    "area_to_mass_m2_per_kg": 0.01,
    "Cr": 1.3,
    "shadow_model": "cylindrical",
}
```

`area_to_mass_m2_per_kg` and `Cr` accept either a scalar (broadcast to all
satellites in `satellite_indices` order) or a one-dimensional array with one
entry per satellite. A/m is required when SRP is enabled. Missing spacecraft
properties therefore do not get silently invented. `Cr` defaults to 1.3.

`shadow_model` is `none` or `cylindrical`. The cylindrical model uses the
satellite's configured parent body and its `planet_R` radius. It models a
sharp umbra boundary only; penumbra, occultation by other bodies, attitude,
solar-array articulation and specular surface geometry are not represented.

The model is off by default. It requires a particle named exactly `Sun` when
enabled. Only particles in `satellite_indices` receive SRP.

## JAX design

All force-kernel operations are JAX array operations. The Sun index, satellite
indices, and per-satellite coefficient arrays are resolved on the host before
compilation. The kernel uses fixed array shapes and contains no Python loops,
per-particle Python callbacks, SciPy calls, or host transfers. Model selection
is encoded as a scalar integer (`0`/`1`) rather than a traced Python branch.

## Lunar and solar gravity

No additional lunar or solar gravity term is introduced here. In the existing
N-body path, every light particle (including satellites) receives the summed
point-mass acceleration from all entries in `idx_massive`. Consequently, if
the Sun and Moon are included in `idx_massive`, their perturbations are
already present. Adding a separate third-body term in the same inertial
barycentric formulation would double-count them.

The current force path is direct N-body gravity rather than a separately
computed Earth-centred third-body differential acceleration. The latter is
only needed when propagating relative coordinates in an Earth-centred frame.
