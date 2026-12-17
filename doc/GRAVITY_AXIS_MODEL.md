# Body rotation pole and zonal-gravity axis

## Current simulator contract (0.3.29)

The simulator keeps two distinct body-fixed physical concepts as fixed vectors
in the simulation inertial Cartesian frame during one integration:

- `spin_axis`: the body's rotation pole.
- `gravity_axis`: the symmetry axis used by the zonal coefficients
  `zonal_harmonics` (`J2`, `J3`, ...).

`gravity_axis` defaults to `spin_axis`. This is the normal planetary model.
An explicit `gravity_axis` is an advanced override for an independently
specified/fitted axisymmetric gravity field. All configured zonal degrees for
a body share this one axis; per-degree axes are not supported because they
would not describe one coherent zonal harmonic expansion.

If `spin_axis` is omitted but both `pole_ra_deg_j2000` and
`pole_dec_deg_j2000` are supplied, the builder derives the unit vector
`[cos(dec) cos(ra), cos(dec) sin(ra), sin(dec)]`. If neither representation is
provided, the legacy +Z default is retained for compatibility and recorded as
`spin_axis_source = "legacy_default_z"`. Explicit `spin_axis` takes precedence.

Both axes are normalized and validated as finite nonzero 3-vectors. They are
interpreted in the simulation inertial frame and held fixed during the run.
This release does not propagate body attitude, pole precession, or time-varying
orientation. A J2000 pole vector therefore needs to be expressed in the
simulation's declared inertial axes; no hidden frame transformation is applied.

## Overriding Earth from `main_simulator`

`main_simulator` already accepts `celestial_constants` as a per-body mapping.
Use `load_planet_profile` to obtain the packaged Earth constants, topology and
initial state, then replace only the properties that need changing:

```python
from copy import deepcopy
from satellitic import load_planet_profile
from satellitic.main_simulator import main_simulator

profile = load_planet_profile("Earth", epoch_tdb_jd=2460000.5)
kwargs = profile.build_kwargs()

# Preserve the profile's MU, radius, mass and other body properties.
body_constants = deepcopy(kwargs["celestial_constants"])
body_constants["Earth"].update({
    "zonal_harmonics": {
        2: 1.08262617385222e-3,
        3: -2.53241051856772e-6,
        4: -1.61989759991697e-6,
    },
    # Optional: override the body pole in simulation inertial coordinates.
    # "spin_axis": [0.0, 0.0, 1.0],
    # Normally omit gravity_axis: it inherits spin_axis.
    # Advanced independent gravity-field override:
    # "gravity_axis": [0.0, 0.0, 1.0],
})
kwargs["celestial_constants"] = body_constants

result = main_simulator(
    **kwargs,
    satellite_topology={"Earth": your_satellite_constellation},
    run_parameters={"dt": 1.0, "Nframes": 100, "steps_per_frame": 100},
    bWriteTrajectory=True,
    trajectory_filename="earth_run.trj",
    return_details=True,
)
```

For a direct call without a loaded profile, pass
`celestial_constants={"Earth": {"...": ...}}` to `main_simulator`, alongside
matching `system_topology` and `initial_conditions`. A partial per-body
`celestial_constants` mapping overrides only the supplied properties; the
builder retains the remaining resolved defaults.

The resolved constants, both axes and their source labels are included in the
ledger's `resolved_definition.celestial_constants`, so the run can be audited.

## Scope and limitations

- `zonal_harmonics` are unnormalised `J_n` coefficients under the potential
  convention documented in `builder.py`; do not pass fully normalised
  `Cbar_n0` values without conversion.
- The reference radius must match the coefficient solution.
- Zonal terms are axisymmetric: prime-meridian angle is irrelevant.
- Tesseral/sectoral terms require a full body-fixed spherical-harmonic model
  and an orientation/prime-meridian model; they are not represented by this
  axis override.
- The current gravity kernel applies the perturbation to satellites only and
  holds the axis fixed in inertial space. It does not apply the equal-and-
  opposite multipole reaction to the parent.
