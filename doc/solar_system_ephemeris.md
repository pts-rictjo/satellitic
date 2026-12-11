# JPL/Horizons Solar System initial conditions

`satellitic.ephemeris.load_solar_system()` loads the packaged major-body
point-mass topology and requests one geometric Cartesian state vector per body
from the JPL Horizons API.

```python
from satellitic import load_solar_system, compare_states_to_horizons
from satellitic.main_simulator import main_simulator
import numpy as np
from satellitic.constants import systems_5Cs142dE

solar = load_solar_system()  # J2000.0 = JD(TDB) 2451545.0

systems = {key: systems_5Cs142dE[key] for key in ("A", "B", "D")}

result = main_simulator(
    run_parameters={
        "dt": 0.5,
        "Nframes": 100,
        "steps_per_frame": 100,
        "write positions": True,
        "write velocities": True,
    },
    **solar.build_kwargs(),
    satellite_topology={"Earth": systems},
    coordinate_frame="ssb_icrf",
    return_details=True,
)

# Preserve the exact initial conditions and their provenance for reproducibility.
solar.write("solar_system_j2000_initial_conditions.json")

# Compare the simulated major-body state at the final epoch with Horizons.
run = details["state"]
_, _, _, _, particle_names = details["built_simulation"].run_system.phase_state()
simulated = {
    str(name): {
        "position_m": np.asarray(run.r)[i].tolist(),
        "velocity_m_s": np.asarray(run.v)[i].tolist(),
    }
    for i, name in enumerate(particle_names)
    if str(name) in solar.system_topology
}
final_epoch = solar.metadata["epoch_tdb_jd"] + details["simulated_time_s"] / 86400.0
comparison = compare_states_to_horizons(simulated, final_epoch)
print("Earth position error [m]:", comparison["comparisons"]["Earth"]["position_error_m"])
```

## Reference conventions

- Origin: Solar System Barycenter (`CENTER='@0'`).
- Axes: ICRF (`REF_SYSTEM='ICRF'`, `REF_PLANE='FRAME'`).
- Epoch: Julian Date on TDB (`TIME_TYPE='TDB'`, `TLIST_TYPE='JD'`).
- State: geometric Cartesian position and velocity (`VEC_CORR='NONE'`).
- Horizons output: km and km/s, converted to m and m/s.
- `coordinate_frame='ssb_icrf'` is a no-op frame selection. It preserves both
  position and velocity; it does not apply the legacy centre-of-mass velocity
  subtraction.

The API does not expose a parameter to pin a query to a particular DE kernel.
The sidecar therefore records `ephemeris_solution` as service-selected rather
than claiming the state vectors are strictly DE440. The packaged gravitational
parameters are sourced from JPL's DE440 GM table. For strict, bit-reproducible
DE440 initial conditions, a local DE440 SPK kernel reader should be added as a
separate provider in a later step.

## Body representation and no-double-counting rule

The default topology contains the Sun, Mercury and Venus system barycentres,
Earth and Moon as separate physical centres, and the Mars/Jupiter/Saturn/
Uranus/Neptune/Pluto system barycentres. In particular:

- Earth (`399`) and Moon (`301`) are both queried relative to the SSB and are
  represented separately. Do not add the Earth-Moon barycentre (`3`) as a
  third gravitating body.
- Mars and the outer planets use Horizons system barycentre IDs (`4` through
  `9`) and the corresponding system GM values. Their natural satellites are
  already included in those system GM values; do not add those moons separately
  unless the system barycentre is replaced by the planet and individual moons.
- Mercury and Venus use IDs `1` and `2` respectively.

The `parent` field describes the body hierarchy and is used by Satellitic when
placing attached satellite populations. It does not restrict Newtonian gravity:
all included massive particles remain mutual gravity sources in the current
N-body implementation.

## Constants and model limitations

The packaged GM values are JPL DE440 planetary/system values. Body radii are
physical reference radii and are not used to turn system barycentres into
extended gravity fields. The initial baseline is point-mass Newtonian gravity.
It does not yet reproduce all DE440 force-model terms (relativity, asteroid and
Kuiper-belt perturbers, detailed planetary harmonics, etc.). Therefore,
comparison against later Horizons epochs measures both integration error and
physical-model differences.

For satellite populations attached to Earth, the existing constellation
builder creates states relative to the Earth state. This is appropriate when
those relative velocities are interpreted in the same inertial ICRF orientation.
The current satellite-shell model remains an idealized constellation model,
not a Horizons spacecraft ephemeris.


`compare_states_to_horizons()` is included for post-run validation. Pass a
mapping of simulated body names to SI position/velocity vectors and the final
TDB Julian Date. It returns per-body residual vectors and Euclidean error
magnitudes. The caller chooses which bodies to compare; attached artificial
satellites are not part of the standard major-body topology.

## Planet-profile hand-off to analysis

A single-planet profile can be loaded with `load_planet_profile`. The returned
`SolarSystemDefinition` is used unchanged by `main_simulator` through
`**profile.build_kwargs()`. For the trajectory-driven analysis scenario, use
`profile.analysis_environment()` to obtain `primary_body`,
`reference_radius_m`, and the `body_orientation` block from the same celestial
constants. The prime-meridian angle is not derivable from the spin axis alone;
supply the value appropriate to the analysis epoch and longitude convention.
