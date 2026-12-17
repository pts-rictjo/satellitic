# Short Solar-System trajectory with an enhanced Earth gravity model

This example uses the **standard multi-body Solar-System topology and Horizons initial states** from `load_solar_system()`. It then overrides only Earth's physical constants with the packaged Earth profile (`planets/earth_constants.json`). The existing dictionary-based satellite creation interface is unchanged.

The example is written for the `satellitic` 0.3.29 source layout.

## What the run contains

- The standard major-body Solar System loaded at one explicitly selected TDB epoch.
- SSB-relative ICRF initial positions and velocities from JPL Horizons.
- Earth's profile values for gravitational parameter, reference radius and unnormalised J2, J3 and J4.
- Earth's spin axis from the Earth profile, with the zonal gravity axis explicitly aligned to it.
- The existing `systems_5Cs142dE` dictionary interface for generating the A, B and D satellite populations.
- A deliberately short integration: 10 frames × 10 steps/frame × 10 seconds = 1,000 seconds of simulated time.

## Run script

Save as `run_short_solar_system_earth.py` in an environment where `satellitic` is installed.

```python
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import satellitic
from satellitic import load_solar_system
from satellitic.constants import systems_5Cs142dE
from satellitic.main_simulator import main_simulator

# ------------------------------------------------------------
# 1. Select the epoch and load the standard Solar System.
#    Horizons supplies geometric (not light-time-corrected)
#    SSB-relative ICRF states on the TDB time scale.
# ------------------------------------------------------------
epoch_tdb_jd = 2460000.5

solar = load_solar_system(epoch_tdb_jd=epoch_tdb_jd)
kwargs = deepcopy(solar.build_kwargs())

# ------------------------------------------------------------
# 2. Load the packaged Earth physical model.
#    This is a static physical-constants profile; it does not
#    replace the standard Solar-System topology or Horizons state.
# ------------------------------------------------------------
package_dir = Path(satellitic.__file__).resolve().parent
earth_constants_path = package_dir / "planets" / "earth_constants.json"

with earth_constants_path.open("r", encoding="utf-8") as f:
    earth_document = json.load(f)

earth_profile = deepcopy(earth_document["bodies"]["Earth"])

# Use the profile's spin pole as the zonal gravity symmetry axis
# unless the profile explicitly defines a separate gravity_axis.
# The current packaged Earth profile gives the J2000 pole as
# RA=0 deg, Dec=+90 deg, i.e. approximately the +Z ICRF direction.
if "spin_axis" not in earth_profile:
    ra = np.deg2rad(earth_profile["pole_ra_deg_j2000"])
    dec = np.deg2rad(earth_profile["pole_dec_deg_j2000"])
    earth_profile["spin_axis"] = [
        float(np.cos(dec) * np.cos(ra)),
        float(np.cos(dec) * np.sin(ra)),
        float(np.sin(dec)),
    ]

earth_profile.setdefault("gravity_axis", earth_profile["spin_axis"])

# Override only Earth. All other bodies retain the standard Solar-System
# constants and all initial states remain those returned by Horizons.
kwargs["celestial_constants"]["Earth"].update(earth_profile)

# ------------------------------------------------------------
# 3. Preserve the existing satellite-generation dictionary API.
#    No change to tuple structure, orbital-element interpretation,
#    or generated satellite naming (A1, A2, ...).
# ------------------------------------------------------------
selection = ["A", "B", "D"]
systems = {
    system_name: systems_5Cs142dE[system_name]
    for system_name in selection
}

# ------------------------------------------------------------
# 4. Run a short trajectory.
# ------------------------------------------------------------
Nframes = 10

details = main_simulator(
    **kwargs,
    satellite_topology={
        "Earth": systems,
    },
    run_parameters={
        "dt": 10.0,
        "Nframes": Nframes,
        "steps_per_frame": 10,
        "write positions": True,
        "write velocities": True,
        "epoch_tdb_jd": epoch_tdb_jd,
        "epoch_time_scale": "TDB",
    },
    coordinate_frame="ssb_icrf",
    bWriteTrajectory=True,
    trajectory_filename="short_solar_system_earth_override.trj",
    return_details=True,
    bVerbose=False,
)

# ------------------------------------------------------------
# 5. Print the resolved Earth model and basic run information.
# ------------------------------------------------------------
resolved_earth = details["built_simulation"].celestial_constants["Earth"]

print("Earth mu [m^3/s^2]:", resolved_earth["mu_m3_s2"])
print("Earth reference radius [m]:", resolved_earth["radius_m"])
print("Earth zonal harmonics:", resolved_earth["zonal_harmonics"])
print("Earth spin axis:", resolved_earth["spin_axis"])
print("Earth gravity axis:", resolved_earth["gravity_axis"])
print("Trajectory:", "short_solar_system_earth_override.trj")
print("Simulated duration [s]:", Nframes * 10 * 10.0)
```

## Notes on the Earth axes and model fidelity

The current packaged `earth_constants.json` specifies:

- `spin_axis = [6.123233995736766e-17, 0.0, 1.0]`;
- `pole_ra_deg_j2000 = 0.0` and `pole_dec_deg_j2000 = 90.0`;
- `J2 = 1.08262617385222e-3`;
- `J3 = -2.53241051856772e-6`;
- `J4 = -1.61989759991697e-6`;
- `mu = 3.98600435507e14 m^3/s^2`;
- `reference radius = 6378136.6 m`.

The example explicitly sets `gravity_axis` equal to `spin_axis`. The gravity implementation uses one common symmetry axis for all configured zonal degrees. These coefficients are unnormalised Jn coefficients under the potential convention documented by the package; they must not be replaced directly with fully-normalised spherical-harmonic coefficients.

**Axis qualification:** the packaged Earth profile currently represents the J2000 pole as the +Z direction in the simulation's ICRF axes. This is the axis convention actually supplied by that profile, not a time-varying Earth orientation solution. The current simulator treats both axes as fixed inertial vectors during a run. It does not apply precession, nutation, polar motion or a time-dependent ITRF-to-ICRF transformation. For work requiring precise Earth orientation, those transformations and their epoch-dependent Earth-orientation parameters need to be supplied by a separate orientation model.

## Important interpretation

This run is a higher-fidelity **zonal Earth gravity** example, not a complete high-precision Earth gravity model. It includes J2–J4 but not tesseral/sectoral harmonics, tides or time-varying gravity. The standard Solar-System initial conditions are still fetched from the Horizons service at the requested epoch; the service-selected planetary ephemeris is not pinned to a specific DE release by this loader.

The trajectory's epoch and time scale are metadata describing the initial-value problem. The numerical integration itself still advances by the supplied `dt` and step counts. The example does not introduce an Earth-specific epoch or Earth-specific logic into the simulator.
