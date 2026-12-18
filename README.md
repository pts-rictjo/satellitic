# Satellitic
A collection of tools for satellite assessments

[![License](https://img.shields.io/github/license/Qiskit/qiskit.svg?)](https://opensource.org/licenses/Apache-2.0)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/satellitic?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/satellitic)

The simulator is designed as a first-class application for the efficient generation of satellite trajectories, providing a dynamical foundation for a wide range of applications, including interference analysis scenarios.

By generating representative trajectories, the simulator enables the evaluation of time-dependent geometric and statistical properties of satellite systems. These trajectories can be used to investigate satellite visibility, interference conditions, aggregate power flux density and other quantities relevant to radiocommunication studies.

Not every statistical quantity necessarily requires extensive trajectory propagation. Depending on the orbital configuration and the assumptions made about the satellite population, some properties can be derived analytically or estimated through statistical sampling. Such methods can complement trajectory-based analysis and help reduce computational requirements.

A visualisation tool for these trajectories can be found here [satviz](https://github.com/pts-rictjo/satviz) which is also distributed as a nodejs application [npm satviz](https://www.npmjs.com/package/satviz).

## Install
Install the package using :
```
pip install satellitic
# Install the legacy TLE/visualisation workflows as well:
pip install "satellitic[external]"
```

## Command-line interface

The unified CLI provides simulation, scenario-driven radio analysis, trajectory diagnostics and validation:

```bash
satellitic --help
satellitic simulate run simulation.json
satellitic analyze preflight scenario.json study.json
satellitic analyze run scenario.json study.json
satellitic trajectory inspect run.trjx
satellitic trajectory stats run.trjx
satellitic validate list
```

Radio studies use separate scenario and study JSON files. Run `satellitic analyze preflight` before execution to validate the configuration and pipeline readiness. See [docs/CLI.md](docs/CLI.md) for the full command reference. The same interface is available with `python -m satellitic`.

## Example: Externally interfaced implementations
In order to create a similar image as this:
![text](https://raw.githubusercontent.com/pts-rictjo/satellitic/674bec3d24d930ecb37ec6bdce9e4cd7c238a03e/examples/cofreq_heatmap.png)

place the content of this projects data folder in you run root and execute the below code
```
from satellitic.init import ALL_CELESTRAK_GROUPS,PREFERRED_BANDS
from satellitic.external import simulation as satsim

out = satsim.run_snapshot_simulation(
            out_dir="sim_20251212_dev",
            groups=ALL_CELESTRAK_GROUPS,	# CELESTRAK_GROUPS,
            local_tle_file="tle_local.txt", 	# LOCAL_TLE_FALLBACK,
            N_target=10000,               	# set to 35000 for full-scale runs (ensure resources)
            grid_nlat=120,
            grid_nlon=240,
            model="multibeam",
            n_beams_per_sat=7,
            beam_half_angle_deg=0.8,
            beam_pattern="hex",
            beam_max_tilt_deg=10.0,
            beam_gain_model="gaussian",
            gain_threshold=0.25,
            frequency_band="E-band",
            preferred_bands=PREFERRED_BANDS,
            chunk_sat=256,
            chunk_ground=20000,
            use_gpu_if_available=False,   # set True if you installed cupy
            compute_power_map = False,
            do_random_sampling = True,
        )
print("Simulation finished. Outputs:", out)

import pandas as pd
tdf = pd.concat( ( pd.read_csv(out['total_csv']),	pd.read_csv(out['pref_csv']), pd.read_csv(out['cofreq_csv']),	pd.read_csv(out['nvis_csv'])) )
print ( tdf .describe() )
```
### Creating a TLE file from default system definitions
In order to create TLE definitions for systems, any viable dictionary can be supplied to the below defined function. The dictionaries of the systems as defined in the [ITU defintions](https://www.itu.int/md/R23-WP5C-C-0142/en) are already included as defaults:
```
from satellitic.external.constellation import create_tle_from_system_selection
if __name__=='__main__':
    selection		= ['A','B','D']
    tle_df = create_tle_from_system_selection( selection , output_file = "constellation_systems-" + '-'.join(selection) + ".tle" )
```
### creating TLE:s from a SRS database
```
    from satellitic.external.constellation import SRSDatabase, get_active_constellations, build_unique_satellite_rows, generate_tle_file_from_srs_df

    path_ = "Data/Satellit/SRS/srs3048/"

    mdb_files = [
        path_ + "srs3048_part1of4.mdb",
        path_ + "srs3048_part2of4.mdb",
        path_ + "srs3048_part3of4.mdb",
        path_ + "srs3048_part4of4.mdb",
    ]

    db = SRSDatabase(mdb_files)
    db .show_table("geo")
    db .show_table("orbit_set")

    df = get_active_constellations(db)
    df = build_unique_satellite_rows( df )

    generate_tle_file_from_srs_df( df , filename="srs3048.tle" )
```

# A current run example
This section will deal with the current usage of the library
```
from satellitic import load_solar_system
from satellitic.main_simulator import main_simulator

# Samma epok för samtliga kroppar.
# TDB Julian Date, inte UTC.
epoch_tdb_jd = 2460000.5

solar = load_solar_system(
    epoch_tdb_jd=epoch_tdb_jd,
)

## Spara initialtillstånd och källinformation.
#solar.write("solar_system_initial_conditions.json")

import numpy as np

states  = solar.initial_conditions

r_sun   = np.asarray(states["Sun"]["position_m"])
r_earth = np.asarray(states["Earth"]["position_m"])
r_moon  = np.asarray(states["Moon"]["position_m"])

AU = 149597870700.0

earth_sun_distance = np.linalg.norm(r_earth - r_sun)
moon_earth_distance = np.linalg.norm(r_moon - r_earth)

print(f"Earth-Sun: {earth_sun_distance / AU:.6f} AU")
print(f"Moon-Earth: {moon_earth_distance / 1000:.2f} km")


# print(solar,type(solar)) #  <class 'satellitic_local.ephemeris.SolarSystemDefinition'>

if True:
    #
    # RUN THE SOLARSYSTEM SIMULATION
    #
    details = main_simulator(
        **solar.build_kwargs(),
        run_parameters={
            "dt": 150.0,
            "Nframes": 10000,
            "steps_per_frame": 1000,
            "write positions": True,
            "write velocities": True,
            },
            coordinate_frame="ssb_icrf", # Behåll Horizons ursprungliga SSB/ICRF-koordinater.
            return_details=True,
            bWriteTrajectory=True,
            bVerbose=False,
        )
else:
    #
    # BUILD THE SATELLITE TOPOLOGY
    #
    from satellitic.main_simulator import main_simulator
    selection = ['A', 'B', 'D']
    systems = {
        s_: systems_5Cs142dE[s_]
        for s_ in selection
        }
    #
    #
    # RUN THE SOLARSYSTEM WITH EARTH SATELLITES SIMULATION
    details = main_simulator(
        **solar.build_kwargs(),
        satellite_topology={
            "Earth": systems,
            },
        run_parameters={
            "dt": 10.0,
            "Nframes": 100,
            "steps_per_frame": 100,
            "write positions": True,
            "write velocities": True,
            },
        coordinate_frame="ssb_icrf",
        return_details=True,
        )
```

# DEVELOPMENT SECTION : NOTES ON STANDARD ENTRY POINTS AND ANALYSIS SOCKETS

Needs expanding

## Main simulator entry point

See [`doc/main\_simulator.md`](doc/main_simulator.md) for the new orchestration API, coordinate-frame convention, defaults, and output-file layout. The implementation is in `satellitic.main\_simulator.main\_simulator` and reuses the existing JAX propagation core.

## Definition builder and main simulator

The new `satellitic.builder.build\_simulation` layer resolves standard Solar-system
presets and independent overrides for universe constants, celestial-body
properties, topology, and initial Cartesian conditions. It preserves the
existing five-field body records and dictionary/TLE satellite input conventions.
See [`doc/main\_simulator.md`](doc/main_simulator.md) for examples and validation
rules. The builder stops before JAX propagation; `main\_simulator` consumes its
resolved `Starsystem` and continues to use the existing integration routines.

## JPL/Horizons Solar System initial conditions

A reproducible major-body point-mass topology can be initialized from
JPL Horizons at a TDB epoch (J2000.0 by default). The state vectors are
geometric, SSB-relative ICRF vectors. Use `coordinate_frame="ssb_icrf"`
to preserve them without a centre-of-mass velocity correction.

### Important provenance note

Horizons API currently does not expose a parameter for pinning a request to
DE440 or DE441. Initial state vectors are fetched from the service-selected
solution and the sidecar records that fact. The packaged gravitational
parameters are sourced from JPL's DE440 GM table. Use a local DE440 SPK reader
if strict kernel-pinned reproducibility is required.
[`docs/solar_system_ephemeris.md`](docs/solar_system_ephemeris.md) and
[`examples/solar_system_j2000.py`](examples/solar_system_j2000.py).

## P.676-13 clear-sky validation campaign

A reproducible, scenario-driven validation harness is available outside the operational study runner. It checks spherical atmospheric ray geometry, segment-count convergence, homogeneous-field azimuth invariance, and (optionally) matched P.835-7 / ITU-Rpy reference cases. See [`docs/P676_VALIDATION_CAMPAIGN.md`](docs/P676_VALIDATION_CAMPAIGN.md) and the runnable example in `examples/validation/`. The campaign consumes the separate `pyitu` package and P.835-7 Annex 3 atmosphere maps when running the spatial ERA5 matrix.

## Boundary altitude tolerance error
```
P835AnnualPathdir=/mnt/--PATH--/data/P835/Annual
satelliticdir=/home/--PATH--/satellitic

$ python ${satelliticdir}/examples/validation/run_p676_clear_sky_campaign.py   --satellitic-dir ${satelliticdir}   --config /tmp/p676_60ghz_extended.json   --atmosphere-dir ${P835AnnualPathdir}   --period annual   --output results/p676-60ghz-extended.json   --backend numpy
```
if above fails extend as below:
```
$ python - <<'PY'
import json

path = "/tmp/p676_60ghz_extended.json"
with open(path) as f:
    config = json.load(f)

config["lower_boundary_extension_max_m"] = 25.0

with open(path, "w") as f:
    json.dump(config, f, indent=2)

print("Maximum lower-boundary extension:", config["lower_boundary_extension_max_m"], "m")
PY
```
and rerun
```
$ python ${satelliticdir}/examples/validation/run_p676_clear_sky_campaign.py   --config /tmp/p676_60ghz_extended.json   --atmosphere-dir ${P835AnnualPathdir}   --period annual   --output results/p676-60ghz-extended.json   --backend numpy
```


## Terrain diffraction integration

The optional `pyitu` propagation extra provides terrain-diffraction physics. `satellitic.analysis.make_pyitu_terrain_diffraction_adapter` connects P.526-16 terrestrial Delta-Bullington and Earth-space slant-profile diffraction to study propagation profiles using the stable `TerrainDiffractionResult` v1.0 contract. See `docs/RELEASE_REPORT_0.3.12.md` and `src/satellitic/analysis/README.md`.

## Methodology audit

The implementation findings, methodological alternatives, decisions and staged follow-up work are tracked in [`docs/METHODOLOGY_AUDIT_LOG.md`](docs/METHODOLOGY_AUDIT_LOG.md). The field-by-field JSON parameter trace is documented in [`docs/PARAMETER_DATA_FLOW_AUDIT.md`](docs/PARAMETER_DATA_FLOW_AUDIT.md).


### Frame epoch and body orientation

For geographic/body-fixed radio-link analysis, pass `epoch_tdb_jd` in `run_parameters` to `main_simulator`; it is recorded as the absolute epo
ch of frame zero. The analysis adapter requires an explicit body orientation model (inertial pole, inertial prime-meridian zero direction, fra
me-zero prime-meridian angle, signed spin rate, reference epoch and time scale). It fails closed if epoch metadata is absent or inconsistent. 
See `docs/FRAME_UNIT_ADAPTER_AUDIT.md`.

#### IAU Earth orientation and station-local geometry

For Earth-fixed radio geometry, install the optional ERFA backend with
`pip install satellitic[earth-orientation]`. The
`Iau2006EarthOrientationProvider` applies the IAU 2006/2000A celestial-to-ITRF
rotation and requires explicit frame-zero TDB, TT and UT1 epochs plus polar
motion (`xp`, `yp`). The TDB epoch is checked against trajectory metadata;
TDB-to-TT/UT1 conversion and IERS EOP acquisition remain explicit caller
responsibilities. WGS-84 station ECEF and local ENU helpers are available in
`analysis.earth_orientation`. See `docs/FRAME_UNIT_ADAPTER_AUDIT.md` for the
input contract and limitations.
