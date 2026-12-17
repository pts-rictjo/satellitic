# Main simulator and definition builder

The public orchestration entry point is `satellitic.main_simulator.main_simulator`.
Definition resolution and initial system construction are handled by
`satellitic.builder.build_simulation`. The builder deliberately stops before
JAX propagation: it returns a legacy-compatible `Starsystem` phase state plus
the fully resolved definitions used to create it.

## Existing A/B/D satellite input remains valid

```python
from satellitic.constants import systems_5Cs142dE
from satellitic.main_simulator import main_simulator

selection = ["A", "B", "D"]
systems = {name: systems_5Cs142dE[name] for name in selection}

result = main_simulator(
    run_parameters={
        "dt": 5e-1,
        "Nframes": 20_000,
        "steps_per_frame": 100,
        "write positions": True,
        "write velocities": False,
        "write masses": False,
    },
    satellite_topology={"Earth": systems},
    bWriteTrajectory=True,
    trajectory_filename="trajectory_ABD.trj",
    bVerbose=True,
)
```

## Four independent definition layers

- `universe_constants`: fundamental constants such as `G`.
- `celestial_constants`: per-body properties such as `mass_kg`, `radius_m`,
  `mu_m3_s2`, and `J2`.
- `system_topology`: body types and parent relationships.
- `initial_conditions`: initial Cartesian `position_m` and `velocity_m_s`.

Omitted layers inherit the built-in Solar-system preset. This is a practical
Solar-system model, not an automatic population of the Milky Way or universe.

```python
result = main_simulator(
    universe_constants={"G": 6.67430e-11},
    celestial_constants={
        "Earth": {
            "mass_kg": 5.972e24,
            "radius_m": 6.378137e6,
            "J2": 1.08262668e-3,
        },
    },
    initial_conditions={
        "Earth": {
            "position_m": [1.496e11, 0.0, 0.0],
            "velocity_m_s": [0.0, 29780.0, 0.0],
        },
    },
)
```

Only supplied properties are overridden. Unspecified bodies and properties
remain inherited from the standard definition. If `mu_m3_s2` is omitted, it
is derived from the resolved `G` and `mass_kg`. If both are supplied, they
must be consistent within the builder's validation tolerance.

The legacy `system_constants` argument remains available. It is merged over
the standard flat constants dictionary for backwards compatibility. New code
should prefer `universe_constants` and nested `celestial_constants`.

## Custom topology

The builder accepts the existing five-field body records:

```python
# [position-or-distance, velocity-or-None, mass, radius, type]
legacy_topology = {
    "Earth": [0, [0, 0, 0], 5.972e24, 6.378137e6, 1],
}
```

It also accepts named descriptors:

```python
system_topology = {
    "Primary": {"type": "Star", "parent": None},
    "World": {"type": "Planet", "parent": "Primary"},
    "Moonlet": {"type": "Moon", "parent": "World"},
}

celestial_constants = {
    "Primary": {"mass_kg": 1.0e30, "radius_m": 7.0e8},
    "World": {"mass_kg": 6.0e24, "radius_m": 6.4e6},
    "Moonlet": {"mass_kg": 7.0e22, "radius_m": 1.7e6},
}

initial_conditions = {
    "Primary": {"position_m": [0, 0, 0], "velocity_m_s": [0, 0, 0]},
    "World": {"position_m": [1.0e11, 0, 0]},
    "Moonlet": {"position_m": [1.004e11, 0, 0]},
}
```

For missing velocities, the builder uses a deterministic parent-relative
circular-orbit approximation. This is a convenience initializer, not a
precision ephemeris. Root bodies default to zero velocity. An `orbital_pole`
3-vector can be supplied per body to select the generated orbit plane.

Parent relationships are validated for missing references and cycles. They
define hierarchy; they do not restrict Newtonian gravitational interactions.

## Satellite input

The existing convention is retained:

```python
satellite_topology = {
    "Earth": systems,                    # dictionary-defined populations
    # "Mars": "data/mars_satellites.tle", # TLE-defined population
}
```

Dictionary-defined satellites use the resolved radius and gravitational
parameter of their named parent. TLE input continues through the existing
`TLESatellites` implementation, whose current epoch is 2025-01-01. Explicit
TLE epoch selection is not yet supported by this builder and is rejected
rather than silently ignored.

## Coordinate frame and domain

`coordinate_frame` selects one of four inertial Cartesian conventions:

- `barycentric` (default): preserve particle positions and subtract the
  full-system centre-of-mass velocity. This is the legacy implementation;
  it is not a full position-and-velocity recentering.
- `most_massive`: subtract the most massive particle's initial position and
  velocity from all particles.
- `inertial`: preserve positions and velocities in the supplied inertial
  origin/axes.
- `ssb_icrf`: strict no-transform mode for input state vectors already in the
  Solar-System-Barycentric ICRF frame (e.g. imported ephemerides).

These are one-time Galilean frame choices. Axes remain inertial and the
system is not continuously recentered or rotated. The selected frame's origin
and axes are recorded in the metadata and ledger; the ledger also records the
selected `run_parameters.coordinate_frame`. Trajectory SI units are metres,
metres per second, kilograms, and seconds. A simulator inertial frame is not
itself an Earth-fixed/geodetic frame: analysis must subtract the target body's
state and apply an explicitly defined body-orientation transform before using
geographic station coordinates.

The optional `domain` describes a geometric simulation domain. It does not
change the force law or impose a gravitational cutoff.

```python
domain={"shape": "sphere", "radius_m": 1.0e9}
# or
domain={"shape": "box", "half_extent_m": [1.0e9, 1.0e9, 1.0e9]}
```

## Direct builder use

The builder can be used without running the simulator:

```python
from satellitic.builder import build_simulation

built = build_simulation(
    universe_constants={"G": 6.67430e-11},
    initial_conditions={
        "Earth": {"position_m": [1.496e11, 0, 0], "velocity_m_s": [0, 29780, 0]}
    },
)

run_system = built.run_system
resolved_constants = built.celestial_constants
resolved_topology = built.system_topology
resolved_initial_conditions = built.initial_conditions
```

The returned `BuiltSimulation` contains the constructed `run_system`,
resolved universe and celestial constants, normalized topology, resolved
initial conditions, legacy constants adapter, and an override report.

## Output and propagation boundary

For `trajectory_ABD.trj`, the simulator writes the binary trajectory, its
metadata sidecar, and a `.ledger.json` file. The ledger records the resolved
universe constants, celestial constants, normalized topology, initial
conditions, particle registry, mass partitions and satellite-parent links.
The trajectory remains the source of numerical phase-state frames; the
ledger does not duplicate all position/velocity arrays.

This refactor does not rewrite `run_chunk`, `step_fn`, `accel_total`, or the
Velocity Verlet integrator. It prepares the existing `DynamicParams` and
`StaticConfig` structures and calls the existing propagation functions.
The current J2 acceleration is unchanged; the builder exposes body-specific
J2, radius and gravitational parameter data for the later general-vector J2
work.
