# Package structure and ownership

This document distinguishes the active simulation path from supporting and
legacy modules. It is an ownership guide, not a promise that every listed
module is imported by every simulation.

## Active simulation path

- `main_simulator.py`: public orchestration entry point.
- `builder.py`: resolves topology, constants, initial conditions, and satellite populations.
- `simulator.py`: JAX state initialisation and integration kernels used by the orchestrator.
- `gravity.py`, `collisions.py`, `neighbors.py`, `reduce.py`, `special.py`: numerical/support components.
- `constants.py`: current system/body/satellite data structures and compatibility constants.
- `iotools.py`: trajectory and sidecar I/O.

## Celestial data and initial conditions

- `ephemeris.py`: Horizons state acquisition and `SolarSystemDefinition`.
- `planetprofiler.py`: selects paired planet topology/constants JSON files.
- `data/`: standard multi-body solar-system definitions.
- `planets/`: single-planet profiles.

`SolarSystemDefinition.build_kwargs()` is the hand-off to the builder.
`SolarSystemDefinition.analysis_environment()` derives the analysis body's
radius and orientation inputs from the same constants used by the dynamics
model. The prime-meridian angle remains an explicit analysis-epoch input.

## Analysis pipeline

`analysis/` is the trajectory-driven analysis package. It reads trajectory
files and sidecars and resolves scenario, visibility, and pointing behaviour.
Radio, beam, geometry, and EPFD modules outside this package are reusable
calculation components; they are not automatically invoked by `main_simulator`.

## Supporting and legacy modules

- `constellation.py` and `propagate.py`: constellation/TLE preparation and propagation workflows.
- `visualise.py`, `dhiemap.py`, `dmap.py`, `drotmap.py`: visualisation utilities.
- top-level `visibility.py` and `simulation.py`: older/alternative workflows;
  the trajectory-driven API is `main_simulator.py` plus `analysis/`. Keep these
  modules for compatibility until downstream imports have been audited.
- `validation_tests.py`: standalone geometry validation helper, not part of the
  main simulation or analysis execution path.
- `gravity_validation.py`: independent numerical reference/validation routines
  used by tests and manual verification.

Tests belong under the repository-level `tests/` directory, not inside the
importable `src/satellitic/` package. Benchmarks belong under `benchmarks/`.
