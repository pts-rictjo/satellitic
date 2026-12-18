# Testing satellitic

The test suite is split into a core suite and an optional propagation suite.
The core suite must be usable without installing `pyitu`; the propagation
suite exercises the integration with the separately maintained `pyitu`
package.

## Core tests (default)

Install the development dependencies and the local package:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The default pytest configuration selects tests not marked `pyitu`. This
includes geometry, trajectory, dynamics, configuration, analysis contracts,
and tests of generic propagation-adapter behaviour that do not require the
external package.

To select the core suite explicitly:

```bash
python -m pytest -m "not pyitu"
```

## Optional pyitu integration tests

Install the propagation extra in addition to the development dependencies:

```bash
python -m pip install -e ".[dev,propagation]"
python -m pytest -m pyitu
```

These tests are deliberately retained in the repository. They cover the
satellitic-to-pyitu boundary, atmospheric field sampling, P.676/P.619 and
terrain-diffraction adapters, spectral propagation, and the P.676 validation
campaign. Tests that require `pyitu` also use `pytest.importorskip`, so the
optional selection reports a skip rather than an import error when the
package is not installed.

## Run every test

With `pyitu` installed, run both marked and unmarked tests:

```bash
python -m pytest -m "pyitu or not pyitu"
```

The marker is an execution boundary, not a claim that every optional test is
an independent physical validation. Some tests validate API contracts or
synthetic-field behaviour; see the individual test names and the P.676
campaign report status for the scope of each check.


## End-to-end physical and ephemeris regression tests

The core suite also includes offline tests for the public Earth J2 simulation
path and the Horizons interface:

- `tests/test_earth_j2_end_to_end.py` runs J2-on/J2-off trajectories through
  `main_simulator`, reads the generated TRJX files, checks prograde/polar/
  retrograde nodal precession against first-order secular theory, and verifies
  second-order timestep refinement.
- `tests/test_ephemeris.py` checks Horizons vector parsing, SI conversion,
  SSB/ICRF/TDB and geometric-vector request parameters, state loading, and
  comparison residuals. It also checks compact queries for uniformly spaced
  frames and URL-length-aware chunking for irregular `TLIST` epochs. These
  tests use mocked HTTP responses and do not require network access.

For the longer standalone J2 validation report (including CSV, JSON, and a
plot), run:

```bash
satellitic-validate-earth-j2 --output-dir earth_j2_validation
```

The automated J2 tests are intentionally shorter than that campaign. They
validate the simulator path and numerical behaviour, but do not replace
external orbit-determination validation or a comparison with an independent
high-fidelity Earth gravity model.
