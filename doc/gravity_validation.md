# Earth J2 orbital validation

The current repository provides an end-to-end J2-on/J2-off validation through
`src/satellitic/validation/validate_earth_j2.py`. It runs the public
`main_simulator` path, writes TRJX trajectories, reads them back, and compares
measured orbital-plane nodal drift against the first-order secular J2 rate.

This supersedes an older pointwise validation document that described helper
functions from a removed `satellitic.gravity_validation` module. Those old
function names are not part of the current public API.

## Run

```bash
satellitic-validate-earth-j2 --help
```

Or invoke it from Python:

```python
from satellitic.validation.validate_earth_j2 import validate_earth_j2

result = validate_earth_j2(
    output_dir="earth_j2_validation",
    duration_days=10.0,
    dt_s=10.0,
    output_interval_s=600.0,
)
print(result)
```

The validator compares J2 enabled and disabled cases for circular Earth-centred
orbits at selected inclinations. For a prograde orbit below 90 degrees, the
first-order secular J2 nodal rate is negative. The J2-off case should show no
secular nodal drift beyond numerical noise.

## Assumptions and limitations

- The generated orbit inclination is currently defined relative to inertial
  +Z, so the Earth spin axis must align with +Z for this validation.
- The comparison uses osculating elements from a finite integration and a
  first-order mean-element analytical rate; short-period terms and finite
  observation windows produce residual differences.
- The validation isolates J2 from J3/J4, third-body perturbations, SRP and
  tesseral terms.
- It is a regression/validation workflow, not an independent NumPy
  implementation of every production force term.
