# Zonal-gravity validation

This module provides independent checks for the production JAX gravity model.
It is intentionally separate from the full 11,082-particle constellation run.

## What is checked

1. `zonal_acceleration_numpy` is an independent NumPy implementation of the
   declared potential convention. It includes point-mass gravity plus zonal
   perturbations and does not call the JAX kernel.
2. `j2_acceleration_closed_form` supplies the familiar vector J2 expression
   as a second, independent check for an arbitrary fixed symmetry axis.
3. `compare_jax_kernel` compares the production JAX *zonal perturbation* with
   the NumPy reference at a selected position.
4. `propagate_two_body_zonal` is a small independent NumPy Velocity-Verlet
   propagator for one test particle. It can run with no harmonics or with a
   chosen coefficient set.
5. `validate_j2_orbit` compares measured nodal (RAAN) drift against the
   first-order secular J2 expression.

All coefficients are unnormalised `J_n` coefficients in

\[
\Phi=-\frac{\mu}{r}\left[1-\sum_{n=2}^{N}J_n\left(\frac{R}{r}\right)^nP_n(u)\right].
\]

The reference radius and gravitational parameter must use metres and SI
units. The spin axis is a fixed unit vector in the same inertial Cartesian
frame as the position vectors. The current model does not rotate the axis
with Earth, nor does it implement tesseral/sectorial terms, precession,
nutation, drag, SRP, or third-body perturbations.

## Quick use

```python
from satellitic.gravity_validation import (
    compare_jax_kernel,
    validate_j2_orbit,
)

# Pointwise comparison of the production JAX kernel and an independent
# NumPy implementation. The result contains absolute and relative errors.
point = compare_jax_kernel(
    [7_000_000.0, 1_000_000.0, 2_000_000.0],
    coefficients={2: 1.08262668e-3},
    spin_axis=[0.0, 0.0, 1.0],
)
print(point)

# Multi-orbit validation. Defaults: 600 km altitude, 53 deg inclination,
# three days, 5 s integration step.
orbit = validate_j2_orbit()
print("Measured RAAN drift:", orbit["measured_j2_raan_rate"])
print("Two-body RAAN drift:", orbit["measured_two_body_raan_rate"])
print("First-order theory [deg/day]:",
      orbit["theoretical_j2_raan_rate_deg_day"])
print("Relative rate error:", orbit["relative_rate_error"])
```

## Interpretation and limitations

- The pointwise test should agree to floating-point precision; this is the
  strongest check of the force formula and coefficient/axis conventions.
- The two-body run should show no secular RAAN drift (apart from numerical
  noise). The J2 run for a prograde orbit with inclination below 90 degrees
  should show a negative nodal drift.
- The secular formula is a first-order mean-element result, whereas the
  integrator reports osculating elements. Short-period terms and finite
  observation windows therefore cause a residual difference. Use several
  orbital periods and repeat with a smaller timestep before setting a strict
  accuracy threshold.
- This validation integrator is deliberately independent and is not intended
  as a production replacement for the JAX simulator.

## Run tests

From the repository root:

```bash
python -m pytest -q tests/test_zonal_harmonics.py tests/test_gravity_validation.py
```
