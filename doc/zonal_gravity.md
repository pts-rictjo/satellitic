# Zonal gravity model

`gravity.accel_zonal_harmonics()` adds the axisymmetric, parent-centred gravity
field of each satellite parent. It is shared by `accel_total()`, `accel()` and
`jaxcel()`, so the different propagation entry points use the same force law.

## Coefficient convention

The model uses the potential per unit mass

\[
\Phi(r,u)=-\frac{\mu}{r}\left[1-\sum_{n=2}^{N}
J_n\left(\frac{R}{r}\right)^nP_n(u)\right],
\qquad u=\hat{\mathbf r}\cdot\mathbf k.
\]

`J_n` are **unnormalised zonal coefficients**, and `P_n` are the ordinary
Legendre polynomials. Do not pass fully-normalised geopotential coefficients
such as \(\bar C_{n0}\) directly. Convert them to this convention first.
The reference radius `R` is the body's equatorial/reference radius, in metres;
`mu` is the body's gravitational parameter in m^3/s^2. The acceleration is

\[
\mathbf a_{J_n}=\frac{\mu J_nR^n}{r^{n+2}}
\left[(n+1)P_n(u)\hat{\mathbf r}
-P_n'(u)(\mathbf k-u\hat{\mathbf r})\right].
\]

For `n=2` this reduces to the usual J2 acceleration. `planet_J2` remains in
`DynamicParams` as a compatibility view of the first column of `planet_Jn`.

## Input model

The preferred input is nested under `celestial_constants`:

```python
celestial_constants = {
    "Earth": {
        "radius_m": 6_378_137.0,
        "mu_m3_s2": 3.986004418e14,
        "zonal_harmonics": {
            2: 1.08262668e-3,
            # Add 3: J3 and 4: J4 here when using a verified coefficient set.
        },
        "spin_axis": [0.0, 0.0, 1.0],
    }
}
```

The J2 value above illustrates the data structure; add higher degrees only from
a verified coefficient set. Verify the coefficient set, reference radius, epoch
and normalisation convention against the gravity-model source before using them
for precision orbit work. `J2` remains accepted
as a legacy scalar. If `zonal_harmonics` is supplied, its degree-2 value is the
source of truth and must not conflict with a separately supplied `J2` alias.

The builder validates degrees (`n >= 2`), finite coefficients and a non-zero
spin axis, then normalises the axis. Missing degrees are zero-padded across
parents. In the current implementation `spin_axis` is a unit vector in the
simulation's inertial Cartesian axes and is held fixed during a run. The default
`[0, 0, 1]` preserves the old implementation; it is not an assertion that the
physical Earth's pole is exactly the simulation Z-axis.

## Scope and limitations

- The model is zonal only. Tesseral/sectorial terms such as C22/S22 are not
  included.
- Body attitude, rotation phase and spin-axis precession are not propagated.
- The multipole perturbation is currently applied to satellites only; no
  equal-and-opposite multipole reaction is applied to the parent. This is a
  deliberate first approximation for artificial satellites around a massive
  body, not a fully momentum-conserving extended-body N-body formulation.
- The general Jn series is truncated at the highest supplied degree. Higher
  degree is not automatically more accurate: coefficients and reference radius
  must belong to a consistent gravity-field product, and the truncation should
  suit the orbital altitude and required accuracy.

## Validation included

`tests/test_zonal_harmonics.py` checks the legacy Z-axis J2 formula, compares
J2/J3/J4 acceleration with the negative numerical gradient of the stated
perturbing potential, checks rotational covariance, and verifies that the
builder and `build_params()` pass coefficients and axes into the JAX arrays.
