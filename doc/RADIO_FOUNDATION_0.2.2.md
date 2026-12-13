# satellitic 0.2.2 — radio calculation foundation

Built on the verified 0.2.1 float64-compatibility source archive.

## Added
- Frame-explicit ENU basis and ECEF LOS azimuth/elevation.
- Inertial-to-body-fixed Rodrigues rotation using scenario spin-axis and uniform-rotation parameters.
- Reusable isotropic, constant and tabulated azimuth/elevation antenna gain evaluation.
- Rectangular occupied-band overlap and piecewise-constant TX emission-mask / RX filter-mask integration.
- Free-space path loss, received-power link budget, far-field PFD and thermal receiver noise.
- Linear-power aggregation and I/N, I/S ratio calculation.
- Lazy pyitu 0.12 P.676-13 batch and P.838-3 rain-specific-attenuation adapters.
- Ground-to-ground and satellite-to-ground endpoint geometry helpers.

## Scope and limitations
This is the radio calculation foundation, not yet a complete end-to-end trajectory
radio evaluator. The current increment does not yet stream the full trajectory
through antenna pointing, atmospheric ray construction, propagation and receiver
aggregation in one orchestration path. P.676 batch integration consumes already
sampled atmospheric segment states; it does not yet construct curved/refracted
atmospheric rays for each satellite-ground path. P.838 returns specific
attenuation in dB/km and requires a separately modelled rain path length.

Geometry helpers require endpoints in a common Cartesian frame. Use the provided
inertial-to-body-fixed transform before local ENU calculations when trajectory
coordinates are inertial. The supported orientation remains fixed-axis uniform
rotation and the current spherical-body assumption.

## Validation
- Analysis tests: 20 passed, including pyitu 0.12.0 P.676 and P.838 adapter tests.
- Broader available suite: 47 passed.
- Full default pytest collection remains blocked by pre-existing missing
  `satellitic.gravity_validation` and `satellitic.simulation` imports in legacy
  tests. Those unrelated modules were not changed.
- Tests used CPU; no ROCm/GPU benchmark or validation was performed.
