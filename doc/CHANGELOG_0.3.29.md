# Satellitic 0.3.29

## Gravity-axis and profile override clarification

- Corrected the package runtime version to `0.3.29` and synchronized it with
  `pyproject.toml` (the supplied 0.3.28 archive reported 0.3.27 at import time).
- Separated `spin_axis` (body rotation pole) from `gravity_axis` (zonal gravity
  symmetry axis). `gravity_axis` defaults to `spin_axis`; an explicit override
  is supported for independently specified axisymmetric gravity fields.
- All zonal coefficients J2..Jn for a given body continue to share one axis.
- `spin_axis` may now be derived from `pole_ra_deg_j2000` and
  `pole_dec_deg_j2000` when the vector is omitted. Explicit vectors take
  precedence; the legacy +Z fallback remains for backwards compatibility.
- Normalized and validated both axes, propagated the selected gravity axis
  through the existing parameter builder, and retained axis/source provenance
  in the resolved body constants written to the ledger.
- Added `docs/GRAVITY_AXIS_MODEL.md` with the physical contract and an example
  overriding Earth constants at the `main_simulator` entry point.

## Compatibility and validation

- No changes to the integration algorithm, force-kernel recurrence, batching,
  or trajectory writer were made.
- Focused simulator/gravity/profile tests: 24 passed.
- Full `tests/` run: 139 passed, 23 skipped, 3 failed because the optional
  `pyitu` package is not installed in this environment; the three failures are
  in propagation-adapter tests, not simulator dynamics.
- Repository-wide pytest collection still encounters the existing
  `src/satellitic/validation/test_gravity_validation.py` import of the absent
  `satellitic.gravity_validation` module.
