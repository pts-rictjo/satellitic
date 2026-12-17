# Frame and Earth-orientation changes

## 0.3.16

- Added optional ERFA/SOFA IAU 2006/2000A celestial-to-ITRF transformation.
- Added explicit TDB/TT/UT1 epoch and polar-motion inputs; no implicit time-scale
  conversion or invented EOP values.
- Added WGS-84 geodetic station ECEF and local ENU azimuth/elevation helpers.
- Added trajectory/provider epoch matching in `TrajectoryFrameAdapter`.
- Retained the simple constant-spin transform for idealized body models.
- Documented why the supplied simulation spin-axis constant is not an Earth
  orientation solution and what EOP data remains necessary.
