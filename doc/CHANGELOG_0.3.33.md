# satellitic 0.3.33

## Validation improvements

- Added automated public-path Earth J2 validation for prograde, polar, and
  retrograde orbits, including J2-on/J2-off comparison and timestep refinement.
- Added offline Horizons/ephemeris regression tests for vector parsing, SI
  conversion, SSB/ICRF/TDB conventions, metadata, and state comparisons.
- Added URL-length-aware chunking for irregular Horizons `TLIST` requests;
  uniformly spaced epochs continue to use compact `START_TIME` / `STOP_TIME` /
  `STEP_SIZE` requests.
- Updated testing documentation and synchronized package version metadata.
