## Important provenance note

Horizons API currently does not expose a parameter for pinning a request to
DE440 or DE441. Initial state vectors are fetched from the service-selected
solution and the sidecar records that fact. The packaged gravitational
parameters are sourced from JPL's DE440 GM table. Use a local DE440 SPK reader
if strict kernel-pinned reproducibility is required.

TRJX v3 float64 support.
