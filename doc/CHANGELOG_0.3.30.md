# Satellitic 0.3.30

## Group-based analysis configuration

- Added schema-v2 `station_groups` for trajectory-backed satellite populations
  and user-defined terrestrial point collections.
- Added `name_prefix` to trajectory satellite-group selectors, supporting
  constellation populations such as A0..A1000 without enumerating every ID.
- Added group-attached `radio_systems`. A shared transmitter radio system can
  be attached to a satellite group; a shared receiver radio system can be
  attached to a terrestrial group.
- Added deterministic recursive radio defaults: scenario-level defaults,
  then group defaults, then radio-system overrides.
- Compiled group radio systems to virtual station records so the existing
  satellite-to-ground link engine can reuse its station/radio calculation path.
- Added link fields `transmitter_group_id` and `receiver_group_id`; existing
  satellite group and individual station fields remain supported.
- Added strict validation for group types, membership references and radio
  system role/group compatibility.
- Prevented an ITU antenna `model` declaration from silently falling back to
  an isotropic pattern when no pyitu antenna adapter is registered.
- Added group-based scenario/study examples and
  `doc/ANALYSIS_CONFIGURATION_AND_USAGE.md`.

## Compatibility and scope

- Existing schema-v1/v2 scenarios and legacy `satellite_groups` remain
  supported. The new `station_groups` feature requires schema version 2.
- The current group radio-system configuration is shared by all members. For
  heterogeneous subsets, define separate groups/radio systems; arbitrary
  per-member radio parameter arrays are not yet implemented.
- Radio-link execution remains satellite-to-ground. The common pyitu antenna
  resolver/JAX antenna adapter is not yet integrated; unsupported ITU model
  declarations now fail explicitly instead of producing an isotropic result.

## Validation

- `PYTHONPATH=src:<pyitu-source>/src pytest -q tests`: 168 passed.
- `python -m compileall -q src/satellitic`: passed.
- Both new example JSON files parsed successfully; group radio defaults and
  virtual station bindings were inspected.
- Repository-wide pytest collection still has the pre-existing
  `src/satellitic/validation/test_gravity_validation.py` import error for the
  absent `satellitic.gravity_validation` module; it is outside `tests/`.
