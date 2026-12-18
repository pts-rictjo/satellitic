# Scenario-driven radio analysis: configuration and usage

This guide describes the hierarchical analysis configuration. Station groups
are optional: global defaults and individual station/radio settings can be used
independently, or combined with groups for shared system properties. It is
intentionally limited to the currently implemented satellite-to-ground
radio-link pipeline.

## 1. Files

A study uses two JSON files:

- **Scenario JSON**: trajectory and sidecars, terrestrial points, station
groups, radio systems, antennas, links and physical-model selections.
- **Study JSON**: execution settings, geometry thresholds, statistics and
protection criteria.

Paths in the scenario's `simulation` section are resolved relative to the
scenario JSON file. The trajectory must have its matching `.meta.json` and
`.ledger.json` sidecars unless explicit sidecar paths are supplied.

See `examples/analysis_station_groups_scenario.json` and
`examples/analysis_station_groups_study.json` for a complete minimal example.

## 2. Points and groups

Groups are an optional organizational layer, not a required parent for a
station. A scenario may use only `radio_defaults` and `stations`, only
individual `radio_systems` attached with `station_id`, or add `station_groups`
when several stations share configuration.

`terrestrial_points` declares each terrestrial location exactly once:

```json
{
  "id": "FS_001",
  "longitude_deg": 18.06,
  "latitude_deg": 59.33,
  "height_m": 45.0
}
```

A satellite group selects particles from the trajectory and its metadata/
ledger. For example, all satellite particles whose names start with `A`:

```json
"station_groups": {
  "system_A": {
    "type": "satellite",
    "selection": {
      "parent": "Earth",
      "types": ["Satellite"],
      "name_prefix": "A"
    }
  }
}
```

`name_prefix` is case-insensitive. Other supported trajectory selectors include
`ids`, `types`, `type_ids`, `where`, `name_contains`, `include` and `exclude`.
The resulting group is resolved to global trajectory particle indices at
analysis initialization. Existing `satellite_groups` definitions remain
supported for backward compatibility.

A terrestrial group contains point IDs:

```json
"fs_network": {
  "type": "terrestrial",
  "point_ids": ["FS_001", "FS_002"]
}
```

Each terrestrial point retains its own longitude, latitude and height. Group
membership does not imply common geometry or propagation conditions.

## 3. Shared radio configuration

`radio_systems` defines radio equipment. A radio system can be attached to a
whole station group, or directly to one station with `station_id`:

```json
"radio_systems": {
  "SYSTEM_A_TX": {
    "role": "transmitter",
    "station_group_id": "system_A",
    "transmitter": {},
    "antenna": {"type": "constant", "gain_dbi": 31.0}
  },
  "FS_RX": {
    "role": "receiver",
    "station_group_id": "fs_network",
    "receiver": {},
    "antenna": {"type": "constant", "gain_dbi": 43.0}
  }
}
```


An individual station does not need a group. For example:

```json
"radio_defaults": {
  "transmitter": {"frequency_hz": 39000000000.0, "bandwidth_hz": 100000000.0},
  "receiver": {"frequency_hz": 39000000000.0, "bandwidth_hz": 56000000.0},
  "antenna": {"type": "constant", "gain_dbi": 0.0}
},
"stations": {
  "SAT_A17_TX": {
    "type": "spaceborne",
    "transmitter": {"power_dbw": 23.0},
    "antenna": {"type": "constant", "gain_dbi": 30.0}
  },
  "FS_001_RX": {
    "type": "terrestrial",
    "receiver": {"noise_figure_db": 5.0},
    "antenna": {"type": "constant", "gain_dbi": 42.0}
  }
},
"radio_systems": {
  "SAT_A17_TX_SYSTEM": {"role": "transmitter", "station_id": "SAT_A17_TX"},
  "FS_001_RX_SYSTEM": {"role": "receiver", "station_id": "FS_001_RX"}
}
```

For an individually configured satellite transmitter, associate the radio
system with the relevant trajectory satellite through
`satellites.<satellite_id>.radio_systems`,
or set `satellite_id`/`satellite_ids` directly on the radio-system declaration.
For an individual terrestrial receiver, attach its station ID to the relevant
terrestrial point using `receiver_station_ids`, or supply `point_ids` on the
radio-system declaration. The link can then refer to the radio-system IDs and
provide `ground_point_ids` where appropriate. No `station_groups` section is
needed for this pattern.

A group-level radio system is compiled to one shared radio configuration; it
does not create a duplicate radio object for every member. A transmitter group
must be a satellite group; a receiver group must be terrestrial.

Defaults are merged in this order (later values override earlier ones):

1. `radio_defaults` at scenario level;
2. `station_groups.<group_id>.radio_defaults` (when the radio system belongs to a group);
3. the individual station's `stations.<station_id>` radio and antenna properties;
4. the radio-system's own `transmitter`/`receiver` and `antenna` properties.

When no group is specified, step 2 is skipped. Existing direct station
configuration and radio-system references remain supported.

For example, global defaults can set common frequency and bandwidth, while a
group sets its power and antenna gain. Radio-system values can then refine the
group defaults. Deep merge applies to nested objects; arrays and scalar values
are replaced, not concatenated.

For equipment that differs materially between members, use individual
station/radio-system definitions. Use groups when a set of stations genuinely
shares system properties; membership does not imply identical geometry or
propagation conditions. A shared group radio system is one common configuration,
not a mechanism for arbitrary per-member numerical overrides.

## 4. Links

A link binds a transmitter radio system and a receiver radio system:

```json
{
  "id": "system_A_to_fs_network",
  "type": "satellite_to_ground",
  "role": "interference",
  "transmitter_group_id": "system_A",
  "transmitter_radio_system_id": "SYSTEM_A_TX",
  "receiver_group_id": "fs_network",
  "receiver_radio_system_id": "FS_RX"
}
```

`role` is `interference` or `wanted`. The transmitter group determines the
trajectory population. The receiver group determines the terrestrial points.
The corresponding radio systems supply frequency, bandwidth, power, receiver
noise figure and antenna pattern. Existing `satellite_group`,
`transmitter_station_id`, `receiver_station_id` and `ground_point_ids` link
fields remain available for earlier configurations.

The currently integrated inline antenna patterns are `isotropic`, `constant`
and regular azimuth/elevation `grid` patterns. Antenna declarations containing
an ITU `model` identifier are rejected rather than silently treated as
isotropic: the common pyitu antenna adapter is a separate integration step.

## 5. Run the analysis

Install satellitic and its dependencies in the active environment. Then:

```python
from satellitic.analysis import (
    AnalysisScenario,
    StudyRecipe,
    RadioLinkAnalyzer,
)

scenario = AnalysisScenario.from_json(
    "examples/analysis_station_groups_scenario.json"
)
study = StudyRecipe.from_json(
    "examples/analysis_station_groups_study.json"
)

analyzer = RadioLinkAnalyzer(scenario, study)
print(analyzer.preflight_report())

# Stream batches; useful for large trajectories.
for batch in analyzer.iter_results():
    print(batch.time_s, batch.interference_dbw, batch.in_db)

# Or run the complete summary/statistics and protection assessment.
summary = analyzer.run()
print(summary)
```

`RadioLinkAnalyzer` currently calculates geometry, visibility/eligibility,
antenna-pattern gains, spectral overlap, free-space link budget, interference
aggregation, I/N and optional I/S/protection statistics. Propagation adapters
can be injected through `propagation_models`; a configured propagation profile
without a matching adapter is an error, not a zero-loss assumption. The pyitu
antenna resolver/JAX antenna backend is not yet wired into this release; use the
currently supported pattern forms until that adapter is delivered.

## 6. Reproducibility and interpretation

- Keep trajectory, metadata and ledger from the same simulator run.
- Record the scenario and study JSON alongside the result.
- Use explicit model and environmental-data versions when propagation adapters
  are enabled.
- `execution.precision: "auto"` follows trajectory storage precision; explicit
  `float32` and `float64` are also available.
- `chunk_frames` controls trajectory streaming memory use.
- Time-percentage protection criteria use elapsed-time statistics, not frame
  percentages. Gaps and incomplete temporal coverage are reported.

## 7. Current scope and limitations

- Radio-link execution supports satellite-to-ground links. Ground-to-ground,
  satellite-to-satellite and general multi-hop networks are not implemented in
  this pipeline slice.
- A group-level radio system shares one configuration across all its members.
  Split heterogeneous members into separate groups/systems until per-member
  override arrays are implemented.
- The current radio-link pipeline uses its documented spherical/uniform body
  orientation adapter and antenna coordinate conventions; it is not a full
  spacecraft-attitude solution.
- ITU-R antenna models should be selected through the forthcoming pyitu
  antenna interface, not approximated by a constant or isotropic pattern.
