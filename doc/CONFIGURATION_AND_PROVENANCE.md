# Configuration validation, inheritance and provenance

Scenario and study inputs are versioned JSON documents (`satellitic.scenario`
and `satellitic.study`). `AnalysisScenario.from_json` and
`StudyRecipe.from_json` perform typed parsing and semantic validation before a
`StudyPlan` is compiled. `RadioStudyRunner.preflight_report()` additionally
constructs the radio pipeline to check trajectory sidecars, selected
particles, station references, link compatibility and model assignments
without streaming the trajectory frames.

## Radio configuration inheritance

Radio settings are resolved per radio system using recursive, leaf-wise merge:

1. `radio_defaults` (global)
2. `station_groups.<id>.radio_defaults` (when a group is used)
3. `stations.<id>.<role>` and `stations.<id>.antenna` (when a physical station is used)
4. `radio_systems.<id>.<role>` and `radio_systems.<id>.antenna`

A missing leaf inherits its previous value. Groups are optional, so global-only
and individual-station configurations are valid. A station may also be used
without global defaults, provided the fields required by the selected analysis
are supplied elsewhere.

Explicit `null` is rejected in inherited radio settings. It is not treated as
an instruction to clear a parent value; omit the field to inherit, or provide a
concrete value. This avoids silently turning a complete radio configuration
into an incomplete one.

## Resolved values and provenance

`AnalysisScenario.configuration_report()` returns each radio system's resolved
radio settings, antenna settings, and source for each leaf. Provenance labels
identify global defaults, group defaults, station overrides, or radio-system
overrides. The same report is included in `StudyPlan.preflight_report()` and
therefore in the `satellitic analyze preflight` output.

Example Python use:

```python
from satellitic.analysis import AnalysisScenario

scenario = AnalysisScenario.from_json("scenario.json")
report = scenario.configuration_report()
print(report["FS_RX"]["radio"])
print(report["FS_RX"]["provenance"])
```

## Execution manifest

Each completed `StudyResult` now includes a versioned
`satellitic.execution_manifest` record containing:

- UTC execution timestamp, Satellitic/Python/platform versions, and available
  NumPy, JAX and pyitu package versions;
- SHA-256 fingerprints of scenario and study JSON files (or canonical hashes
  for in-memory configuration objects);
- trajectory and sidecar paths, sizes and modification timestamps; JSON
  sidecars are also SHA-256 hashed;
- resolved radio configuration provenance;
- compiled study plan, propagation context and radio-pipeline preflight data.

Large trajectory files are not fully hashed by default: their size and
modification timestamp are recorded to avoid an expensive extra full-file
read. For archival reproducibility, retain the trajectory alongside the
result and calculate an external checksum when transferring or freezing the
input dataset.

## Validation boundary

The package's Python parsers remain the authoritative schema and semantic
validators. They currently report the first invalid field encountered rather
than returning a complete multi-error JSON-Schema validation report. Pipeline
preflight is a second validation stage and does not execute frame calculations.
