# Analysis entry point

The analysis package exposes `RadioStudyRunner` as its highest-level Python
orchestration API. The unified command-line interface now exposes that same
service as `satellitic analyze`.

A radio study uses two typed, versioned JSON inputs:

1. A `satellitic.scenario` file describes the physical and radio-system world:
   trajectory and sidecars, reference body and orientation, satellite and
   terrestrial selections, station groups, terrestrial coordinates, radio
   systems, antenna definitions, propagation/environment settings, and links.
2. A `satellitic.study` file describes what to calculate and how to execute it:
   visibility thresholds, propagation profiles and assignments, protection
   criteria, requested statistics/percentiles, chunk size, precision, seed,
   and realization count.

Example files are provided in
`examples/analysis_station_groups_scenario.json` and
`examples/analysis_station_groups_study.json`.

## Command line

```bash
# Validate configuration and execution readiness, without running frames.
satellitic analyze preflight scenario.json study.json

# Execute the configured study; default output is <study>.result.json.
satellitic analyze run scenario.json study.json

# Execute preflight only through the run command.
satellitic analyze run scenario.json study.json --preflight-only
```

The CLI is a thin adapter around `RadioStudyRunner`; it does not implement
physics or a separate execution pipeline. Use `satellitic analyze --help` and
`satellitic analyze run --help` for all options.

## Python API

```python
from satellitic.analysis import RadioStudyRunner

runner = RadioStudyRunner.from_json("scenario.json", "study.json")
preflight = runner.preflight_report()
result_path = runner.run_to_json("results/study.json")
```

Lower-level public pieces include `AnalysisScenario.from_json`,
`StudyRecipe.from_json`, `StudyPlan.compile`, and the geometry, visibility,
pointing, link, propagation and statistics operators.

## Current execution boundary

The current `RadioStudyRunner` executes deterministic per-frame attenuation
modes. Non-deterministic propagation modes are rejected until the relevant
statistical/stochastic study operators are integrated. Some propagation
profiles require an adapter through `propagation_adapters` or the model
registry; the CLI's basic JSON workflow does not invent or silently substitute
those adapters. Use the Python API when custom adapters or registries are
needed.
