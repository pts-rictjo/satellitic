# Satellitic command-line interface

The unified `satellitic` command is a thin front end to the existing Python
application services. It does not implement a second simulation or analysis
pipeline. Install the package (or run from a source checkout with
`PYTHONPATH=src`) and use `satellitic --help`.

The same interface is available as `python -m satellitic`.

## Commands

```text
satellitic
├── simulate run CONFIG.json
├── analyze
│   ├── preflight SCENARIO.json STUDY.json
│   └── run SCENARIO.json STUDY.json [--output RESULT.json] [--preflight-only]
├── trajectory
│   ├── inspect TRAJECTORY.trjx
│   └── stats TRAJECTORY.trjx [--energy]
└── validate
    ├── list
    └── earth-j2 [validation options]
```

### Run a radio study

A radio study deliberately has two inputs:

- `satellitic.scenario`: trajectory, reference frame/body, terrestrial points,
  station groups, radio systems, antennas and links.
- `satellitic.study`: requested metrics, protection criteria, propagation
  profiles/assignments, statistics and execution controls.

First validate without executing:

```bash
satellitic analyze preflight scenario.json study.json
satellitic analyze preflight scenario.json study.json --output preflight.json
```

Then execute:

```bash
satellitic analyze run scenario.json study.json
satellitic analyze run scenario.json study.json --output results/study.json
```

The default result path is derived from the study filename by replacing its
suffix with `.result.json`. `--preflight-only` is also available on `analyze
run`. The command calls `RadioStudyRunner.from_json`, `preflight_report` and
`run_to_json`; it does not duplicate their logic. Custom propagation adapters
and model registries remain available through the Python API.

The current runner supports deterministic per-frame attenuation modes. It
rejects unsupported stochastic propagation modes rather than silently
approximating them.

### Trajectory tools

```bash
satellitic trajectory inspect run.trjx
satellitic trajectory inspect run.trjx --precision float64 --output inspect.json
satellitic trajectory stats run.trjx
satellitic trajectory stats run.trjx --include-particles --energy
```

Energy diagnostics are opt-in. The statistics command is read-only and writes
a JSON report next to the trajectory by default. Per-particle statistics are
automatically included for populations of at most 32 particles; use
`--include-particles` or `--no-particles` to override that behaviour.

### Simulation and validation

```bash
satellitic simulate run simulation.json
satellitic validate list
satellitic validate earth-j2 --duration-days 10 --dt 10
```

`simulate run` passes the JSON object's keys to `main_simulator`. The Earth J2
validation command invokes the existing end-to-end validation workflow.

## Python API

The CLI is optional. The same application services remain directly callable:

```python
from satellitic.analysis import RadioStudyRunner

runner = RadioStudyRunner.from_json("scenario.json", "study.json")
preflight = runner.preflight_report()
result = runner.run_to_json("study.result.json")
```

## Compatibility

Existing entry points (`satellitic-run`, `satellitic-iotools` and
`satellitic-validate-earth-j2`) are retained. The trajectory diagnostics
module invocation remains available for compatibility, although the unified
`trajectory stats` command is now preferred.
