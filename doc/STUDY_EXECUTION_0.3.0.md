# Study execution layer 0.3.0

## Purpose and package boundary

`satellitic` owns scenario resolution, trajectory streaming, physical link
geometry, visibility/eligibility, antenna and radio link calculations,
interference aggregation, protection evaluation and study provenance.

`pyitu` owns ITU-R propagation equations, recommendation editions, atmospheric
field preparation/sampling and propagation kernels. `satellitic` does not
reimplement ITU-R methods.

The boundary is an adapter contract. A propagation adapter receives the
resolved profile and the physical link inputs for the current streamed batch.
It returns either an attenuation array in dB or a `PropagationOutput` carrying
model, mode, edition, components and diagnostics.

## Study schema version 2

Version 1 remains accepted. Version 2 adds an optional `propagation` section:

```json
{
  "schema": "satellitic.study",
  "schema_version": 2,
  "study": {"id": "example", "name": "Example study"},
  "visibility": {
    "service_elevation_min_deg": 10.0,
    "victim_visibility_min_deg": 0.0
  },
  "protection": {
    "criteria": [
      {"id": "long_term_in", "type": "interference_to_noise",
       "threshold_db": -10.0, "time_percentage": 20.0}
    ]
  },
  "statistics": {"metrics": ["I/N", "I/S"], "percentiles": [50, 95, 99]},
  "propagation": {
    "profiles": {
      "gaseous": {
        "model": "itu-r-p.676-13-annex-1",
        "edition": "13",
        "mode": "deterministic",
        "backend": "numpy",
        "adapter": "p676_spatial",
        "environmental_data": {"source": "era5_annex3", "period": "1991-2020"}
      }
    },
    "assignments": {"ngso_to_fs": "gaseous"}
  },
  "execution": {
    "chunk_frames": 128,
    "precision": "float64",
    "realizations": 100,
    "assignment_sampling": "per_frame",
    "seed": 42
  }
}
```

Protection criteria and requested summary metrics/percentiles belong to the
study. `study.protection.criteria` takes precedence over the legacy
`scenario.protection_criteria` field; the latter remains as a compatibility
fallback. The current statistics implementation supports I/N and I/S, with
configurable percentiles (default 50, 95 and 99).

A link may alternatively select its profile directly using
`propagation_profile`. The `assignments` object maps a link ID (or link type)
to a profile ID. The legacy `propagation_model` field remains supported as an
adapter key or, when it matches a profile ID, as a profile reference.

A profile has:

- `model`: stable model ID, preferably from `pyitu.registry`;
- `edition`: optional requested recommendation revision, checked against the
  pyitu registry when available;
- `mode`: `deterministic`, `statistical` or `stochastic`;
- `backend`: `numpy` or `jax`;
- `adapter`: optional key used to locate the injected implementation;
- `parameters` and `environmental_data`: model configuration and provenance.

The plan resolves model metadata and records status, validation references and
known limitations from the pyitu recommendation registry. Registry entries
marked `partial` or `legacy` are rejected by default. `implemented-with-caveats`
is permitted but its limitations remain in the manifest.

## Compile and execute

```python
from satellitic.analysis import (
    AnalysisScenario, StudyRecipe, RadioStudyRunner,
    LinkGeometryBatch, make_pyitu_p676_batch_adapter,
)

scenario = AnalysisScenario.from_json("scenario.json")
study = StudyRecipe.from_json("study.json")

# The provider supplies atmospheric segment states for each geometry batch.
# It receives geometry=LinkGeometryBatch with endpoints, LOS, local angles,
# time and body orientation, and can sample a prepared pyitu atmosphere field.
def ray_provider(*, profile, context, geometry, frequency_hz, **link_context):
    ...

runner = RadioStudyRunner(
    scenario,
    study,
    propagation_adapters={
        "p676_spatial": make_pyitu_p676_batch_adapter(ray_provider)
    },
)

print(runner.preflight_report())
result = runner.run()
result.write_json("study_result.json")
```

The P.676 adapter calls `pyitu.atmosphere.integrate_path_batch` for NumPy or
`pyitu.atmosphere.jax.integrate_path_batch_jit` for JAX. Its ray provider must
return arrays named `pressure_dry_hpa`, `vapour_pressure_hpa`,
`temperature_k` and `segment_length_km`, with shape `(time, satellite,
segment)`, plus an optional `valid_segment_mask`.

The `LinkGeometryBatch` hand-off contains the ground and satellite endpoints,
LOS, azimuth/elevation, time, body-fixed ground position and body orientation.
This adapter deliberately does not invent the atmospheric ray tracer. The
current `satellitic` release computes straight-line link geometry but does not
yet construct sampled atmospheric segment arrays. A study must supply that
provider until a separately validated ray-segment builder is implemented.

## Current execution semantics and limits

- The existing `RadioLinkAnalyzer` consumes deterministic attenuation per
  frame/link. It rejects `statistical` and `stochastic` outputs rather than
  treating a time-percentage statistic as instantaneous fading.
- P.618-style exceedance distributions and correlated stochastic fading are
  schema-addressable, but their dedicated execution operators are not yet
  implemented.
- `pyitu` spatial P.676 accepts already constructed atmospheric ray segments;
  it does not construct orbital geometry or ray segments.
- JAX x64 is configured once when a study uses a JAX profile and the selected
  study precision is float64. This is a process-wide JAX setting; do not run
  concurrent studies that attempt to change precision policy.
- The current `RadioLinkAnalyzer` is NumPy-streamed. The JAX P.676 adapter
  synchronises the result at the adapter boundary. A future fully device-resident
  execution path can remove this transfer after geometry and aggregation gain
  compatible JAX batch representations.
- No missing propagation model is silently replaced with zero attenuation.

## Result provenance

`StudyResult` wraps the existing radio-analysis report with a manifest that
records scenario/study sources, resolved propagation assignments, pyitu model
metadata, environmental-data declarations, backend and precision. `write_json`
produces a JSON report. Detailed per-ray model diagnostics are also retained in
`RadioLinkBatchResult.diagnostics` for callers using `iter_results()`.


## Atmospheric ray geometry update (0.3.1)

The original adapter contract required an application-supplied ray provider.
Version 0.3.1 adds `build_spherical_atmospheric_rays()` and
`PyITUAtmosphereRayProvider` for a preloaded pyitu atmospheric field. The new
implementation and its limitations are documented in
[`ATMOSPHERIC_RAY_INTEGRATION_0.3.1.md`](ATMOSPHERIC_RAY_INTEGRATION_0.3.1.md).
