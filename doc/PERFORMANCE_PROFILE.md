# Radio-link performance profiling and kernel optimization

## Enabling stage profiling

Add this to the study recipe:

```json
{
  "performance": {
    "profiling": true
  },
  "pointing_sweep": {
    "enabled": true,
    "time_chunk_size": 4096,
    "candidate_batch_size": 8
  }
}
```

`RadioLinkAnalyzer.run()` then returns `performance_profile` with accumulated
wall-clock seconds, call counts, mean time per call, the last processed array
shape and the share of instrumented stage time. Profiling is opt-in; disabled
runs return `performance_profile: null` and do not call the timer in inner
stages.

The principal stages are:

- `geometry_ground_transform`: rotate stationary ground points into the
  inertial frame for each trajectory batch.
- `geometry_satellite_ground_links`: range, LOS, inertial-to-body-fixed
  conversion, ENU azimuth and elevation for all ground points and candidates.
- `avoidance`: optional NGSO/GSO angular exclusion.
- `antenna_and_spectral_setup`: satellite-frame angles, TX/RX antenna gain and
  spectral-overlap compilation for each configured link/receiver.
- `propagation_adapter`: time spent inside the injected propagation adapter,
  including its validation and output conversion.
- `link_budget_and_power_accumulation`: free-space loss, propagation/loss
  application, spectral component accumulation and receiver-power assembly.
- `population_aggregation`: linear-power aggregation across candidate links.
- `pointing_sweep_full_trajectory`: global disk-backed sweep, reported
  separately from the per-batch sweep diagnostic.

The profile is observational: it does not change model selection, sampling,
precision or numerical methods. For comparisons, use the same trajectory,
chunk size, propagation data, execution precision and hardware; run once to
warm filesystem/JIT caches where applicable, then compare repeated runs.

Stationary per-link work is compiled before streaming begins: global-to-local
candidate maps, transmitter-assignment masks, permitted service-area masks,
receiver pointing definitions, spectral-overlap components/frequency nodes,
and propagation-adapter references. Receiver antenna patterns and noise are
also cached by station/ground point. This keeps those definitions out of the
per-batch data path.

## Geometry optimization

The satellite-to-ground geometry stage now supports bounded blocks of ground
points while retaining vectorization over candidate satellites. The default
`geometry_ground_chunk_size` is 1 to preserve the original low temporary-memory
profile; increasing it batches multiple ground points and reduces Python loop
iterations, but increases temporary working memory. It retains the existing
spherical local-vertical elevation convention and global TRJ candidate order.

A synthetic CPU microbenchmark (64 frames, 4 ground points, 1,024 satellites;
NumPy float64; seven repetitions, median reported) gave:

| Geometry block size | Wall time |
|---|---:|
| 1 ground point (reference loop) | 0.0507 s |
| 2 ground points | 0.0550 s |

All four returned arrays (distance, azimuth, elevation, LOS) were bitwise
identical. This experiment does **not** show a speedup from multi-point
blocking on this CPU workload, so the memory-safe block size 1 remains the
default. Use the actual stage profile before changing it for a particular
WP5C scenario.

## Pointing candidate evaluation

The pointing sweep now batches candidate boresights. Relative-angle transforms,
antenna-pattern interpolation and linear-power aggregation are evaluated over
`(candidate, time_chunk, link)` blocks. Temporal percentile evaluation remains
candidate-wise and exact, and the final selected orientation is still
re-evaluated to attribute the worst sampled frame and timestamp.

`candidate_batch_size` defaults to 8. Increase it only when memory permits;
the dominant intermediate scales approximately as
`candidate_batch_size × time_chunk_size × eligible_links`. This is a bounded
working set and is independent of total trajectory duration, apart from the
per-candidate aggregate time series needed for exact temporal statistics.

Synthetic CPU benchmark (256 frames, 128 links, 240 coarse orientations,
float64, tabulated antenna pattern):

| Evaluation | Wall time |
|---|---:|
| Scalar candidate loop | 2.1278 s |
| Vectorized, batch size 1 | 1.8192 s |
| Vectorized, batch size 8 | 1.2169 s |
| Vectorized, batch size 32 | 1.4588 s |

Batch size 8 was fastest in this one CPU experiment; 32 incurred larger
intermediate allocation costs. These values are illustrative, not portable
performance guarantees.

## JAX decision

JAX is not yet substituted into the geometry or pointing sweep. The current
production stages exchange NumPy arrays with trajectory memory maps and
injected propagation adapters; transferring every chunk to a JAX device and
synchronizing results can erase kernel speedups, especially on CPU. The
vectorized NumPy implementation is therefore the deterministic reference.

The next JAX experiment should be profile-driven and isolated to the largest
pure numerical kernel. It must compare CPU and available accelerator backends,
include compilation and transfer costs separately, and verify float64 behavior
and numerical agreement against NumPy. Propagation adapters remain independently
profiled; they should not be wrapped in JAX unless their implementations are
actually JAX-compatible.
