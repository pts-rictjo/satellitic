# Propagation result integration in satellitic

`PropagationOutput` is the application-side structural view of
`pyitu.PropagationResult`. The adapter accepts either this local dataclass or
an object exposing the same result attributes, so pyitu remains an optional
runtime integration rather than a mandatory dependency.

Deterministic and stochastic outputs carry `attenuation_db`; statistical
outputs carry `exceedance_curves`. The current frame-by-frame
`RadioLinkAnalyzer` intentionally remains deterministic-only. It rejects
statistical/stochastic results until dedicated operators implement their
semantics. In particular, a statistical exceedance quantile must never be
broadcast across trajectory frames as though it were a deterministic fade.

`PropagationOutput` preserves `status`, `validity`, `provenance` and `warnings`
when crossing the adapter boundary. Statistical spectral evaluation is
explicitly rejected by the deterministic spectral helper; a future statistical
operator must evaluate each frequency with the model's own frequency-dependent
statistics and retain the probability axis.
