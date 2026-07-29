# BRANCH — exp/time-conv

## Purpose

Generalize the time derivative from a pointwise-in-space linear combination over time lags to a per-order **spatiotemporal convolution**. This is the most expressive form of the time-FD-as-Wiener idea; `exp/free-time-fd` is its rank-0 (pointwise) special case. The question is explicitly cost-conditional: whether the added expressivity yields sufficient accuracy gain on the second-derivative channel to justify the parameter/compute increase over the pointwise learnable-FD variant.

## Formulation / variant vs main

- Time derivative per emitted order k: a spatial kernel PER LAG across the S=7 time levels,

```
ω^(k) = Σ_i  K_i^(k) * ω_{−i}        (* = spatial convolution)
```

  with the analytic 1/dt^k scaling retained (kernels are dimensionless, unit-dt — dt-portability across the ΔT sweep survives).
- Init: Vandermonde weights × spatial delta, so epoch-0 equals the control EXACTLY (clean comparison requirement).
- ORDER CLIP unchanged; no physics conditioning.
- Mandatory cost accounting every run: parameters, GPU-hours, peak memory, walltime — success is defined as cost-justified gain relative to free-time-fd, not raw accuracy.

## Status

**Seed-only, dormant since 2026-07-08 — gated by design.** The brief forbids starting the model change until `exp/free-time-fd` lands its first result (this branch's value is defined relative to that number). Only the supervisor brief, branch log, and governance merges exist; no model code was written. Six commits ahead of main, all seed/governance.

## Relation to main

- Off main's trainer; nothing has flowed back.
- Strictly downstream of `exp/free-time-fd` in the experiment DAG (its more-expensive follow-on). If free-time-fd is closed negative, this branch's premise weakens and it becomes the natural next archive candidate; if positive, this is the prepared continuation.
