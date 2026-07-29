# BRANCH — exp/lean-stencil

## Purpose

Cost axis of the temporal-closure trade-off: determine how many time lags the closure requires. S=7 is expensive at inference (7 lags in the rollout buffer, 14 input channels, I/O), but most of its value is believed to concentrate in the second-derivative accuracy jump. Hypothesis: a smaller S — or a **non-contiguous lag pattern** — retains nearly all of the S=7 accuracy on the second-derivative channel at substantially lower memory/I/O cost.

## Formulation / variant vs main

No model change; a data/config sweep on main's trainer:

- **(a) S-sweep**: slice S ∈ {4, 5, 6} from the SAME existing deep 28-mark builds (`slice_deriv_from_deep.py --n-snapshots S`; no new simulation), then train the control configuration per S. Every sliced S goes through the mandatory resplit-by-window → quiescent-window filter before training.
- **(b) Lag-pattern probe**: non-uniform lags, e.g. {0, 1, 2, 4, 6} — 5 stored fields spanning the same time window as the full 7-lag stencil — if the slicer supports it; otherwise propose the minimal slicer change first (no silent fork).
- Deliverable: an accuracy-vs-S curve (per derivative order, per ΔT tier) alongside memory/walltime per S; success = a leaner stencil within a small tolerance of the S=7 control at lower cost.

## Status

**Seed-only, dormant since 2026-07-08 — gated by design** on the data-pipeline task (ensemble builds → slice → resplit → filter) completing. Only the supervisor brief, branch log, and governance merges exist. Six commits ahead of main, all seed/governance.

## Relation to main

- Consumes main's deep builds and slicer verbatim; produces a cost/accuracy curve that would inform the production S choice on main (and the rollout buffer size of any deployed closure).
- Independent of the other temporal branches' hypotheses (cost axis, not estimator-optimality axis) — can be revived at low cost since it requires no new simulation.
