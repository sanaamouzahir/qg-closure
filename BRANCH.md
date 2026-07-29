# BRANCH — exp/free-time-fd

## Purpose

Determine whether the exact finite-difference stencil is the optimal time-derivative estimator on real data. The model's time-FD rows (W_unit) use the exact Vandermonde weights — optimal for noiseless truncation, but not necessarily the optimal linear estimator on pooled turbulent snapshots (Sanaa's small-dt linear-regression evidence: the empirically optimal coefficients differ from Vandermonde). This is the temporal counterpart of the Wiener mechanism, dual to the error-absorbing role of the spatial stencil. Hypothesis: letting the time-FD rows learn a data-optimal correction improves the second-derivative channel (the rollout-relevant one) at equal data.

## Formulation / variant vs main

A single localized module change to the S=7 derivative-loss trainer, everything else identical to the control configuration so the delta is cleanly attributable:

- W_unit **rows 1..3 become `nn.Parameter`s, initialized exactly at the Vandermonde weights**; row 0 (ω^(0) = ω_0) stays frozen.
- The analytic 1/dt^k scaling is KEPT — only **dimensionless** (unit-dt) coefficients are learned, so dt-portability across the ΔT sweep survives.
- ORDER CLIP unchanged; no physics conditioning (that is exp/wiener-conditioning's hypothesis, deliberately non-overlapping).
- Init-reproducibility gate: with learning disabled the free-W model must match the control bit-exactly at init.
- Physics-sanity watch item: free coefficients can break the FD moment conditions — this is intentional, but may also introduce aliasing (odd-even / checkerboard artifacts in the learned rows).
- Proposed follow-on (logged, gated on first result): a weight-decay-zero parameter group for the stencils, since default weight decay pulls the learned rows toward zero rather than toward Vandermonde — a prior opposed to the hypothesis under test.

## Status

**Dormant since 2026-07-08.** The module change landed, the gates passed, and one full training run was submitted (2026-07-06); the branch log's last entry still lists the result as pending, and no verdict commit followed. Ten commits ahead of main (the substantive ones: the learnable-rows module, an init-repro verifier, the worktree job wrapper); ~41 behind on governance.

## Relation to main

- Pure experiment branch off main's trainer; no code has flowed back.
- Conceptually a special case of `exp/time-conv` (rank-0 / pointwise limit of the per-lag spatial-kernel idea) and a sibling of `exp/wiener-conditioning` (same underlying theory, orthogonal lever: time-FD rows vs regime-conditioned spatial stencil).
- Recommended close-out: record the launched run's verdict in BRANCH_LOG.md; if negative or subsumed by the conditioning program, fold the conclusion into wiener-conditioning's ledger and archive this branch.
