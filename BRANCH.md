# BRANCH — exp/recursion-noml

## Purpose

Establish the **no-ML ceiling** for the temporal closure: replace the learned time-FD entirely with the exact derivative recursion. Because the recursion *is* the exact ∂_t, there is no finite-difference truncation floor and no "inner wall" — the reference against which every learned variant's accuracy is bounded. The price is spectral transforms; the branch's comparison axis is therefore COST, not accuracy floor.

## Formulation / variant vs main

- Closure derivatives from the exact chain (no time stencil, no learned model; ΔT appears ONLY in the analytic prefactors of the assembled closure):

```
ω^(k) = L ω^(k−1) + N^(k−1),      ψ^(k) = ∇⁻² ω^(k)
N^(m) = −Σ_{j=0}^{m} C(m,j) J(ψ^(m−j), ω^(j))
```

- Cost floor ≈ 5(m+1) transforms per derivative order with direction-grouped accumulators.
- Open design forks (Sanaa decides at start): the ∇⁻² mechanism — exact FFT (~3 transforms per order) vs learned-local; the flux-vs-advective Jacobian form (the same decision); and the weight-tied recursion cell (one cell unrolled p times yields any N^(p)) as the order-p generalization.

## Status

**PARKED by explicit design since seeding (2026-07-08).** The brief's standing instruction is "do NOTHING on this branch until Sanaa explicitly starts it" — seed + governance merges only, six commits ahead of main. This is the branch form of the "weight-tied recursion cell" roadmap item in main's CLAUDE.md ("parked as the next amazing step after conditioning").

## Relation to main

- Mirrors a first-class roadmap item on main; keeping the branch preserves the reserved lane and its brief.
- When started, its output is a cost/ceiling reference table that calibrates all learned temporal branches (free-time-fd, time-conv, wiener-conditioning), plus the D⁻¹ and Jacobian-form decisions that main's conditioned/recursion model design is explicitly waiting on.
