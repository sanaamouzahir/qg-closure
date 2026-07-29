# BRANCH — exp/wiener-conditioning

## Purpose

Two coupled research questions on the δR temporal closure (the learned-discretization network that supplies the N-time-derivatives assembling the AB2CN2 ↔ fine-step closure):

1. **Conditioning (the Wiener program).** The trained spatial stencil serves two roles: it approximates ∂x, ∂y and absorbs the differentiated time-FD error. The theory (repo "Error theory" section) shows the optimal stencil correction is regime-dependent, δ★(k) ∝ −ik·C_m·(ΔT·σ(k; Re, β, μ))^(S−m); a single unconditioned stencil can only fit the pooled mean of δ★ across the (Re, β, μ, ΔT) envelope, so its loss floor is the pooled variance of δ★. Question: whether conditioning the stencil on the physical regime — `δ_θ(k) = ΔT^(S−m)·[analytic] × g_θ(k; Re, β, μ)`, with the ΔT power analytic and only g_θ learned — removes that pooled-variance floor.
2. **A-posteriori stability (the rollout campaign, now GOAL-001 on main).** A closure accurate offline can still destabilize the closed time-stepper in rollout. Question: which training-time objective renders the *closed scheme* (AB2CN2 + analytic closure terms + NN term) stable over long horizons without sacrificing accuracy.

## Formulation / variants vs main

Main carries the unconditioned multigrid S=7 trainer (offline per-order derivative loss). This branch adds, in sequence:

**(a) Conditioned local model** (`cond_local`): the regime vector `[dT, β, ν, μ, dx, dy]` enters the stencil as a learned multiplicative factor; the ΔT^(S−m) scaling stays analytic (never learned), preserving dt-portability.

**(b) Rollout-in-the-loss trainer** (`train_deriv_rollout.py`): unrolls the *exact validated a-posteriori stepper* M steps inside the loss (curriculum on M; full-BPTT or truncated-k gradient), batches are per-member unrolls, warm-started from the offline-trained conditioned checkpoint. Gated by construction: zero-NN must reproduce the bare solver bit-exactly; M=1 must reproduce the offline loss.

**(c) Truth-free annulus stability term** (past the last stored truth mark): a hinge on the growth of dealias-annulus enstrophy over free (no-truth) steps,

```
L_stab = Σ_f relu( log Z_ann(f) / Z_ann(f−1) ),   Z_ann = Σ_{|k| > (2/3)(N/2)} |ω̂_k|²
```

clamped (`free-cap`) so that diverged windows do not set the gradient scale, with non-finite-Z windows classified as diverged and excluded before the logarithm.

**(d) Trust-region anchor** (accuracy guard while optimizing stability): per-(member, dT) hinge on the ratio of current offline error to a frozen baseline,

```
L_anchor = relu( err/err_baseline − (1 + margin) )
```

applied to the first two derivative channels only — stability pressure may not silently degrade offline accuracy.

**(e) Von Neumann / spectral-radius machinery** (the stability diagnostics-and-penalty ladder, in order of supersession):
- `wiener_certificate.py`: differentiable per-shell amplification factor |G_eff(k)| of the *closed* AB2CN2 scheme (single-slot closure fold; validity-masked to shells with |dt·σ| below the series' validity radius; developed-state refresh).
- `nn_amplification.py`: matrix-free power iteration of the augmented scheme's spectral radius through the network's autodiff Jacobian J_NN (JVPs), with unit gates (replica==one-step; bare-scheme control; analytic-arm control; JVP==finite-difference; amplitude invariance) and a frozen-conditioning JVP option where the live conditioning map is near-singular.
- `--vn-mode jnn`: penalize the power-iterated spectral radius of J_NN along a persistent probe vector (validity-masked, log-space, at truth states).
- `--vn-mode jnnmatch` (current form, Sanaa directive 2026-07-28): **Jacobian-ACTION matching** — a zero-error network reproduces the local truncation error, so the NN Jacobian action should equal the analytic closure's Jacobian action at any state. Loss along the persistent probe u, at truth ICs and rolled stacks:

```
L_match = λ · ||J_NN u − J_anal u||² / ||J_anal u||²
```

This replaces a fixed spectral-radius hinge (which penalizes legitimate transient growth) with a state-dependent, achievable-by-construction target. Per-window spectral radii of NN and analytic arms are logged per (member, dT), never pooled.

**(f) A-posteriori diagnostic toolkit** (analysis, defaults byte-identical when flags are off): blow-up instrumentation (per-step per-shell enstrophy, bare RHS, applied closure split into analytic/NN/implicit channels; constant-vs-accelerating growth classification); per-shell dissipative projection of the NN correction, `f_NN|_k ← f_NN|_k − min(0, Re⟨f_NN, ω⟩_k)/||ω_k||²·ω|_k` (removes the enstrophy-injecting radial component shell-wise); folded-vs-postadd closure application (`--closure-apply`, differing at the expected order in ΔT); spectral error profiles ε(k); step-wise two-arm lockstep comparison; transient-growth certificate (ρ vs max‖Aⁿ‖, non-normality audit); truncation-term-ratio analysis tying measured rollout behavior to the modified-equation series.

Also on this branch: the manuscript's stability section (von Neumann amplification of bare / analytic-closure / NN-closure AB2CN2, later corrected to the network-Jacobian analysis, mirrored to main).

## Status

**Active — the primary temporal-closure branch.** Latest commits (2026-07-28) implement the jnnmatch penalty and probe-refinement machinery under the GOAL-001 contract ratified on main. The commit history follows a gated ladder: offline conditioned model → rollout-loss trainer with annulus hinge → trust anchor → certificate v2 → J_NN spectral radius → Jacobian-action matching, each step gated (bit-identity, consistency, overfit gates) and each supersession recorded in `DECISIONS.md`.

## Relation to main

- Main's GOALS.md / campaigns/GOAL-001.md *is* this branch's stability campaign (criterion, budget, ranked idea queue with pre-registered kill conditions); the branch is the execution arena, main holds the contract.
- Theory flows to main: the Wiener/error-theory section of CLAUDE.md and the manuscript stability sections originate here.
- Governance flows from main (periodic merges; charter, NaN policy, monitoring conventions).
- Expected eventual merge: the conditioned model + the winning stability objective into `training/` on main, once the GOAL-001 criterion is met.
