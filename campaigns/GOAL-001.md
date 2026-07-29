# Campaign log — GOAL-001 (δR closure: stable AND accurate, per-cell)

Backfilled 2026-07-28 per I32 adoption; live from here. One entry per
iteration: what / why / result / what it changed. Memory is the loop's state.

## Context at campaign start
- Champion: `deriv7_cond_local_w31` (width-31 conditioned stencil; best ep94
  file on disk; the 07-15 frozen ep32 was the arms' original warm). A-priori
  N̈ per-cell 0.02–0.48 (most cells 0.02–0.14) — the model learns the
  derivatives well. The problem is purely stability of the augmented scheme.
- Theory: analytic-closed AB2CN2 is stable at all three ΔTs (stability
  regions verified before any of this); bare AB2CN2 amplifies at coarse ΔT —
  carrying it to RK4-region ΔTs is the closure's mission, not a ceiling.

## It-1 (07-21/22): hinge penalty, truth states — jnn_ft_v1 (λ=5, anchor .03)
Why: Test A proved the analytic-freeze certificate blind (read ~1.0, true
~1.8) → penalize the network's OWN Jacobian (autodiff JVP companion, amortized
power iteration). Result: early versions numerically ill-behaved (divergent ρ̂
magnitudes at ep0) → validity mask + log-space hinge added (369c9d9).

## It-2 (07-22/23): λ escalation — jnn_ft_l5, l10, l10a04 (λ=10, anchor .4)
Result: pooled ρ̂ mean settled ≈1.32–1.39 for λ ∈ {5,10} and anchor ∈
{.03,.4}; free rollouts at s3 continued to blow up. ANOMALY: λ-insensitivity.

## It-3 (07-27): diagnosis of the λ-insensitivity (the autopsy that set the loop)
- Harness first: nn_amplification U3 (JVP≡FD) failed — root cause the LIVE
  σ̂-conditioning arcsin near-singularity on saturated shells; fixed with
  --freeze-sigma + FD eps grid to 1e-7. All gates then PASS (U3 2.4e-5).
- Certified numbers: warm w31 ρ(truth IC)=2.26, ρ(dev-10)=3.99, rollout blows
  up at step 22. a04: ρ(IC)=1.28 but ρ(dev-30)=1.88 and increasing.
- a04 accuracy autopsy PER CELL: N̈ degraded in 41/41 (3–20×; b2/b25@1.5e-2
  catastrophic), Ṅ degraded all FRC cells, N⃛ improved 30/41 (optimizer
  traded trained orders for the untrained one). → Sanaa rulings: pooled
  metrics NEVER (the pooled ρ̂ mean hid this for days); accuracy collapse =
  STOP-AND-ACT (anchor escalation, not another arm at the failed anchor);
  truth-state ρ must pass BEFORE rolled states (a perfect closure's rolled
  states ARE truth states); bare amplifying at coarse dt is the mission
  statement; U1 gate is informational at coarse dt (bare power-ρ > frozen-vN
  is shell-coupled advection physics).
- Instruments built: jnn_rho_by_root.py (per-(member,ΔT) ρ with bare +
  r3anal controls per cell), rho_by_window.csv logging.

## It-4 (07-27): dev-state hinge arms — dev15 (anchor .4) ∥ a12 (anchor 1.2)
Why: cover the rolled-state manifold. Result (partial, both KILLED by the
acceptance-ordering ruling): dev15's anchor HELD to ep8 (med
[.045/.048/.228]) — the dev-state penalty is not the accuracy killer the
IC-state one was; rollout-val oscillated strongly. Superseded before verdict.

## It-5 (07-27): truth-stage hinge with the anchor ruling — t0_a12 (λ=10, anchor 1.2)
Status: was running at the third cluster outage; final state unknown. SUPERSEDED by
It-6 (killed on recovery). Its one datum still wanted: whether anchor 1.2
holds under the IC-state hinge (a04's failure mode).

## It-6 (07-28, LIVE): Jacobian-ACTION matching — jnn_match_a12 [the reference-quality idea]
Claim (Sanaa directive + theory): a zero-error network reproduces the LTE, so
J_NN must EQUAL J_anal (r3anal) as an operator at ANY state; therefore train
‖J_NN·u − J_anal·u‖²/‖J_anal·u‖² at truth ICs AND 15-step rolled stacks —
a state-dependent, achievable-by-construction stability target (replaces the
fixed 0.98 hinge, which fights legitimate transient growth).
Expected evidence: per-window ρ_NN → ρ_anal convergence in rho_by_window.csv;
per-cell ρ table passing criterion 1; anchor medians holding.
Cost: ~35 GPU-h. Kill condition (pre-registered): if after 10 epochs the
match loss plateaus while median ρ_NN−ρ_anal per cell stays > 0.2 with anchor
healthy, the probe subspace is insufficient → kill; next lever = multi-apply
probes / probe re-keying, then frozen-conditioning penalty stepper.
Built: trainer mode `jnnmatch` + launcher (wiener e1af85c); fires on recovery.

## Ranked idea queue (post-It-6, by information per GPU-h)
1. [running] w31 per-cell ρ baseline (rhoW31 array) — the target map; also
   measures ρ_r3anal per cell = the theory check. Zero marginal cost.
2. [GREEN, next arm] jnn_match_a12 verdict → if kill-condition trips:
   multi-apply power iteration (k=3 applies/visit) — estimator-quality fix,
   cheap code change, kills the "probe subspace" hypothesis either way.
3. [GREEN] frozen-conditioning penalty stepper (freeze_sigma=True steppers
   for the penalty path only) — removes the near-singular arcsin gradients;
   kills the "noisy conditioning gradients" hypothesis.
4. [GREEN] λ/anchor proportional escalation within ranges (only after 2–3
   verdicts — low information until the mechanism questions are settled).
5. [YELLOW, designed not launched] W2 loop-gain structural override
   (--nddot-depth 4): sum|W2| 102→12; predicted G 4.25→0.5 at 7pt→4pt. Costs
   FD accuracy order — needs Sanaa's trade-off ruling.
6. [YELLOW, sketch] per-shell spectral-radius matching (match |Ĵ| shell-wise,
   not just along one probe) — if single-probe matching converges but rolled
   stability still fails.

## Ruling (2026-07-28, binding state per I32): Sanaa ratified ALL
Criterion (4 per-cell gates), budget (500 GPU-h / 3 wk / 2 arms), tier split,
and the ranked queue as presented — including pre-approval of the two YELLOW
designs (W2 --nddot-depth override; per-shell spectral matching): they may
launch WITHOUT re-queuing when ranked up, FD-accuracy trade-off table due with
the W2 verdict. Loop armed.
