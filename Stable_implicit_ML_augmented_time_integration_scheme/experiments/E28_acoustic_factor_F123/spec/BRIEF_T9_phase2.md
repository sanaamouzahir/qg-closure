# Brief: stream T9, PHASE 2 (1D support for the 3D lane A1). Read COMMON_RULES.md first.

Source: the main thread, 2026-10-10, relaying Sanaa's Phase 2 (verbatim intent in
experiments/E11_overnight_autonomy/report/WEEKEND_ORDERS_20261009.md, section "PHASE 2"). Goal: the cheapest, most
stable (largest Δt), high-order scheme on as many cases as possible. E28's lane: laptop 1D support for A1, the
acoustic factor in 3D (experiments/E29_acoustic_factor_3D; read its LOG and report to see what A1 needs).
Read-only: E29, E27. Never touch their processes.

## Base for every T9 run (the provisional base; each item is a declared input, not a change)
- Weights: **pe_pfloor**. Set
  E28_WEIGHTS=C:/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/results/O1/sets/pe_pfloor.json
  The set has distinct poles: 2 complex pairs and 1 real. Its μ is unchanged: Wnp1(0) = 29/48, Wd(0) = −1/8, checked
  by e28_weights.check(). E matches the JSON to 3e-16.
- Heat factors become complex-shifted (I − (Δt/p_j)L). e28_precond.heat_g() already returns Δt/p_j. **First task:
  verify** that every heat-block path handles complex g_j: production 6c, the temperature form TH in
  code/t8_heatblock.py, and the CG on the E row (complex symmetric, so COCG or GMRES; plain CG is invalid for complex
  shifts). Check against the dense exact E(X)⁻¹ to round-off. Conjugate-pair factors applied to a real vector must
  give a real result up to round-off: verify this. Report what had to change; each fix is one declared change.
- Heat block: temperature form (TH). Arm P+TH (report/T8_heated_fixes.md, top) is the starting arm.
- μ⁻¹ by the ONE-SOLVE form, μ⁻¹q = Im[(B − r₁)⁻¹q]/(a₂ Im r₁) (Sanaa's ruling). Add it as an option in your own
  module. E28's library default switches only after the T2/T4 queues finish; the coordinator does that.
- Solver: GCRO(10) with the true-residual check on (this is the main thread's standing rule, not a ruling by Sanaa).
  Scalar tolerance 1e-6, or T4's FFT-conditioned settings (F1: COCG+FFT 1e-1; F2: GMRES+FFT 1e-3).
- Stop rule: guarded E1 with the floor band ON, as in the provisional base. Stall2 + divergence guard is
  provisional in O2; mirror it as an option, not a default.

## Tasks, in priority order (one change per arm; every run per the run-description standard)
1. **pe_pfloor port and smoke.** Repeat the P+TH results from T8 (heated wave at Mach 0.3 at CFL 2/4/8; heated wave at
   rest at CFL 2/4) on pe_pfloor. Report the differences against option B: f/step, error, stops.
2. **Prototypes A1 needs before 3D** (check E29's LOG for its current blockers and prioritise those):
   - variants of P+TH;
   - the k / τ trade-off (k = 1, 2, 3 against inner τ, with total f per step and stops);
   - the boosted base F2(a) with VARIABLE velocity: derive and verify a portable elimination, or a portable
     Krylov solve with a cheap conditioner, to replace the 1D sparse LU. This is the open 3D item from T6/T7.
     Verify against dense to 1e-12 and give its cost in scalar matvecs per application.
   - the one-solve μ⁻¹ inside F2(a).
3. **The heated limit at rest, CFL 8** (P+TH fails at step 1 on the floor rule). Diagnose one change at a time:
   kept-space reset, floor band, exact chord solve, heat CG, k. Name the binding piece with numbers, as T3 did.
4. **The density-spot frozen-chord stall** (T3: exact chord solves stall at 4e-2 / 7e-3 of G0 while exact Newton
   reaches 2e-6 / 3e-7). Candidates, one change each: refresh the chord at the predictor or mid-step, a
   chord-update rule, Newton–chord hybrids. Measure f-calls and stability.

## Resources
- RAM gate: reuse code/t8_ramgate.py. It re-reads results/T8/ramgate_gb.txt, currently 0.4 GB. Keep it.
- Processes: at most 1 while the T2/T4/T8 queues still run (E28 total cap 6). Up to 4 once the coordinator posts
  "[coord] PHASE 2 CAPACITY" in the LOG.
- Laptop sleep on AC is disabled. Wall times are still "loaded" unless a quiet window is posted.

## Deliverables
report/T9_phase2.md: tables per task, the recommendation to A1 at the top, and the rerun command. LOG lines prefixed
[T9], with stamps from `date`. Hand back with a concise plain-English summary. Do not commit.
