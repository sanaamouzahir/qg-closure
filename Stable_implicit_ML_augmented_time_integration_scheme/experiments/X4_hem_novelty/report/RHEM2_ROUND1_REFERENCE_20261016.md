# rHEM₂(E₃) W-form, cancelled round 1: per-cell reading (2026-10-16, Opus judge)

**Label on every number below: accuracy-only reference (full Newton, one-step start).** This is not production form.
Production-form results will come from jobs 26097951 (round 1) and 26101337 (W-form cubic ceiling).

Data:
- Commits 07c7b65f and 73321e5f: 17 entries `E31_lock_scheme/results/R/entries/RHEM__*` and `SMOKE__TGVm_64__x10__n47`.
- All from ORCD job 26018473 (cancelled at 1:41:05).
- Runner: e31_run_x4r.py 21f0cf68 → x4_re31.py 16eb352b → x4_rhem2.py d1ee3112, on an L40S.
- Entry JSONs only. Throwaway extraction scripts in the session scratchpad, float64.

What the runner does (G3 audit §2b/§3):
- W-form, cubic denominator E₃, one shared E⁻¹ action per vector;
- L at the predictor, predictor on the multigrid;
- sharp embedded estimate, contraction-rate stop;
- solves converged to a true relative residual of 1e-10.

Where it differs from production:
- a Newton–GMRES step at **every** correction (no functional corrections, no ρ test);
- a **one-step start at the full Δt**, on the hot bump too;
- after a StepFail: Δt halved, then a one-step restart from the last accepted state.

Errors:
- Same function as the E-form runners (`err_at` = `S6.Norm(uref)(u − uref)`, identical in e31_run.py / e31_run_x3.py / e31_run_x4r.py).
- Same same-grid h/4 reference, same linear upwind-5 f (`recon` UPWIND5, dr [0.1, 0.6, 0.3]).
- So W vs E differences are cross-formulation scheme differences, not norm or reference differences.

Words:
- "solves/step": real + complex shifted solves per regular step. Each action = 1 real + 1 complex solve. The runner's n_S counts a complex solve as 2.
- "V/solve": V-cycles per shifted solve (total V-cycles ÷ solves).
- "corr/step": Newton corrections per regular step.
- "regular" means not the start step and not the tight first two-step step.
- f: raw f count. The W runner counts J·v (n_J) and H[v]w (n_H) separately; the E-form's f is its raw f count.
- March wall: the sum of step walls. Entry wall: the whole cell. The W entry wall includes the unit-cost timing (3 × 11 timings per primitive), which is about 130–300 s per cell.
- Measured weights: J·v = 2.34 f on both grids (Sanaa's 2.3 confirmed). H[v]w = 4.8 f (128³) and 5.1 f (64³). One converged solve = 2.6–2.9 f (128³) and 11.3 f (64³).

## 0. Answers

1. **Strong heater: the W-form does NOT change the first-order behaviour.**
   - W-form observed order between rungs, at common checkpoints: 0.95 (450→1500 at unit 4500), 1.01–1.06 (1000→1500 at 3000 / 6000 / 9000 / 12000), 1.01 (1000→2600 at 13000).
   - E-form at the same checkpoints: 0.86, 0.80–1.02, 0.95.
   - W/E error ratio at the window end: 1.010 (450×, at unit 8550), 1.024 (1000×), 1.039 (1500×), 1.087 (2600×). Q1a 300×: 1.031.
   - The excess is the one-step start decaying: W/E = 2.35–2.50 at the first step, then 1.25, 1.11, …, 1.01.
   - Inference: the first order is not caused by the E-form's guard-tolerated solve error (the E-form audit hypothesis). The W-form solves every step with full Newton and shows the same order. The cause lies in something both formulations share (the problem, f, the reference). This agrees with the tolerance ladder (TOLLADDER §2: loosening F changes nothing).
2. **Hot bump: the one-step-start penalty is large, far beyond the 1-D mirror's 4–6×.**
   - The x1000 base vs base+oracle ratio is 1.29e-3 / 1.21e-6 = 1070×. **It is not a start-penalty measurement.**
     - The oracle cell's first two-step step (1000 → 2000 units, from exact history) failed: GMRES stagnation at correction 2.
     - The run halved and restarted with a one-step start at Δt = 500 units from the exact state at unit 1000. It then ran 59 steps at 500×.
     - So it is a 500× run that is exact through unit 1000. It is no same-Δt exact-history twin.
   - Usable estimate (cross-formulation, stated as such): W one-step-start error ÷ E-form exact-history (oracle) error, same M, same unit:
     - 12.4× (200×, unit 800);
     - 18.6× (500×, unit 15500);
     - 29.1× (1000×, unit 31000).
   - Against the E_deg3 ramp twins: 11.0× (200×), 16.1× (500×), 24.1× (1000×).
   - The first one-step step alone is 5.1e-2 at 1000× (E-form ramp at unit 1000: 4.9e-4, about 100× less).
   - **Not consistent with the 1-D mirror** (one-step start 6.34 / 6.34 / 5.32 / 3.98× the exact-history start). The 3-D penalty is at least 2–5× larger than the 1-D figure, and it grows with M. The 1-D mirror under-predicts the 3-D hot bump.
   - The withdrawal of the one-step start (ruling 30) is confirmed in 3-D.
3. **Hot bump 2000× / 3000×: neither completes in the W-form at its nominal Δt.**
   - Both survive the one-step start step (errors 0.108 and 0.163). Both then fail the first two-step step:
     - 2000×: GMRES stagnation at correction 10;
     - 3000×: backtracking failed at correction 2.
   - Each halves once and completes at 1000× / 1500×. Status `ok_halved`; under the production build's rule a halved ceiling cell is NOT complete.
   - The locked E-form completes 2000× (8.583e-5) and fails 3000× (step 3, cap_hit).
   - So in this reference the W-form did not reach the locked E's 2000×. The failure is start-coupled:
     - the first two-step step after a 5–16 % start error;
     - and, at 1000×, even after an exact start (oracle cell).
   - Whether the production form (two half-steps / ramp K = 4, functional corrections with Newton fallback) clears it is the question for job 26101337. **Watch the first two-step step and `n_switch` there.**
   - The strong heater 3000× is the same: the one-step start step fails (no convergence in 10 corrections) and the run halves to 1500×, bit-identical to the 1500× cell. Also not complete. The E-form 3000× fails at step 2.
4. **nohess (strong heater 2600×, one change vs `ext`):**
   - End error 4.8789e-4 vs 4.8821e-4 (−0.07 %; equal to 2 digits).
   - Regular steps: same corrections (2), Krylov 41.7 vs 41.3 per step, J·v 86 vs 127, H 0 vs 41, wall 26.9 vs 39.0 s per step (−31 %).
   - The start gets dearer: corrections 6 + 5 vs 4 + 4, solves 102 + 116 vs 67 + 87.
   - Net cell: f 23 vs 20; march wall 209.5 vs 249.8 s (−16 %); entry wall 358.5 vs 404.7 s.
   - Verdict: in this full-Newton loop the Hessian term buys nothing in accuracy and costs about 31 % of the regular-step wall. It helps only Newton convergence in the start. This agrees with the 1-D ablation (error identical). In the production loop the Hessian enters only the start and the Newton fallback, so its weight there is for the production ablation to measure.

L003: identity exact, determinism checks pass, and every number coheres with one independent diagnostic (§4). **No contradiction, no STOP.**

## 1. Strong heater 128³ (H1_128): per cell

Twin = locked E-form production cell (`OURS|H1_128|x…|…+e36`, job 25751400; ramp start, L at u_n). The comparison is **cross-formulation**.

| cell | status | end error (unit) | E-form twin (unit) | W/E | corr/step | solves/step (r + c) | V/solve | Krylov/step | f (n_J, n_H) | march wall s (E twin) | entry wall s (E twin) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| x450 base | ok, 20 steps | 6.868e-5 (8550)* | 6.797e-5 (8550); 7.070e-5 (9000) | 1.010 | 1.00 | 9.3 + 9.3 | 8.75 | 6.3 | 45 (504, 153) vs 99 | 156.9 (89.0) | 323.0 (141.0) |
| x1000 ext | ok, 13 | 1.8637e-4 (13000) | 1.8202e-4 | 1.024 | 2.09 | 22.5 + 22.5 | 9.30 | 18.5 | 43 (805, 254) vs 96 | 246.8 (127.9) | 409.5 (186.5) |
| x1500 ext | ok, 9 | 2.9078e-4 (13500) | 2.7979e-4 | 1.039 | 2.00 | 27 + 27 | 10.04 | 23 | 32 (782, 250) vs 66 | 242.6 (134.7) | 398.4 (198.9) |
| x2600 ext | ok, 5 | 4.8821e-4 (13000) | 4.4910e-4 | 1.087 | 2.00 | 45.3 + 45.3 | 9.71 | 41.3 | 20 (821, 267) vs 68 | 249.8 (218.8) | 404.7 (317.3) |
| x2600 ext+nohess | ok, 5 | 4.8789e-4 (13000) | — (ablation) | 1.086 | 2.00 | 45.7 + 45.7 | 9.72 | 41.7 | 23 (681, 0) | 209.5 | 358.5 |
| x2600 ext+tcyc4 | ok, 5 | 4.8821e-4 (13000) | — (ablation) | 1.087 | 2.00 | 45 + 45 | 4.67 | 41 | 20 (815, 265) | 192.3 | 346.4 |
| x2600 n3 | ok, 3 (smoke) | — (unit 7800 has no reference) | — | — | 2.00 | 46 + 46 | 9.72 | 42 | 14 (569, 185) | 172.4 | 329.7 |
| x3000 ext | **ok_halved: NOT complete at 3000×** | 2.7145e-4 (12000), run at 1500× | E-form fails step 2 (cap_hit) | — | 2.00 | 27 + 27 | 10.06 | 23 | 29 (710, 227) | 220.2 | 527.4 |

\* x450: the window-end step has c = 8999.999999999 after the 9-digit rounding. `ref_path` needs |c − round(c)| ≤ 1e-9, so its error is None and `final_err` says "not reached". This is a runner bookkeeping defect, not a failed cell. **The v2 runner keeps the same rounding** (x4_re31_v2.py:430), so production cells can lose a window-end error the same way. A tolerance of ~1e-6 in `ref_path` would fix it. That is a code item for the Opus code lane, not done here.

Start (one-step at full Δt, tight) plus the tight first two-step step:
- corrections 3 + 3 (450×, 1000×), 4 + 4 (1500×, 2600×), 6 + 5 (2600× nohess);
- the 3000× start step failed after 10 corrections.

Order between rungs (common checkpoints; p = log(e₂/e₁) / log(M₂/M₁)):

| rungs @ unit | W p | E p |
|---|---|---|
| 450 → 1500 @ 4500 | 0.949 | 0.858 |
| 1000 → 1500 @ 3000 | 1.012 | 0.798 |
| 1000 → 1500 @ 6000 | 1.023 | 0.946 |
| 1000 → 1500 @ 9000 | 1.062 | 1.021 |
| 1000 → 1500 @ 12000 | 1.056 | 1.020 |
| 1000 → 2600 @ 13000 | 1.008 | 0.945 |

The W orders are closer to exactly 1 than the E orders at early checkpoints. That is because the E ramp start error is smaller and differently M-dependent, not because of a different asymptotic order.

## 2. Hot bump 64³ (HOT_64): per cell

Twins: E_deg3 ramp (`+e36+edeg3`, job 26002023) at 200 / 500 / 1000×; locked E at 2000 / 3000× (job 25751400); E-form exact-history start (`+e36+oracle`, job 25792949) for the start-penalty column. All cross-formulation.

| cell | status | first-step error (unit) | end error (unit) | E_deg3 / locked twin | E-form oracle | W ÷ E oracle | corr/step | solves/step (r + c) | V/solve | Krylov/step | f (n_J, n_H) vs twin f | march wall s (twin) | entry wall s (twin) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x200 n4 (smoke) | ok, 4 steps | 7.85e-3 (200) | 1.3590e-3 (800) | 1.2397e-4 (E_deg3) | 1.0972e-4 | 12.4 | 2.00 | 13 + 13 | 10.10 | 9 | 19 (403, 128) vs 131 (30-step cell) | 26.0 | 151.3 |
| x500 base | ok, 31 | 2.30e-2 (500) | 5.4413e-4 (15500) | 3.3749e-5 (E_deg3) | 2.9214e-5 | 18.6 | 1.21 | 7.6 + 7.6 | 9.08 | 4.4 | 78 (921, 281) vs 136 | 61.4 (12.8) | 192.6 (41.2) |
| x1000 base | ok, 31 | 5.08e-2 (1000) | 1.2947e-3 (31000) | 5.3671e-5 (E_deg3) | 4.4523e-5 | 29.1 | 1.31 | 9.0 + 9.0 | 9.71 | 5.7 | 82 (1399, 439) vs 140 | 95.2 (13.7) | 222.3 (45.3) |
| x1000 base+oracle | **ok_halved**: 1000→2000 failed (GMRES stagnation, correction 2); run at 500× from the exact unit-1000 state | 1.28e-5 (1500, the one-step restart) | 1.2071e-6 (31000) | not a twin of anything (see §0.2) | — | — | 1.00 | 6.1 + 6.1 | 8.34 | 3.1 | 125 (740, 205) | 49.3 | 190.4 |
| x2000 base | **ok_halved: NOT complete at 2000×**; step 2 failed (GMRES stagnation, correction 10); run at 1000× from unit 2000 | 1.082e-1 (2000) | 3.2407e-3 (62000) | locked E **ok**, 8.583e-5 | 6.263e-5 | — | 1.09 | 6.6 + 6.6 | 8.85 | 3.5 | 141 (1254, 371) vs 163 | 86.3 (38.8) | 330.7 (85.3) |
| x2000 base+tcyc4 | ok_halved (step 2: no convergence in 10 corrections) | 1.082e-1 | 3.2407e-3 (62000) | — (ablation) | — | — | 1.09 | 6.6 + 6.6 | 5.93 | 3.5 | 145 (1417, 424) | 56.8 | 233.9 |
| x3000 base | **ok_halved: NOT complete at 3000×**; step 2 failed (backtracking, correction 2); run at 1500× from unit 3000 | 1.629e-1 (3000) | 5.1169e-3 (93000) | locked E **fails** step 3 (cap_hit) | E-form oracle fails step 3; oracle+conv ok 7.42e-5 | — | 1.09 | 6.6 + 6.6 | 9.23 | 3.5 | 142 (1345, 401) | 94.5 | 238.9 |

Notes:
- **The error is start-dominated in both formulations.** The W error decays like a damped start perturbation: 1000× falls 5.35× from unit 6000 to unit 31000. The E_deg3 error falls 5.16× over the same span. Late W e_est is 1e-11 to 1e-12 per step, against a global error of 1e-3. So the end errors here mostly measure the start.
- The first one-step step error is first order in Δt, saturating: pairwise p = 1.17 / 1.15 / 1.09 / 1.00 over 200 → 500 → 1000 → 2000 → 3000. This is coherent with one step of the one-step member across the unresolved initial transient. The E-form's HEM-S (also one step at full Δt) did not converge at all (HOTBUMP_EDEG3 §1b). The W one-step start converges, at a 2–16 % error.
- W order 500 → 1000 at unit 6000 is 2.25 (E_deg3 1.62). It reflects how the start error scales with M, not the scheme's order.
- The regular-step counts above include the heavy steps just after the start (e.g. 1000× step 2: 6 corrections, 47 Krylov vectors). Late regular steps take 1 correction, 3 Krylov vectors, 6 + 6 solves, about 0.8 s.
- Cost vs twin: the W march wall is 4.8× (500×) to 7.0× (1000×) the E_deg3 twin, and the W f count is lower (78–82 vs 136–140). The difference is J·v and H work (n_J 921–1399; n_H 281–439) and unpreconditioned outer GMRES in full Newton. **Not a production cost:** the production loop takes functional corrections (1-D: 1.7–2.9× fewer solves than this loop).

## 3. Q1a 128³ (Q1a_128 x300 base)

| cell | status | end error (2700) | E-form twin (`+e36+lin`, 25751400) | W/E | corr/step | solves/step (r + c) | V/solve | Krylov/step | f (n_J, n_H) vs twin | march wall s (twin) | entry wall s (twin) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| x300 base | ok, 9 steps | 3.4459e-4 | 3.3431e-4 | 1.031 | 2.00 | 34.7 + 34.7 | 10.12 | 30.7 | 32 (1034, 334) vs 71 | 318.9 (80.8) | 467.6 (133.0) |

- W/E per unit: 2.29 (300), 1.32, 1.16, 1.09, 1.08, 1.06, 1.04, 1.04, 1.03 (2700). It is the same decaying start excess as on the strong heater.

## 4. L003 consistency checks: no contradiction, no STOP

- **Identity.** SMOKE TGVm_64 10× n47 (job 26018473) reads 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09 at units 10 / 20 / 30. Exact.
- **Determinism.**
  - H1 3000× (halved to 1500×) reproduces the 1500× cell to every printed digit: 8.1355e-5 at 1500, …, 2.7145e-4 at 12000. Same corrections, same Krylov counts.
  - H1 2600× `ext` and `n3` agree step for step: same counts and same walls ±0.1 s.
  - `+tcyc4` changes only the tangent solves. End errors equal `ext` to 10 digits (H1 2600×), and equal per step on HOT 2000×.
- **Strong heater: the W/E ratio decays from the start excess to ~1.** This is coherent with E's own start sensitivity:
  - E oracle vs ramp differ by 0.3 % at 450× and 0.5 % at 1000× (end error);
  - W's one-step start adds 1–9 %, growing with M;
  - so W and E agree to the start transient. That is the independent diagnostic behind answer (1).
- **Hot bump: start-dominated in both formulations** (same decay rate, §2). So the W÷E-oracle ratio measures the start penalty plus any W/E scheme difference. On the heater the W/E scheme difference is ≤ 1–4 % after the transient. No matched-start W/E pair exists on the hot bump, so the 12–29× is stated as cross-formulation and is not a pure start-penalty number.
- **The oracle cell's 1.2e-6 is not a contradiction with E's 2.9e-5 / 4.5e-5.**
  - The W cell is exact through unit 1000. E's oracle cells are exact only through 500 / 1000 and then take one or more full steps through the steep early transient: E 500× has 4.5e-4 at unit 1000, from one step 500 → 1000.
  - The W restart's single step 1000 → 1500 contributes 1.3e-5.
  - Different trajectories, so not comparable. Flagged, not used.
- **1-D mirror vs 3-D penalty** (4–6× vs ≥ 12–29×): two different problems, not a contradiction among these numbers. It is a model-fidelity finding: the 1-D hot spot under-predicts the 3-D start sensitivity.
- **Reference bar.** The smallest judged error is 6.8e-5 on H1 (heater R_t ≥ 34 per GRIDCHECK §2) and 1.2e-4 on the hot bump (bar ≤ 6e-10). Nothing here is reference-limited.

## 5. What this does and does not settle

- **Settled (reference level):**
  - the strong heater's order 1 survives the change of formulation;
  - the one-step start is unusable on the 3-D hot bump (penalty 12–29× cross-formulation, rising with M);
  - Hessian-free tangents cost nothing in accuracy on the heater;
  - V-cycles per converged solve are flat at 8.3–10.1 across M on both grids. Multigrid solvability holds in the W-form.
- **Not settled:**
  - the production cost (functional corrections);
  - the production start (two half-steps / ramp K = 4);
  - whether the W-form reaches 2000× on the hot bump: the first two-step step failed here at 2000× and 3000×, and at 1000× from exact history.

  All three wait on 26097951 / 26101337.
- **Flag for those jobs:** the first two-step step on the hot bump is the robustness point. Here it failed in full Newton with **unpreconditioned** outer GMRES (stagnation) and in backtracking. Read its correction mode (functional vs Newton), `n_switch` and ρ first.
- **Runner defect (shared by v2):** the c-rounding vs the 1e-9 `ref_path` tolerance drops some window-end errors (H1 450× here). Assign to the Opus code lane before the production entries are scored.

Nothing was launched, cancelled or edited except this report and one LOG line.
