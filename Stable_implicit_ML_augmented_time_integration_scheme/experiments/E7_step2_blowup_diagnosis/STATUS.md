# E7 step-2 blow-up diagnosis: status (2026-10-05, designated agent)

## Submitted (ORCD, mit_normal_gpu, one L40S each, detached, self-resubmitting chains)

| Slurm job | chain name | run | plain English |
|---|---|---|---|
| 24987033 | e7_C  | control | explicit AB2 predictor u^P = u_n + dt(3/2 f_n - 1/2 f_{n-1}), old top-rung weight (EW_4)(dt L)/E, E6 stop rule min(0.1 e_est, 0.1 norm(G0)), exact heat-Jacobian L, heat-only preconditioner, through the new (E6b) code |
| 24987034 | e7_T  | tight | the blown-up configuration (SBDF2 heat-implicit predictor with L_kappa, constant top-rung weight 7/1440, L exact, heat-only preconditioner) with the stop rule replaced by norm(G) <= 1e-8 norm(G0), outer cap 50 (cap binding is recorded per step) |
| 24987035 | e7_C0 | control, exact earlier configuration | as the control but with the earlier code's preconditioner M_heat x M_flow -- this is exactly the configuration of the stored earlier-code run (E6 T1, heater 128^3, 20x), so it is the strict step-by-step reproduction test |
| 24987036 | e7_X  | exact-L predictor | as the blown-up configuration (e_est stop rule) but the SBDF2 predictor solves ((3/2) I - dt L) u^P = 2u_n - u_{n-1}/2 + dt(2 Nbar_n - Nbar_{n-1}) with the exact heat Jacobian L = J_G(u_n) (Nbar = f - L u with the same L) |

Cell: heater state Q1a (t ~ 0.6) at 128^3, dt = 20 dt_RK3, 10 steps, tau_in 1e-2, inner cap 100, tau_CG 1e-3, RK3 reference
at dt_RK3 from the same state (same norm and reference as the E6/E6b tables).

Smoke (job 24986578, 64^3, 2 steps, all four runs, results/smoke): all four completed, status ok; exact-L predictor GMRES
converged (15-16 its), its five-field residual re-checked independently at 7-9e-9.

## UPDATE 2026-10-06 00:15 UTC: all four runs finished (queue empty; successors cancelled)
Coordinator adjustments 1-3 handled WITHOUT a rerun: every requested quantity was already in the stored records
(per-pass norm(G) = G_norms, absolute norm(G0) = G_norms[0], norm(u^P - u_{n+1}) = dist_uP, delta_norms).
New pure-python script code/e7_posthoc.py -> report/E7_posthoc.md/.json on ORCD (settings table, per-step predictor
gap and absolute G0 with reference columns, tight-run stall test/floor/alternative target).
- C0 vs earlier run: all settings identical (pred AB2, bounded rational top-rung weight (EW_4)(x)/E(x) = w4 'poly',
  same weight-table sha, stop rule, eta, tau_in, tau_CG, caps, eps, M_heat x M_flow). Digit-for-digit (4 digits on step
  error, predictor gap, norm(G0), passes) through step 6; differs from step 7 on. The earlier code's own repeat of the
  same cell (E6 T3) also differs from E6 T1 from step 8 on (run-to-run GPU non-determinism once e_est grows); C0's drift
  at steps 9-10 (4x / 4.7x) is larger than that repeat's (1.4x / 2x).
- C (heat-only) agrees with the earlier run to within the stopping tolerance through step 8; smaller errors at 9-10.
- T: steps 1-3 converge to ~1e-10..1e-11 relative with no stall, and the step errors equal the loosely-solved blown-up
  run to 4 digits. Step 4: the chord iteration stalls at norm(G) ~ 0.48 norm(G0) (floor 2.7e-2 abs = 0.18 norm(G0),
  far above round-off; cap 50 binds). Step 5: non-finite in f(u^P), cell [60,61,61], field 0, as before.
- X: 10 finite steps, step errors 3.9e-8 ... 2.2e-7; step-2 norm(G0) 4.6e-6 vs 3.2e-4 in the blown-up run.

## Expected wall time
Earlier runs of this cell took 100-240 s each (E6: 237 s; E6b blown-up run: 102 s). Expect each run to finish within
~5-30 min of starting (T is the longest: up to 50 outer passes per step). All four done ~30-60 min after the jobs start,
queue permitting. Each chain queues one successor at start (afterany) and cancels it when its run is recorded.

## How to check (from Git Bash)
    wsl ssh orcdw 'squeue -u $USER -o "%i %j %T %M"'
    wsl ssh orcdw 'cat ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E7_step2_blowup_diagnosis/logs/progress.log'
Stop everything: `touch .../E7_step2_blowup_diagnosis/results/STOP`.

## Where results land (ORCD, under ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E7_step2_blowup_diagnosis/)
- results/entries/E7<run>__Q1a_128__x20__<cfg>__n10.json -- full run record (results -> /orcd/pool/005/sanaamz/E7/results)
- results/steps/<entry>/step_NN.json -- per-step JSON, written as each step ends (survives a killed job)
- report/E7_per_step.md (+ .json) -- per-step and per-outer-pass tables: norm(G)/norm(G0), e_est, threshold, FGMRES
  and CG iterations, min rho/p/T with cells for u^P and every u^k, first non-finite (field, cell, stage: u^P, f(u^P),
  residual G(u^k), Krylov A v / M^-1 v with pass and call number), step error and the reference run's step error side by
  side (controls vs the stored earlier-code run E6 T1; T and X vs the stored blown-up run E6b J9a heat-only),
  norm(u^P - u_ref)/norm(u_ref). Regenerated after every run.
- logs/slurm/e7_<run>.<job>.log, logs/slurm/workers/*.log

## Build notes / deviations (incident-log style)
1. The stored earlier-code run of this cell (E6 T1|Q1a_128|x20, 10 finite steps, step errors 2.2e-8 ... 9.1e-7) used
   M = M_heat x M_flow, not heat-only. The spec's control (heat-only M) therefore cannot be a bit-for-bit reproduction of
   it. Action: added run C0 = the exact E6 configuration through the new code (the strict reproduction test), and kept
   C = the spec's heat-only control. No code change was needed for either control: pred='ab2', w4='poly' is the
   unchanged E6 code path inside e6b_scheme (now e7_scheme).
2. Smoke observation (64^3, not a verdict): the controls' 64^3 step errors (2.5e-7, 3.7e-7) are the same with heat-only
   and heat x flow M to 4 digits, i.e. the preconditioner does not change the accepted step under the e_est rule there.
3. Non-finite detection inside the Krylov solve is record-only (does not change the stop/break decisions), so the
   control's control flow is identical to E6b/E6.
4. The "blown-up configuration" for T and X was taken as E6b J9 config (a), heat-only twin (SBDF2 + constant top-rung
   weight, L exact) -- the run whose first NaN was at cell [60, 61, 61] at step 5.
5. Local CPU smoke was not possible (no JAX/JAX-Fluids or states on the laptop); local checks = compile + pure-python
   plan/driver/report; GPU smoke at 64^3 on ORCD instead.
No commits. E6b queue untouched (results/PAUSE_J10 still in place). Code: code/ (PROVENANCE.txt has the source shas).

## UPDATE 2026-10-06 00:40 UTC: tasks A, B, C (coordinator, 2026-10-05)
- A (no GPU, done): code/e7_cost.py -> report/E7_predictor_cost.md (+ .json), from the stored records of the exact-L run
  and of the blown-up L_kappa run (no rerun). Solve cost is an estimate: predictor-phase timer minus separately timed
  unit costs (formula in the file header).
- B: job 24989674 (chain e7_B50, successor 24989691 queued afterany, cancelled automatically when done) -- 50-step march,
  exact-L SBDF2 predictor, tau_P 1e-6 (as the 10-step run), constant top-rung weight 7/1440, e_est rule, heat-only M,
  heater Q1a 128^3, 20x. Reference: RK3 at dt_RK3 generated in the same job from the same state out to step 50 (plus
  its h/2 march for the reference's own error), the same procedure as every earlier march. ETA ~15 min after start.
  Entry results/entries/E7B50__Q1a_128__x20__prec-heat_pred-sbdf2_exact__n50.json; per-step files under results/steps/.
- C: job 24989881 (chain e7_Z): z_N = dt (J - L) and z_L = dt L at the saved states of Taylor-Green (TGVr), shocked
  blast (B2), weak heater (Q1a) and strong heater (H1 = E2's stiffest heater output), 64^3 and 128^3, dt = 20x, 30x.
  60-step Arnoldi per operator (FD products, plus the AD stable-tangent route as a cross-check), power iteration, shift
  check on the extreme imaginary part. ETA ~30-60 min after start. Report: report/E7_spectra.md (+ .json), with the
  earlier measured spectra of the same states side by side. Smoke (job 24989675, strong heater 64^3, 20 Arnoldi steps):
  ok; it exposed a field-name bug in the shift-check readout (E2 power_iteration returns lambda_re/lambda_im, not a
  'lambda' dict) -> fixed before the production chain (worker + zreport redeployed, sha-checked).

## UPDATE 2026-10-06 01:00 UTC: B and C finished (queue empty)
- B: 50/50 finite steps, all converged (e_est rule), 1-2 outer passes, 3-6 FGMRES its per pass; step error 3.9e-8 (step 1)
  rising to 2-3.3e-7 and flat from step ~20 (max 3.32e-7 at step 50); predictor gap norm(u^P - u_{n+1}) 2.5-3.9e-7 flat;
  norm(G0) 1.0-2.2e-5 flat; ~27-36 t_f per step. Steps 3-10 differ from the 10-step exact-L run (same configuration,
  same code) by up to 1.7x -> run-to-run (GPU) variability of the per-step error is ~2x; steps 1-2 identical.
- C: report/E7_spectra.md. FD and AD routes agree to 3 digits except Taylor-Green 64^3 (FD Arnoldi 2.19 vs AD 3.55 at
  20x; plain power iteration on the FD operator not converged near a positive real value) -> TGV 64 extremes unresolved.
