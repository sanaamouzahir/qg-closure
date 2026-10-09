# E7 — step-2 blow-up diagnosis (user go: 2026-10-05)

Context: newest-version marches (bounded weights, heat-implicit SBDF2 predictor) blew up on the
heater at steps 4-6 in every configuration, step-2 error 6x worse, while the earlier explicit-AB2
predictor run through the earlier code took 10 finite steps on the same cell. Suspects:
 (1) stopping rule: e_est = ||dt^5 (EW_4) Nhat^(4)|| is ~900x looser with the SBDF2 u^P -> passes stop under-solved;
 (2) history carry-over of Nbar_{n-1}: RULED OUT by code (e6b_scheme.py:306-308);
 (3) kappa' part (L - L_kappa) explicit in the SBDF2 predictor (first NaN at heater-core edge, cell [60,61,61]).

The control and tight-tolerance runs test the step-to-step update and the stopping rule, which the
next scheme (slope at the converged u_{n+1}, no top rung) inherits unchanged. Run them NOW.

## Cell (all runs)
Weak-heater blast at 128^3, dt = 20 x dt_RK3, 10 steps, heat-only preconditioner
M_heat = (1 - gamma dt L_kappa)^5 (five energy-row Jacobi-CG solves, tau_CG 1e-3), bounded weights,
chord iteration with FGMRES(10), tau_in 1e-2, <=100 inner its, <=10 outer passes, same reference
solution as before.

## Runs
 C  (control)  explicit AB2 predictor u^P = u_n + dt(3/2 f_n - 1/2 f_{n-1}), run THROUGH THE NEW (E6b) CODE,
               E6 stopping rule (e_est). Must reproduce the earlier code's 10 finite steps and its per-step
               errors (compare to E6 results for the same cell; report the match step by step).
 T  (tight)    SBDF2 heat-implicit predictor with L_kappa (the configuration that blew up), stopping rule
               replaced by fixed ||G|| <= 1e-8 ||G0||, outer-pass cap raised so the rule can be met
               (record if the cap binds).
 X  (exact-L predictor, suspect 3)  SBDF2 predictor solved with the exact heat Jacobian L instead of L_kappa,
               otherwise identical to the blown-up configuration (e_est rule). Lower priority than C and T.

## Step logging (user requirement, every step, with emphasis on steps 1-2)
Per step and per outer pass: ||G|| / ||G0||, e_est, inner its, CG its; for u^P AND each u^k:
min rho, min p, min T and their cell indices; first non-finite cell (index + which field + which
stage: u^P, f(u^P), residual, Krylov); per-step error vs reference (same norm as earlier tables);
||u^P - u_ref|| / ||u_ref||. Write per-step JSON + a markdown table.

## Rules
Detached on ORCD (Slurm chain + survives agent death), via the WSL socket orcdw only, probe once,
never retry logins (if stale: tell the coordinator, user runs `ssh -O exit orcdw; ssh orcdw`).
Never init JAX on the login node. Never delete data. No commits. Atomic LF deploys with sha check.
E6b J9 pause (results/PAUSE_J10) stays in place — do not resume that queue.
Log any bug found in docs/INCIDENT_LOG.md style entry in this folder's report.
Report: plain English, formulas, no case IDs alone.
