# E3 — step-size resolution (accuracy-limited step vs stability-limited step)

Sanaa approved 2026-09-26 ("yes to all 5; any follow-up study goes in its own folder").
Folder: experiments/E3_step_size_resolution/{spec, code, setup, runs/<case>/<ladder_run>/{setup,output,tables,logs}, results, plots/{png,pdf,json}, report}.
ORCD mirror: ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E3_step_size_resolution/.

## Question
The explicit RK3 step is heat-limited (∝ dx²). How large may a step be before the TIME error exceeds the SPATIAL error? The ratio h_acc / h_stab(RK3) is the gain an implicit/IMEX scheme can buy; combined with E2 per-step costs it gives cost per unit simulated time.

## Cases (64³, each case's own set-up, numerics, limiters UNCHANGED; only the time-step control changes)
Core (confirmed physically stiff at 128³):
- Q1  blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3 (heater)
- K1  blast_g1.667_kappa0.216T1_mu1e-6_T01e-3
- G125 blast_g1.25_kappa0.216T3_mu1e-6_T01e-3
Contrast (different physics / binding limit):
- S   blast_g1.667_kappa0_mu1e-6_T01e-3 (no conduction: acoustic limit binds; control)
- K0  blast_g1.667_kappa0.216const_mu1e-6_T01e-3 (linear diffusion)
- C3v blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3 (viscous stiffness)
- P1  hotspots3_..._kappa4.5e-7T3_mu2.1e-7 N64 (smooth thermal wave, no shock)
- T1  E1/E2 HIT state (turbulence; E2 continuity) — horizon: a short window is fine (state it)
- every P3_physics_variety case that passes its grid test (added when ready; see P3 spec)

## 1. Time-convergence ladder
Fixed step (verify first whether JAX-Fluids 819edcd supports a fixed dt in the numerical setup; if not, a wrapper-side loop calling JAX-Fluids' own stepper with prescribed dt — never modify JAX-Fluids). dt0 = the minimum dt of the case's adaptive 64³ run over the horizon (from its step log) so every fixed step is stable throughout; ladder dt0, dt0/2, dt0/4, reference dt0/8. Same end time and output times (0.05 cadence, or the case's own) on all rungs. Guard: abort on non-finite (hardened guard as in the P2 runs). Record limiter counts per rung (a limiter that fires differently per rung breaks the order).

## 2. Time-derivative norms
In the reference run, at every output time, record 7 consecutive states at the uniform fixed step and form FD time derivatives ∂_t^k u, k = 1..5 (7-node stencil). Independent check (L008): k = 1 compared with f(u) evaluated directly through the E1/E2 wrapper at the same state. Norms per population (below) and per field (ρ, ρu, E; also T).

## 3. Tolerance
Spatial error = |u_64 − R(u_128)| on the same populations, from the existing 64³/128³ runs (Q1, Q10, K1, G125, S, baseline C3_mu1e-6; P3 cases after their grid test). For cases without 128³ state "no spatial tolerance; report h_acc at tol = 1e-2, 1e-3 relative".

## 4. Populations (L001 — every number states its population)
Masks built from the REFERENCE solution at each output time and applied identically to every rung: hot core (fixed physical sphere or T > 0.5 max T — pick one, state it, justify), shock shell (band around the p-jump radius R_s, ± a fixed number of cells), ambient (the rest), full domain. P1/T1: full + hot-spot regions / full only.

## 5. Combine with stability and cost
Per case: h_heat, h_ac (formula rates from diagnostics; E2 measured/formula eigenvalue ratios as calibration where E2 has the state), observed RK3 order and error constant per population, h_acc(p) for p = 1..4 from the derivative norms (C = 1 and RK3-calibrated), gain h_acc/h_RK3, and time-resolved h_acc(t) (the collapse transient t ≈ 0.15–0.3 in G125 matters). Cost per unit time for the E2 schemes where E2 costs exist (numbers only).

## Consistency gates before any verdict (L003)
- Observed RK3 order ≈ 3 in smooth populations (report where it is not, and why — limiters, WENO weights, shock).
- The error predicted from the derivative norms for RK3 must match the measured ladder error within ×2 in smooth populations; if not, STOP and reconcile.
- Reference-vs-dt0/4 difference must be well below the tolerance it is used to test.

## Rules
ORCD only via the WSL socket (probe once; on failure stop, never retry). No JAX on the login node (sbatch; GPU -p mit_normal_gpu --gres=gpu:l40s:1, 6 h slot, 5.5 h guard; CPU -p mit_normal). At most ONE GPU job at a time for E3 (the P3 lane uses the other). Sha-checked LF deploys; payloads are .py files. Never modify JAX-Fluids or any existing run folder (read-only inputs). Never delete data. Agents do not commit (coordinator does). Plots: interpolation='gaussian', every symbol defined in the footer with values from the case JSON, PNG-only subfolders. Log every resolved error in docs/INCIDENT_LOG.md. Read ~/.claude/projects/C--Users-mouza-Downloads-qg-closure/memory/lessons.yaml and flag violations.

## Deliverables
results/{ladder.csv, norms.csv, h_acc.csv, checks.json}, plots, report/E3_report.md (numbers + the per-case table; one short verdict paragraph per case citing the consistency gates).
