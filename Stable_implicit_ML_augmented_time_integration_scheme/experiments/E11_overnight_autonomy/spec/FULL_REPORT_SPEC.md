# Spec: full detailed report of every test (user request, 2026-10-07)

## User's words (binding)

"I want a full detailed report of every test that was run. The report should be as follows: 1. Task name, 2. task explanation in plain english 3. Goal of the task; scheme it was done on (full equations/formulas and steps), at what dt, results. If the results compare with other scheme (rk3, heat implicit rk3), it should say at what dt these were run as well."

## Output

- File: `experiments/E11_overnight_autonomy/report/FULL_REPORT.md`, plain Markdown.
- Unicode math is allowed. Every LaTeX-free formula must render in plain text.

## Scope

Every test run since the implicit-slope work began, in chronological order. Source folders, all under `experiments/`:
- E7b_implicit_slope_no_top_rung
- E8_implicit_slope_first_march
- E8b_order_diagnosis
- E9_sound_in_L (parts A, A2/diag, B, C, E, F, G, H, D pilot)
- E10_step_reuse (matrix, A+B, levers 1, 3, 3T, 6, Taylor–Green 6c check, rerun)
- E11_overnight_autonomy (Track S, Track D)
- E8 D2 (chord refresh) and the E8 deciding runs

Read each folder's spec/, report/ and results/ tables. Use the scratchpad facts file if present:
`C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\4170e779-e36e-4155-92a6-68474833f330\scratchpad\items23_facts.md`

The coordinator's decision log, `experiments/E11_overnight_autonomy/LOG.md`, lists the overnight items.

Tests still running when you write: write the entry with "RESULTS PENDING (job ID)". The coordinator fills those in later.

## Per-test format (exactly this order)

1. **Task name**: plain English, never a code or case ID. Example: "Strong heater at 90 times the RK3 step", not "H2_128 x90".
2. **What it is**: 2–4 short sentences of plain English.
3. **Goal**: one or two sentences.
4. **Scheme**:
   - first a plain-English description;
   - then the full equations and the solver steps, numbered: predictor, residual, chord matrix, preconditioner, Krylov, stop rule;
   - state which variant: the new scheme, the earlier scheme, a reuse variant, or a lever arm;
   - give every setting that differs from the reference definitions in the "Definitions" section below.
5. **Test problem**: the case in plain English with its formula. Give the PDE, initial state, grid, κ law and parameters. Example: "weak heater: … κ = κ₀T³ with κ₀ = …".
6. **Δt**: as a multiple M of h_RK3 AND in absolute units if available. Give the end time and number of steps.
7. **Comparison methods**: for every comparison (RK3, RK3 + split implicit heat, the earlier scheme, a reference), give its Δt, end time and how it was run.
8. **How it was measured**: give the error norm, the reference used (e.g. "accumulated RK3 march at h_RK3"; "one-step error from the same state"; "Richardson"), the cost unit and the stop clause.
9. **Results**: full tables. Never pooled-only; aggregates only as a footnote after the full table. Every error table states its reference.
   - Costs are per ONE step, broken down by element (FD products, CG/preconditioner, orthogonalisation, residuals, L applications).
   - Say whether a cost is WALL or COUNTED (counted = n_f + 0.055 n_L + 0.012 n_Lk). RK3 = 3M t_f per new-scheme step.
   - Report the convergence status: which stop clause fired, final ‖G‖/‖G0‖, and capped/stalled counts.
10. **Verdict**: 1–3 sentences. Include caveats, e.g. "steps were unconverged, so this is not a scheme result".

## Definitions section (write once, at the top)

**Split.** f(u) = Lu + N(u). L = the exact heat-conduction Jacobian (κ = κ₀T³). x = ΔtL. E = (1 − γx)⁵, with γ = 0.2780538411364523.

**New scheme (implicit slope).**

E u_{n+1} − Δt E W_{n+1} N(u_{n+1}) − Δt² E W_d Ṅ(u_{n+1}) = P u_n + Δt E W_n N_n + Δt E W_{n−1} N_{n−1}

- Ṅ = (J − L) f, computed by FD with ε = 1e-7(1 + ‖u‖)/‖f‖.
- Option-B weights: values at x = 0 are 29/48, 5/12, −1/48, −1/8. Joint residual orders [5,3,3,2]; P − E eˣ = O(x⁶); W_d < 0 on x < 0.
- No top rung.
- Predictor: the exact-L SBDF2 predictor at τ_P = 1e-3. The converged answer is independent of it.
- Chord matrix A frozen at u_n, applied with two FD products.
- Preconditioner M = (I − γΔtL_κ)⁵, with 5 Jacobi-CG at τ_CG = 1e-3.
- FGMRES(10), τ_in = 1e-3.
- S0 stop: ‖G‖ ≤ max(1e-6‖G0‖, 10·floor). Caps: 10 passes, 100 inner iterations.

**Earlier scheme.** The slope and top rung are evaluated at the predictor u^P, with the constant 7/1440. Exact-L predictor; τ_P = 1e-6 in the fair version.

**RK3 reference.** SSP-RK3 at h_RK3, the stable explicit step for that case.
- Say what limits h_RK3 for each case (heat or acoustic).
- Give the acoustic CFL as M × 0.8999 where it applies.

**RK3 + split implicit heat (baseline).** Give how it was run and at what Δt (e.g. about 340 h_RK3 on the weak heater).

**Scalar quantities.** z_L, z_N, y, E₄ grid-scale energy, the floored momentum norm.

## Binding style rules

- Plain English; short sentences; formulas and numbers.
- NEVER use case IDs (H2_128, B2_64, TGV128 …) or arm codes alone. If an arm code is needed for traceability, put it in brackets after the plain name.
- Never write "today's scheme" or "yesterday's scheme". Use "new scheme (implicit slope)" and "earlier scheme (slope at predictor)".
- Use they/them for the user if needed.
- Do not soften failures. Put the 10·floor defect, the unconverged steps and the incidents (CRLF, the deleted smoke file, the float32 crash, the memory-pressure kills) in the entries where they occurred.
- Consistency check before writing any verdict: numbers must agree across reports. Known reconciliations:
  - wall vs counted cost (E8 strong90: 252 counted vs 293 wall over 50 steps, 275 wall over steps 1–10);
  - the 4-cell wave growth of 1.44 comes from unconverged steps.

  If you find a contradiction you cannot reconcile, list it in a final section "Unreconciled numbers". Do not hide it.

## End of report

- A one-page index table: task, case, Δt, scheme, verdict.
- A "Rulings needed" list:
  - the stop rule;
  - the frozen-weight residual order;
  - queue hold permission.

## Rules

Read-only on all experiment folders except writing this one report file. No ORCD access needed. Delete nothing; no commits.
