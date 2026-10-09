# E10: Reusing what the step already computes — cutting the f count without changing the answer

(User spec, pasted 2026-10-06, verbatim below the coordinator notes. User: launch together with the fair-comparison control.)

## Coordinator notes (added; the user's text wins where they differ, and every point below is listed as a deviation or note in the report)

1. **The slope is FD (c = 1e-7).** E8b showed that the exact slope gives identical errors at the working multiples. State "slope = FD" in every report.
2. **Measured |z_N| values.** These come from the E8 gate Arnoldi: max|eigenvalue of h_RK3(J − L)| per RK3 step.
   - Weak heater 128³: 0.0058 (0.12 at 20×). Weak heater 64³: 0.011.
   - Strong heater 128³: 0.0009.
   - Taylor–Green 64³: 0.107 (FD) or 0.178 (AD), i.e. 0.21–0.36 at M = 2.
   - Blast 64³: 0.36 at M = 1.

   The spec's ρ_lag inputs (0.4–1.1 on the heaters, 2.7 on Taylor–Green at M = 2) are larger than measured. Also, the lagged term carries z_L: in the scalar model it is W_d(z_L)·z_N·(z_L + z_N), and z_L ≈ −22 at 20× on the heaters. Report ρ_lag predicted BOTH ways (the spec's formula, and |W_d(z_L) z_N (z_L + z_N)| / |a(z_L, z_N)| with the measured extremes) next to the measured contraction.
3. **The item-1 gate check as written is a tautology** (lesson L008). Recomputing A z_j for a stored z_j repeats the same deterministic FD product. Keep it, since it catches storage bugs, but ADD the check that matters: additivity of the stored relation. That is ‖A(Z y) − (A Z) y‖ / ‖(A Z) y‖, with A(Z y) evaluated fresh, for the actual y of pass 1 and for 3 random y.

   On flat-stencil states the FD products are not additive: the E8b gate measured 2.9e-3 on the weak heater and 0.12–0.15 on the blast. So projected and linear-update residuals can be off by that much there. Report it per cell. It does not threaten the converged answer (the true G is used for acceptance), but it can erase the savings on the blast.
4. **The item-2 identity check is algebraically exact by construction** once Aδ and the brackets use the same stored products. Agreement to 1e-10 verifies bookkeeping only. The informative output is the two remainders (the chord defect); log them as specified.
5. **Item 5 must use this step's L.** Ṅ = J f − L f depends on the split, and L changes every step (histories are rebuilt with this step's L). So store the FD quotient q_n = J f(u_{n+1}) (not Ṅ), and form the extrapolated slope as (2q_n − q_{n−1}) − L_{new}(2f_n − f_{n−1}). That costs L applications only, no f. Equivalently, extrapolate q and recombine.
6. **Baseline.** E8 production code, imported read-only (experiments/E8_implicit_slope_first_march/code). Variants subclass or monkeypatch ONLY the pieces named in each item; show the diff. The reference is the same as in E8: the accumulated RK3 march at h_RK3. Also log the one-step error from the same state at step 1.
7. **Rules.**
   - Folder: experiments/E10_step_reuse (code/, results/, report/).
   - ORCD only via `wsl ssh orcdw`. Probe once; never retry a failed login.
   - No JAX on the login node.
   - Deploys are sha-checked and atomic, with LF endings and PROVENANCE.
   - Submit ONE detached self-resubmitting chain; gate entries first. If any gate check fails, the chain stops before the variant matrix.
   - No commits, no pushes, delete nothing.
   - Do not touch other running jobs (the E9 Part A chain, the E8 fair-control job) or PAUSE_J10.
   - Plain-English report, no case IDs.

---

## Why

Every step of the implicit-slope scheme evaluates f about 2(m+1) + 2·Σn_k times (m passes, n_k Krylov vectors per pass): 18–30 f on the weak heater at 20×, against 3 per RK3 step. Several of those evaluations recompute things the step already has. Six reuse items are listed below. Each must satisfy one invariant: **the converged u_{n+1} does not change** (to the stopping tolerance). Anything that moves the answer is either a bug or an approximation leaking into the answer, and is reported as such.

Items 1, 2, 4, 5, 6 need nothing new in the scheme. Item 3 is tested on the heaters now and on wave-dominated cases only after E9 (sound in L).

Conventions as in E8: double precision; numbers only; failures are results; every deviation listed; nothing posted; GPU work queued detached. Baseline = the E8 configuration (implicit-slope scheme, option-B weights, no top rung, exact-L predictor at τ_P = 10⁻³, A frozen at u_n with two FD products, heat-only preconditioner, FGMRES(10) at τ_in = 10⁻³, stop at ‖G‖ ≤ max(10⁻⁶‖G⁰‖, 10×floor), caps 10 passes / 100 vectors, capped steps flagged). The slope implementation (FD or exact) is whatever is current; state it. The reference for step errors is the one used in E8.

## What is counted, every step, every variant

- f evaluations split by purpose: residual base f(u^k); residual slope f(u^k + εf^k); first solver product f(u_n + ε_v v); second solver product f(u_n + ε_w w); recycle-space refresh (item 4).
- L applications, scalar (CG) solves and their iterations, orthogonalisation vectors, wall time; passes; new Krylov vectors per pass.
- ‖u_{n+1} − u_{n+1}^{baseline}‖ / ‖u_{n+1}‖ on the same cell from the same state — **must be ≤ 10 τ_stop** (τ_stop the relative stopping level actually reached by the baseline); otherwise the variant fails regardless of its savings.
- Step error against the reference, must agree with the baseline's to within the same 10 τ_stop.

## Cells (same for every variant unless stated)

- Weak heater 128³, Δt = 20·h_RK3 and 30·h_RK3, 10 steps each; the best combination also 50 steps at 20×.
- Taylor–Green 64³, M = 2 (inside the solver cap), 10 steps.
- Shocked blast 64³, M = 1, 10 steps.
- After E9 (sound in L): Taylor–Green 64³ at M = 4, 8 for items 3 and 4.

---

## Item 1 — reuse the Krylov space across the passes of one step

**Algorithm.** A is fixed for the step. Pass 1's FGMRES produces an orthonormal basis V_{m+1}, the preconditioned vectors Z_m = [M⁻¹v_j], and the Hessenberg H̄_m with the exact relation A Z_m = V_{m+1} H̄_m. Keep V_{m+1}, Z_m, H̄_m. In pass k ≥ 2 with the new residual r = G(u^{k−1}):
1. Projection, no f: β = V_{m+1}ᵀ r; solve the small least squares min_y ‖β − H̄_m y‖; δ_proj = Z_m y; remaining residual r' = r − V_{m+1} H̄_m y.
2. Continue with GCRO: orthonormalise C = A Z_m (= V_{m+1}H̄_m) as C = QR, U = Z_m R⁻¹, so that A U = C with Cᵀ C = I; then run FGMRES on the projected operator (I − C Cᵀ) A for r' with new vectors orthogonalised against C, and assemble δ = δ_proj + δ_new + U Cᵀ(r' − A δ_new). Reference: GCRO-DR (Parks, de Sturler, Mackey, Johnson, Maiti, 2006). New vectors are appended to the kept space for the next pass.

**Correctness checks (gate, one cell: weak heater 128³, 20×, one step).**
- Recompute A z_j explicitly for 3 random columns of Z_m (costs 6 f, check only): ‖A z_j − V_{m+1} H̄_m e_j‖ / ‖A z_j‖ ≤ 10⁻¹² — the relation holds because A is frozen.
- Converged u_{n+1} against the baseline: ≤ 10 τ_stop.

**Measure.** New Krylov vectors per pass against the baseline's (5 → 18 → 54 pattern seen earlier); the fraction of ‖G(u^{k−1})‖ removed by the projection step alone; f and t_f per step.

**Expected.** Passes 2+ need a few new vectors each; saving ≈ 2·Σ_{k≥2} n_k ≈ 6–12 f per step.

---

## Item 2 — update the residual linearly between the first and the last pass

**Algorithm.** After pass k's solve, instead of evaluating G(u^{k+1}) (2 f), take the linear residual FGMRES already holds: G̃^{k+1} = G^k − A δ^k = V_{m+1}(β e₁ − H̄_m y) (formed explicitly from stored products, not the recursive estimate). Use G̃^{k+1} as the next right-hand side. Evaluate the true G only (a) at pass 0 and (b) when the linear residual meets the stopping target: then compute the true G (2 f) for acceptance; if it fails the target because of the nonlinear remainder, do one more pass starting from the true residual.

**The identity behind it (gate check).** With δ = δ^k, the exact relation is
G(u^{k+1}) = [G(u^k) − A δ] + Δt·(EW_{n+1})(x)·[N(u^{k+1}) − N(u^k) − (J_n − L)δ] + Δt²·(EW_d)(x)·[Ṅ(u^{k+1}) − Ṅ(u^k) − (J_n − L)J_n δ],
where (J_n − L)δ = Σ_j y_j (J_n z_j − L z_j) and (J_n − L)J_n δ = Σ_j y_j (J_n − L)J_n z_j use products already computed. On the gate cell compute the true G(u^{k+1}) and the right side: agreement ≤ 10⁻¹⁰ relative. Report the two bracketed remainders over ‖G^k‖: that ratio is the chord defect (how far the frozen A is from the true Jacobian) — log it in every variant from now on.

**Measure.** True residual evaluations per step (expected 2 instead of m+1); how often acceptance fails after a linear stop; f and t_f per step; converged answer vs baseline.

**Expected.** Saves 2 f per intermediate pass.

---

## Item 3 — one FD product per Krylov vector (lag the slope's Jacobian)

**Algorithm.** Replace A by A₁ v = E(x) v − Δt (EW_{n+1})(x) (J_n v − L v), dropping the term Δt² (EW_d)(x) (J_n − L) J_n v and its second product. The residual G keeps the true slope Ṅ(u^k). The chord iteration then converges with the extra factor
ρ_lag ≈ ‖A₁⁻¹ Δt²(EW_d)(J−L)J‖ ≈ (|z_N|²/8) / (1 + (29/48)|z_N|) on a flow mode with |z_N| at the step: ≈ 0.02–0.1 on the heaters at 20× (|z_N| ≈ 0.4–1.1), ≈ 0.35 on Taylor–Green at M = 2 (|z_N| ≈ 2.7), ≈ 0.15 on the blast at M = 1.

**Correctness.** Converged u_{n+1} vs the two-product baseline: ≤ 10 τ_stop (the term is lagged, not dropped from the equation).

**Measure.** Passes to convergence (expected +0–1 on the heaters, +1–3 on Taylor–Green at M = 2), ‖G^{k+1}‖/‖G^k‖ per pass at fixed τ_in against the baseline (the measured contraction, to compare with ρ_lag), Krylov vectors per pass, f per step.

**Pass criterion.** Same answer; f per step lower than the baseline's; passes ≤ baseline + 1 on the heaters.

**Where it is allowed.** Heaters and blast now; Taylor–Green at M = 2 now as a stress test; Taylor–Green at M = 4–16 only after E9. Incompatible with a strict one-pass rule (the lagged term needs a second pass); compatible with item 1, which makes the second pass cheap.

---

## Item 4 — reuse the Krylov space across steps

Two variants, both after items 1–2 are in.

**4a. GCRO-DR recycling.** At the end of step n keep the k harmonic Ritz vectors of smallest magnitude from the step's accumulated Krylov data (k ∈ {5, 10, 20}). At the start of step n+1 the matrix has changed, so refresh C = A_{n+1} U (k products, 2k f with two products, k f with item 3), orthonormalise, and start pass 1 from the projected system. Report new vectors per step against k; the recycle pays only if it saves more than its refresh.

**4b. Warm start, no f.** Start pass 1's FGMRES with the initial guess δ⁰ = (Δt_n/Δt_{n−1})·δ_{n−1} (last step's total correction) and report the initial residual reduction ‖G⁰ − Aδ⁰‖/‖G⁰‖; combine with the agent's predictor correction u^P ← u^P + δ_{n−1} and report the reduction of ‖G⁰‖ itself.

**Correctness.** Converged answer vs baseline ≤ 10 τ_stop for both.

**Measure.** New Krylov vectors per step, net f per step including refresh, t_f per step.

---

## Item 5 — extrapolated slope for the first residual only

**Algorithm.** The last pass of every step computes Ṅ(u^m) = Ṅ at u_{n+1}; store it as Ṅ_n for the next step. In pass 0 of the next step use the free linear extrapolation Ṅ⁰ ≈ 2Ṅ_n − Ṅ_{n−1} in G⁰ instead of the FD slope at u^P (saves 1 f). Every later pass uses the true slope at u^k. Error of the extrapolation: O(Δt²) in a term weighted Δt², so O(Δt⁴) in the first residual only — removed by the next pass, never in the answer as long as m ≥ 2.

**Correctness.** Converged answer vs baseline ≤ 10 τ_stop. **Not allowed with a one-pass rule** (the extrapolation error would enter the answer at O(Δt⁴) per step, one order lost).

**Measure.** ‖G⁰_extrap − G⁰_true‖/‖G⁰_true‖ on the gate cell; passes; f per step (−1).

---

## Item 6 — acceptance without the final slope (measure only; not for production yet)

**Algorithm.** Run the baseline with item 2, and in addition compute, at the accepting pass, both the true G^m (with the slope, 2 f) and the acceptance quantity that would be used without it: ‖G̃^m‖ (linear residual) + the chord-defect estimate from item 2's remainders of the previous pass. Log both per step for every march in this study.

**Report.** How often acceptance on the cheap quantity would have differed from acceptance on the true G^m, and the distribution of ‖G^m_true‖ / (cheap quantity). This decides later whether the last slope evaluation (1 f per step) can go; nothing is changed in production here.

---

## Run matrix

| variant | items | notes |
|---|---|---|
| B | baseline | E8 configuration |
| V1 | 1 | |
| V12 | 1 + 2 | |
| V125 | 1 + 2 + 5 | |
| V123 | 1 + 2 + 3 | heaters and blast now; Taylor–Green M = 2 as stress test |
| V1235 | 1 + 2 + 3 + 5 | |
| V12-4a-k | 1 + 2 + 4a with k = 5, 10, 20 | |
| V12-4b | 1 + 2 + 4b | |
| V-all | 1 + 2 + 3 + 4 (best k or 4b) + 5 | heaters now; Taylor–Green M = 4, 8 after E9 |
| P1 | one pass, τ_in = 10⁻⁵, error-based acceptance (arm S2) | the alternative to multi-pass reuse; same metrics |

Every variant on every cell of the cell list; gate checks first on the weak heater 128³ at 20×, one step.

## Report

1. Gate table: Arnoldi relation check (item 1), residual identity and chord defect (item 2), extrapolated-slope error (item 5), lag contraction measured vs predicted (item 3).
2. Per variant × cell: f per step split by purpose, L applications, CG solves, t_f per step and wall time, passes, new Krylov vectors per pass, ‖u_{n+1} − u^{baseline}_{n+1}‖/‖u‖, step error vs reference. One table.
3. The f floor reached by V-all against the arithmetic 4 + n_tot (items 1–2) and 4 + n_tot/… (with 3), and against RK3's 3M.
4. Item 6 statistics.
5. Every deviation and why.

## Don'ts

- No change to the equation, the weights, the slope's placement, the stopping rule or the tolerances between variants.
- Any variant whose converged answer differs from the baseline by more than 10 τ_stop is a failure to be reported, not tuned around.
- No positivity clipping; nothing posted; detached queueing; running jobs untouched.

---

## Addendum, 2026-10-06 (user approved: "yes")

### Step 0. Hold the queued rerun

Place results/rerun_best/STOP on ORCD. If job 25093103 (and any successor) has not started, scancel it. If it has started, let the current entry finish; nothing new starts. Delete nothing.

### A. Preconditioner arms

**Scheme:** the implicit-slope scheme with heat-only L, the tight stop rule (S0), and the PER-CASE reuse combination: items 1+2+3+5 on the heaters, item 1 alone on Taylor–Green and the blast.

**Why it is allowed:** FGMRES lets M vary from vector to vector. M only shapes the Krylov space, and the outer stop is on the true G, so the converged u_{n+1} cannot move. The error-relative answer check still applies and decides: ≤ 0.1 × the baseline's one-step error.

**Arms** (applied to each factor of M = (I − γΔt L_κ)⁵):
- Jacobi-CG to τ_CG = 1e-3 (as now), 1e-2 or 1e-1;
- a fixed 1, 2 or 3 CG iterations per factor, with no tolerance.

That is six arms.

**Cells, 10 steps each:**
- weak heater 128³ at 20× (|z_L| ≈ 22);
- strong heater 128³ at 20×;
- Taylor–Green 64³ at M = 2. This is the near-control: z_L ≈ −2.3 there, so M is close to I but not equal to it.

**Log per step:**
- passes; Krylov vectors per pass;
- CG iterations per factor and per step;
- cost per Krylov vector split into products / CG / L applications / orthogonalisation (t_f), and wall time per step;
- capped steps;
- the answer check against the 1e-3 arm.

**Decision rule:** the cheapest arm that passes the answer check on all three cells becomes the rerun's production preconditioner setting. If none beats 1e-3, say so; nothing else changes.

### B. Blast double-start check

One step of the implicit-slope scheme (baseline settings, S0) from the stored blast 64³ state at M = 1, from three starting guesses:
- the heat-implicit predictor;
- the explicit two-step extrapolation u_n + Δt(3/2 f_n − 1/2 f_{n−1});
- u_n itself.

**Report:**
- the pairwise spread ‖u_{n+1}^{(i)} − u_{n+1}^{(j)}‖ in the scheme norm, divided by the one-step error of that step (against RK3 at Δt_RK3 from the same state);
- the ‖G‖/‖G0‖ each solve reached;
- the number of cells where the positivity limiter acted in each answer, and where the answers differ (cell region, field).

Repeat with the 1e-9 stop (50-pass cap).

**Reading:**
- Spread ≤ 0.1 × one-step error: the rule pins the answer, and the 1.3 was specific to the warm start.
- Spread ≈ 1 that shrinks at 1e-9: the tight rule is too loose on the blast. Report the cost of tightening it there.
- Spread ≈ 1 that does not shrink: G has more than one root at this state (limiter switching). The blast is excluded from error-relative comparisons until that is understood.

### C. Resubmit the rerun

After A and B, resubmit the rerun stage (the same 26 cells, new entry IDs or a fresh results/rerun_best2) with:
- the per-case combination (1+2+3+5 on the heaters, item 1 alone on Taylor–Green and the blast);
- A's chosen preconditioner setting;
- the blast cells ONLY if B gives spread ≤ 0.1, or if B shows that tightening fixes it (then with the tightened rule on the blast, stated). Otherwise drop the blast cells and say why.

---

## Addendum 2, 2026-10-06 (user): cost levers for the cheaper variant, each measured alone

**Purpose (user):** make the stable new scheme as cheap as possible before the acoustic solver limit is attacked. None of these levers changes the converged u_{n+1}, because the outer stop is on the true G. The error-relative answer check decides: ≤ 0.1 × the baseline's one-step error.

**Base for every lever:** the per-case reuse combination (1+2+3+5 on the heaters, item 1 alone on Taylor–Green) with the preconditioner setting chosen by Block A. If Block A is not finished, use τ_CG = 1e-3 and state that.

**Cells for every lever:** weak heater 128³ at 20×, and Taylor–Green 64³ at M = 2. 10 steps each.

**Log for every lever:**
- passes; Krylov vectors per pass;
- per-pass contraction ‖G^{k+1}‖/‖G^k‖ and the chord defect;
- cost per vector split into products / CG / L / orthogonalisation (t_f), and wall time per step;
- capped steps;
- the answer check.

### Lever 1: inner tolerance τ_in

Arms: τ_in = 1e-3 (now), 3e-3, 1e-2, 3e-2. No code change.

**Background (inexact Newton: Dembo–Eisenstat–Steihaug 1982; Eisenstat–Walker 1996):** the per-pass contraction is about ρ_chord + τ_in.

**Coordinator note.** Measured ρ_chord (E10 gate and cells, baseline): 1.9e-3 (weak heater 20×), 3.7e-3 (30×), 4.8e-3 (Taylor–Green M = 2), 3.4e-2 (blast). With item 3 it rises to 4.5e-3–2.3e-2.
- So on the heaters τ_in = 1e-3 is comparable to ρ_chord, not 20–50× below it.
- The gain from loosening τ_in is therefore smaller than the user's arithmetic suggests on the heaters, and larger with item 3 on.
- Report the measured contraction against ρ_chord + τ_in for each arm.

### Lever 3: a cheaper FD product in the chord matrix A only

The residual G keeps the full f in double precision.

- **(3a) Frozen WENO weights.** J_n v from f with the WENO nonlinear weights frozen at u_n, which makes the product linear in v. Check the lane first:
  - if JAX-Fluids exposes the weights cleanly, implement it via a wrapper;
  - if it needs edits inside the solver, do NOT edit the solver; report and skip.
- **(3b) Single precision.** J_n v from f evaluated in float32. Use an FD step suited to float32, ε_v ≈ 1e-3·(1 + ‖u_n‖)/‖v‖ (state the value), since 1e-7 is at float32 round-off. Report the product's error against the double-precision FD product on 3 random and 3 solver vectors.
- Also run both on the blast 64³ at M = 1 (item 1 alone as the base). The chord defect is expected to grow there; report it.

### Not run now (listed for the record)

- **Lever 4:** L_κ in A's polynomials instead of the exact L.
- **Lever 5:** re-freeze A after the first pass. The user declined this earlier.

### Sequencing

- Lever 1 can run now in parallel with Block A+B, as its own short detached job, with base τ_CG = 1e-3.
- Lever 3 follows when its code is ready.
- **The rerun (step C of Addendum 1) waits** until Block A, Lever 1 and Lever 3 have reported. Its production setting is then the cheapest combination of winners that passes the answer check on all cells. Each winner is first confirmed in combination on the two cells above (10 steps), and the combination's answer check is reported.
