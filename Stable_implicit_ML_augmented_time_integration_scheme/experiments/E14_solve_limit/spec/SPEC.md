# E14 — The solve, not the scheme, limits the step (spec)

Written 2026-10-07 17:40 EDT by the E14 background agent, before any code. Lower GPU priority than E12 (the user's
priority study). E12 and E13 files and jobs are never touched; their code is imported READ-ONLY.

## 0. Motivation (from E11 FULL_REPORT 12.2, 12.4, 9.7, 11.1)

Measured largest converging step: Taylor–Green 128³ ≈ 20 h_RK3, 64³ ≈ 5 h_RK3; blast 64³ ≈ 1–3 h_RK3. The scalar theory
allows 6–60× more. Two blockers:
- Taylor–Green: WENO5-Z weight switching makes f non-smooth; ‖G‖ stalls at 1e-5–1e-4 ‖G0‖. Weights frozen at u_n inside
  G: 10/10 steps converge (−74 % wall) but the frozen root is ≈ one one-step error away from the true root
  (answer ratio 0.99–18).
- Blast: frozen chord matrix + non-smooth f. Chord refresh restores early contraction; a floor at 1e-4–2e-3 remains.

## 1. Base configuration (every arm, both tracks)

The cheap variant with κ′ for the flow cases ("step C", E10 CONFIG for flow cases, as E12 arm a):
- e10_reuse.StepR with reuse item 1 only (GCRO(10), Krylov space kept across the passes of one step);
- preconditioner 6c (e10_prec.install('l6c'): L_κ CG factor + one exact-L Richardson correction per factor), always on;
- cfg = e8_paths.cfg(NEW, tau_in = 3e-3): caps 10 passes / 100 inner vectors, FGMRES/GCRO restart 10, predictor
  exact-L SBDF2 τ_P = 1e-3, τ_CG = 1e-3, FD slope and FD chord products (e = 1e-7(1+‖u‖)/‖v‖), option-B weights;
- stop rule = the user's ruling (E12 S0Ruling, copied verbatim): floor over the passes only (registered at the first
  pass with ‖G_k‖ ≥ 0.9‖G_{k−1}‖); accept at ‖G‖ ≤ 1e-6‖G0‖, or at ‖G‖ ≤ 10·floor when floor ≤ 1e-3‖G0‖; floor >
  1e-3‖G0‖ fails the step; the pass cap without acceptance fails the step.
- float64 throughout (assert x64 on; no float32 residual is ever built). No positivity clipping.

## 2. Cells and lockstep design

Cells (M = Δt / h_RK3): Taylor–Green 128³ at 20 and 10; Taylor–Green 64³ at 5 and 10; blast 64³ at 2 and 5.
10 steps per cell. Start: the stored state u0; interval 1 = RK3 at h_RK3 (M substeps) → u_n; history = start_hist (as E10,
Part H, E12).

Lockstep: at every step all arms start from the SAME history. The history is carried by the TIGHT true-G solve (§3),
not by an arm, so a failed arm never ends the cell. (Declared deviation from "the march ends": these are one-step
diagnostics; arm failures are recorded per step. If the tight answer is non-finite the cell ends.)

Reference: fine RK3 from the same u_n: RK3 at h_RK3 (⌈M⌉ substeps) and at h_RK3/2 (2⌈M⌉ substeps). One-step error =
‖u − u_RK3(h/2)‖; RK3's own error ≈ (8/7)‖u_RK3(h) − u_RK3(h/2)‖ (third-order Richardson) is recorded as a certificate.
Norm = the scheme norm of u_n (production Norm), every cell of the box, no mask (population stated per §0 of E11).

## 3. Tight solve (the answer reference) and its run-to-run spread

Same code as the production solve (true G, FD chord, step-C settings), target ‖G‖ ≤ 1e-9‖G0‖, pass cap 50. Early end
(declared): 8 consecutive passes without the minimum ‖G‖ improving by 10 % → "unreachable", recorded with the floor
reached. The tight answer u_tight = the iterate with the smallest true ‖G‖. Steps 1 and 2 of every cell: the tight solve
is run TWICE in the same process; spread = ‖u_tight1 − u_tight2‖ / one-step error. A process-internal repeat only bounds
the GPU non-determinism from below (declared). No answer check is judged where the tight spread exceeds 0.1 × one-step
error (it is then listed under "Unreconciled"/"not judgeable").

## 4. Track A — frozen-weight arms (one change each, against arm a)

Frozen-weight residual G_W: f replaced by f_W(u) = JAX-Fluids f with the WENO5-Z nonlinear weights held at W
(E9 e9_frozen_primal_v2 wrapper, separate residual instance; capture(u) returns the bit-identical production f(u) and
W(u)). Chord products in a frozen phase = exact JVP of f_W at u_n (as Part H). In a true-G phase: production FD products.
The GCRO kept space is cleared at every change of A or G.
- (a) W = W(u_n); frozen solve with the ruled stop on ‖G_W‖ (G0 = ‖G_W(u^P)‖). Reference arm (Part H with 6c + step C).
- (b) W = W(u^P) (captured at the predictor). Everything else as (a).
- (c) (a) to its stop, then true-G chord passes (production FD chord at u_n, kept space cleared) from that point, ruled
  stop on the TRUE ‖G‖ with G0 = true ‖G(u^P)‖ (counted), floor over the true passes only, own pass cap 10.
- (d) (a) to its stop, then re-capture W at the converged iterate and solve again with the new W from that iterate
  (absolute target 1e-6 × the first G0); repeat until the weights stop changing (max |ΔW| ≤ 1e-8) or 3 re-captures.
  At a fixed point f_W(u*; W(u*)) = f(u*), so N is exact, but the slope is the frozen-weight quotient
  [f_W(u* + e f; W(u*)) − f(u*)]/e: the fixed point is the root of G_e of arm (e), NOT of the true G.
  (Correction made 17:46 EDT after the laptop toy smoke showed (d) and (e) with the same answer to 4 digits; the
  identity "(d) at its fixed point = (e)" is now a consistency check.)
- (e) [justified choice] Weights frozen only inside the slope, captured at the iterate:
  G_e(u) = −E u + Δt EW_{n+1} N(u) + Δt² EW_d Ṅ_W(u), N(u) = f(u) − L u (TRUE f),
  Ṅ_W(u) = [f_W(u + e f(u); W(u)) − f(u)]/e − L f(u), W(u) captured at u at every residual (capture gives f(u) itself).
  Production FD chord at u_n. Rationale: the slope FD quotient divides weight-switching jumps by e ≈ 1e-7, while N(u)
  sees them at first order; (e) tests which term holds the stall, with no time lag in the weights. Prediction from E13
  PART_A's lag theory (slope lag b vs flux lag a, a ≈ Δt b): root shift of (e) ≈ (1/8)/(23/48) = 0.26 × that of (a).

Per step and arm: stop clause and passes (per phase), inner vectors per pass, final TRUE-G ‖G‖/‖G0‖ (true G at the
answer, a diagnostic, not counted), wall seconds (timed regions only, warm-up excluded) and the f-evaluation count, one-
step error, answer check ‖u_arm − u_tight‖ ≤ 0.1 × one-step error (of u_tight).

Cost columns (user order): (1) f-count = n_f + r_W n_fW + r_J n_jvp + r_C n_cap + 0.055 n_L + 0.012 n_Lκ, with r_W, r_J,
r_C the measured per-call times of f_W, the frozen JVP and capture over t_f in the same job (raw counts also listed);
(2) measured wall seconds. Frozen arms add 1 f for f(u_{n+1}) (needed for the next step's history, as Part H).

## 5. Track B — is 1e-6 the right target?

Arm P = production step C (true G, FD chord, ruled stop), run PAST its stop to the 10-pass cap (or ‖G‖ ≤ 1e-9‖G0‖) so
every pass is recorded; the ruled stop pass is computed online and its iterate is the production answer. Per pass k:
‖G_k‖/‖G0‖; solve error s_k = ‖u_k − u_tight‖; update d_k = ‖u_k − u_{k−1}‖ and ρ_k = d_k/d_{k−1}; the scheme's own
error estimate e_est,k = ‖(7/1440)Δt⁵N⁽⁴⁾‖ (e8_formulas.eest2_vec at u_k; steps ≥ 2 with N_{n−2}, step 1 with Ṅ_n);
the S2-as-coded threshold max(0.1 e_est, floor_S2); cumulative f-count and wall. Per step: true one-step error.
Questions:
- (i) At the pass where ‖G‖ stalls (the floor registration pass), is s_k ≤ 0.1 × e_est and ≤ 0.1 × the true error?
- (ii) Error-based stop, evaluated OFFLINE on the recorded passes (the production rule is NOT changed): accept at the first
  pass with ŝ_k ≤ 0.1 e_est,k, where ŝ_k = ρ_k/(1−ρ_k) d_k (ρ_k < 0.9; contraction estimate), also variant ŝ_k = d_k
  (no contraction factor). The ruled rule stays as fail-safe (1e-6 clause, floor ≤ 1e-3 acceptance, floor > 1e-3 or cap
  fail). Compare stop pass, answer check, cost and convergence with the 1e-6 rule.
- S2 defect: record ‖G_k‖ against the S2 threshold; test the hypothesis that ‖G‖ is the wrong quantity (A ≈ E(Δt L)
  amplifies stiff error components by up to |E|) and the comparison must be made in solution units (s_k or ŝ_k).

## 6. GPU discipline

Slurm only, `--nice=500`, at most 2 E14 jobs queued, mit_normal_gpu L40S, jax only inside an entry (never the login
node). Smoke job first (Taylor–Green 64³ at 5×, 2 steps, every arm). Deploy: sha-checked, LF only, atomic (deploy script
adapted from E9 Part H). One entry = one cell, atomic JSON; per-step JSON; checkpoint of the history in
/orcd/pool/005/sanaamz/E14 so a timed-out cell resumes. One waiter at a time, polling every 20–30 min.

## 7. Outputs

results/entries/*.json, results/steps/<cell>/step_kkk.json; report/E14_report.md (ten-part entries, "What works",
"Rulings needed", "Unreconciled"); LOG.md; PROVENANCE.md (sha256 of every deployed and imported file).

## 8. Addendum 18:40 EDT — user decision relayed by the coordinator (binding for Track B)

- Repaired S2 tested on ALL cells alongside 1e-6 (offline replay on the recorded passes of arm P; the production rule
  is NOT changed): accept at ‖G‖ ≤ max(0.1·e_g, floor_S2), floor_S2 = 10 × the ruled pass floor (floor over the passes
  only, never ‖G0‖); a floor acceptance with floor > 1e-3‖G0‖ fails the step; the pass cap fails.
  Guard: e_g = max(e_est, running max of e_est over the last 3 steps, 1e-7‖G0‖); raw and guarded values recorded
  (variant S2r_raw = no guard). "Last 3 steps" = e_est at the tight answers of the 3 previous lockstep steps.
- Check on Taylor–Green 128³ at 20× whether S2 accepts steps whose floor stops leave 7–200× the converged error.
- Heaters added (Track B only, no frozen-weight arms): weak heater 128³ at 20× and 100×, strong heater 128³ at 90×.
  Base = heater step C, but the E14 pass loop needs the TRUE G every pass, so arm P / T run items {1, 3}, τ_in 3e-2,
  6c (item 2 and item 5 OFF, declared); the real heater step C (StepR V1235 = items 1+2+3+5, ruled rule) runs alongside
  every heater step and its answer, stop and cost are recorded. Per pass: s_k against 0.1 × e_est and 0.1 × true error.
- Smoke extended with the weak heater 128³ at 20× (2 steps).
