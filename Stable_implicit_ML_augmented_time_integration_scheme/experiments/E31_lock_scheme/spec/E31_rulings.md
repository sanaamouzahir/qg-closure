# E31 — Sanaa's rulings

Rulings recorded here supersede the cited lines of `spec/E31_spec.md`. The spec itself is Sanaa's verbatim text and is not edited.

## Rulings 2026-10-12 (Sanaa) — supersede the cited spec lines

### 1. Hermite start (supersedes §5.4's "within 2 % of the oracle" for the Hermite candidate, and the §5.2 1D check "within 1 % of the oracle start")
**Accepted.** The 1 %-of-oracle rule is wrong for a one-step start: the oracle has zero start error, and any one-step method of order 4 must commit one local error O(Δt⁵).
- Measured: the Hermite start's local error is 0.22–0.44 of a regular step's local error (theory: (1/720)/(7/1440) = 2/7 = 0.29).
- Its relative share grows ∝ Δt: 0.3 % at M = 2, 14 % at M = 16 with nine steps.

**New rule:**
- (i) the excess over the oracle scales as Δt⁵ (measured: yes);
- (ii) it is at most one regular step's local error (measured: 0.22–0.44);
- (iii) the 3D Stage-1 tables decide against ts1 / ts2 / ramp.

The oracle comparison stays as a measurement, not pass/fail.

### 2. pe_pfloor quartic numerators (note to §8.2)
**Keep as derived; do not change P.** The 1.0e-3 shift of the x = 0 values (vs 1/120, 8/15, 7/60, 11/24, −1/15) is the price of quartic exactness from a P with P/E − eˣ = O(x⁵): the numerators absorb the x⁵ defect. Order (cubic exactness) is intact on both sets. Changing P to degree 5 would reopen the P-floor optimisation and Stage 2. If Stage 2 picks pe_run (values match exactly), the question disappears.
**Record:** the x = 0 numerator values of pe_pfloor are shifted by 1.0e-3 from (1/120, 8/15, 7/60, 11/24, −1/15).

### 3. Blend θ (amends §8.3)
θ = 0.7 is too close to its stability edge for production: θ* = 0.7193 (pe_pfloor), 0.7143 = 5/7 (pe_run); margin 0.014–0.019.
**Stage 4 carries θ = 0.6 AND θ = 0.7 side by side on every case**, with the ρ-map margin (θ* − θ) printed next to each. θ = 0.6 keeps about three quarters of the gain with margin 0.11–0.12.

### 4. Complex solves (§6.3, B2b) — closed by the prep lane
COCG in complex arithmetic is the cheapest form: 7 / 13 / 17–19 iterations, vs 9–29 for the GMRES form and 21–103 for MINRES, at equal cost per iteration at τ 1e-3. So pe_pfloor's extra heat-block cost vs pe_run is intrinsic to two complex pole pairs, not an implementation handicap; pe_run's 12–25 % wall advantage is a real property of the set. The GPU timings (prep job) only put numbers on it.

## Rulings 2026-10-12, ~16:50 EDT (Sanaa, relayed by the coordinator; recorded by lane R)

### 5. Oracle states for every rung (Stage 0 references; feeds Stage 1)
Every Stage-0 reference saves its state at t0 and at t0 + M·Δt_RK3 for every rung M of the case's ladder (Δt_cond on the hot bump). The runner's oracle-start mode (Stage 1 comparator, spec §5.2) reads exactly these two states: history u(t0), u(t0 + Δt) and their f, march from t0 + Δt.

### 6. Two extra columns per Stage-1 cell
Every Stage-1 table carries, per cell (case, reconstruction, start, M):
- r = e_cand / e_oracle (errors at the common end time);
- p_start = log2[(e_cand − e_oracle)|_{2M} / (e_cand − e_oracle)|_{M}]; where the next rung is not 2M, p_start = ln(ratio)/ln(M2/M1), labelled with the pair used.

## Orders 2026-10-12, ~18:40 EDT (Sanaa, relayed by the coordinator; recorded by lane R)

### 7. Step-size reset audit of the runner (before any Taylor–Green 128³ 120× failure is recorded)
Verify by code reading AND an instrumented check that every Δt-dependent piece of state is reset at every change of step size (between ramp steps; at the end of the ramp when the march switches to Δt): GCRO kept space (U, C); stored slope products / quotients of item 5 and the slope extrapolation; the history N_n, N_{n−1} re-formed with the new L and x = Δt L; the weight polynomials at the new x; heat-block factor caches; E1's e_est / divided-difference history and the floor state. Each logged with file:line and its reset point. A missing reset is a runner defect: fix, log the incident, rerun every affected cell (incl. Taylor–Green 128³ 120× and WENO5-Z Kelvin–Helmholtz lowest stiffness 10×).

### 8. Scheme-order columns of Table B: converged solve replaces the tight target
The tight mode's ‖G‖ ≤ 1e-9‖G⁰‖ target (unreachable: FD-slope floor) is replaced by the E27 O2 "dconv" rule: accept when ‖δ_k‖ ≤ 1e-12 (scheme norm), or when stalled with ‖δ_k‖ ≤ 1e-9 and ‖δ_k‖ ≥ 0.5‖δ_{k−1}‖; cap 50 passes. Runner mode `--solve conv` (id suffix `+conv`). Old tight cells superseded (quarantined, not deleted); lanes S and K rerun their M = 2, 5, 10 cells with it.

## Rulings 2026-10-12, ~19:45 EDT (Sanaa, on the v2.2 runner audit; relayed by the coordinator; recorded by lane R). Spec v2.3 will fold them in; the spec file is not edited here.

### 9. No predictor switch inside the ramp
SBDF2 stays on ramp steps. Reasoning: the ramp nodes are t0, t0+h_r, t0+2h_r, t0+4h_r, …, so every ramp step's history node is t0 at a spacing equal to that step; SBDF2's 4/3·u_n − 1/3·u_{n−1} and 2N_n − N_{n−1} are therefore correctly spaced. The v2.2 implicit-Euler clause targeted a defect this runner does not have. RAMP_PREDICTOR stays off by default (code kept, unused). No deviation, no rerun.

### 10. The Taylor node in e_est on the first ramp step: keep as coded
Rule (iii) (first-step fallback as coded) wins; rule (ii) is withdrawn. Reasoning: the first step's error is dominated by the ts1 history defect δ = −½h_r²N̈, which puts h_r³‖N̈‖/96 into u_1; the same δ enters the fourth divided difference with weight 1/(4h_r⁴), giving e_est ≈ (7/480)h_r³‖N̈‖ = 1.4 × the committed error — the honest estimate (verified by the coordinator).

### 11. The coded e_est is kept on every step
Its data are equally spaced by the ramp's construction, so the uniform formula is exact; v2.2's "five most recent accepted nodes" mis-described the estimator. Bit-identity preserved. (The "no f / wall added" conflict of v2.2 is moot under ruling 9.)

## Rulings 2026-10-13, ~12:30 EDT (Sanaa: Stage 0 signed off and approved; relayed by the coordinator; recorded by lane R)

### 12. Stage 0 signed off
Stage 0 is signed off. Addenda: the ramp re-check of §4.3(b) for lanes R and K, the Taylor–Green 64³ 5× flag explained, and per-step and acoustic-CFL columns in the generated tables. Lane R's parts are done; lanes K and S owe theirs.

### 13. Reconstruction locked: linear upwind-5 on every case
Locked by elimination. WENO5-Z stays as an arm, but with no FD-product ladders: one exact-JVP confirmation cell only, the shocked cloud at 1× with WENO5-Z (lane K).

### 14. WENO5-Z Kelvin–Helmholtz references: robustness-only for now
The Δt_RK3/8 references are run anyway (lane DS), so the error bar exists when an exact-product arm runs.

### 15. Complex-solve GPU timing job skipped
§6.3 is closed on the laptop counts; Stage 2's C1 wall is the measurement that matters.

### 16. Stage 1 launched
Oracle converged cells first. With Stage 0 signed off, the "provisional" label is dropped for new Stage-1/2 cells. Existing provisional cells with an identical configuration count as Stage-1/2 cells.

### 17. Slope ε under suspicion for the order deficit
Noted; no arm yet.

## Ruling 2026-10-14 (Sanaa; relayed by the coordinator; recorded by the Opus code lane). The spec file is not edited here.

### 18. Stage 1 as trimmed, on the exact-product base
"Stage 1 runs as trimmed, E31 2.4 §5.0, on the exact-product base (E36 §1): accuracy block = Taylor–Green P3 64³, hot bump 64³, slab 64³, full ladders; cost block = Taylor–Green 128³ at 120× and 200×, Kelvin–Helmholtz largest Mach at 100× and 173×. Candidates: ramp (default), Hermite one-step + ramp fallback, ts2, two Hermite half-steps (new arm — Opus writes it with the §5.2 machine checks logged before hand-over), oracle as comparator. If the laptop clause was not a size effect, replace the half-step arm by the arm that addresses the clause and say so before launching. Reading rule §5.4. The exact-base full Stage-1 chain is stopped; the oracle cells already in are kept."

## Rulings 2026-10-14, evening (Sanaa; relayed by the coordinator; recorded by the Opus code lane, WINS). The spec file is not edited here.

### 19. Cheap wins across every case before Stage 1 — approved
"Run E1 factor 1 (and 0.3) and the FFT heat preconditioner across every case on the GPU, on the exact base, before Stage 1. They're the only candidates that could lock."

### 20. Item 5 — approved
"Drop item 5"

### 21. Chord-kept arm — approved
"Leave the chord-kept arm as superseded"

### 22. Block orthogonalisation
Parked until after Stage 1.

### 23. Start
Start to use: Ramp.

### 24. Placement on the GPU
These runs launch on GPU for all cases, alongside the WENO fix options on the WENO-needing cases and the spatial convergence checks. Spatial convergence checks have priority over the WENO fixes.

### 25. Pre-Stage-1 base and FD-equivalent accounting
"Before stage 1: the convergence checks, weno fixes, and adding the approved cheap wins to the scheme (which becomes our new base scheme), with exact products and measuring the wall time and f calls /3 since jvp costs 3 f instead of 1 [for] fd. … Once the pre stage 1 runs complete and their results [are] approved > move to stage 1 with that locked scheme and continue evaluating results and add-ons."
- Coordinator's reading (to be corrected by Sanaa if wrong): every JVP tangent counts as ONE FD-equivalent f; the JVP wall share is divided by 3. Implemented (WINS lane) as f_eq3 = f_true + n_tan and W_eq3 = W_true - n_tan t_tan + n_tan t_tan / 3, with t_tan the cell's own measured median tangent wall (11 interleaved timings, same GPU). Raw and FD-equivalent columns are both reported.
- Lock rule (unchanged): a win joins the new base only if it wins on every case. New base = locked scheme + exact products + locked wins + the WENO fix (once approved).

## Rulings 2026-10-14 (Sanaa, binding; relayed by the coordinator; recorded by the Opus code lane, WRES). The spec file is not edited here.

### 26. (R-a) Locked base with exact products, wall as if FD
"Adopt the full locked scheme with the exact products, but the wall time measured as if we had used FD." The exact-product base (+e36) is the locked base. Every table reports wall time as FD-equivalent (the existing FD-eq columns).

### 27. (R-b) WENO first, before Stage 1
"We have to fix the WENO issue before Stage 1: the residual trial, the spatial convergence tests, and the frozen-weight tests go first." The spatial test (cloud at 128³) is already being launched by another lane.

### 28. Reconstruction during the WENO fix; FD-equivalent accounting (14 Oct, late)
"Yes weno gets fixed and in the meantime the cases approved with linear weight run with that with the pre stage 1 fixes and once weno is fixed it gets the same pre stage1 addons. So everything but the cloud blast slab and weak heater must get weno fixed for them or convergence fixed if the issue comes from that, the rest gets linear weights. Everybody gets exact products, but the wall and f count should count as if we had FD not exact JVP."
- Coordinator's application: pre-Stage-1 runs use linear upwind-5 on every case (`+e36+lin` on cloud, blast, slab, weak heater); the WENO5-Z versions of those four get the same add-ons once the WENO fix is approved (held queue). Accounting = the E36 §3 FD-equivalent rule already coded (`e36_accounting` / `fd_equiv`: the family's FD f-law on the run's own n_p, n_K; wall with the tangents' time replaced by FD-f time). This SUPERSEDES the coordinator's earlier reading under ruling 25 ("one tangent = one f, tangent wall / 3"), which is withdrawn.
