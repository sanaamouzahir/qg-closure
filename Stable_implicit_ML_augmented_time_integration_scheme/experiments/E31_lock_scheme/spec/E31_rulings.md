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
