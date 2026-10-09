# E17 — Taylor–Green 128³ with LINEAR reconstruction weights — SKELETON

Status (2026-10-09 09:55 EDT, supervisor): no result yet. The first smoke (25333623) failed at the SETUP gate because
the impulse-response test assumed an output index layout (LOG.md; the reconstruction itself was linear to 3e-16); the
gate was replaced by a layout-independent polynomial test and the smoke resubmitted (25347133, nice 300; chain
25347134 afterok). The final CPU job builds report/E17_tables.md and report/plots (incl. the cross-reference difference
and the z mid-plane slice); the E20 watcher writes results/STATUS.md. Filled from report/E17_tables.md when the socket
is back.

## 1. Definitions (E17 SPEC)
The single change: WENO5-Z's nonlinear weights replaced by the fixed linear weights d = (1/10, 6/10, 3/10)
(û = 0.1 p₀ + 0.6 p₁ + 0.3 p₂, fifth-order upwind) everywhere f is evaluated (residual, FD chord products, slope,
predictor, RK3, split, references). HLLC, positivity limiters on (activations counted), viscous and heat terms
unchanged. SETUP gate: reconstruction additivity/homogeneity ≤ 1e-14; cell-average polynomial fields of degree ≤ 4
reproduced exactly (≤ 1e-12) and the degree-5 field equal to the classical (2, −13, 47, 27, −3)/60 formula (≤ 1e-12);
f_lin ≠ f_WZ; WENO-Z not additive (contrast); counted f = uncounted f bitwise; one f for every method.
Case: Taylor–Green 128³, Mach 0.35, κ = 0.05 T³, Δx = 1/128, h_RK3 = 1.0200e-4 (heat-limited, λ_diff/λ_ac = 18.7),
t₀ = 1.2000250, window 400 h_RK3 (each cell ends at the largest multiple of its Δt ≤ 400 h; cost scaled to 400 h for the
curves, unscaled listed).
Our scheme: arm "adopted" = implicit slope, option-B weights, FD slope, SBDF2 predictor 1e-3, true G, chord frozen at
u_n, κ′ 6c, GCRO(10) item 1, τ_in 3e-3, E1 stop with the ruled fail-safe, caps 10/100; arm "current best" = same with
the ruled 1e-6 stop. NOTE (E15 interim verdict): on WENO-Z Taylor–Green the E1 stop saved nothing and accepted one
stalled step per march; the "current best" arm is the reference arm for the switching question.
Errors: scheme norm against the linear-weight RK3 h/4 reference (certified with the observed order vs h/2 and h;
RL flag when e_ref > 0.1 × the error). WENO-Z cells (E12 rows 186g–186m, E15 Taylor–Green part) against their own
WENO-Z h/4 reference. Cost: instrumented f calls (f-equivalents for our scheme) and wall seconds.

## 2. Runs
| row | method | Δt (M × h_RK3, absolute) | steps | status | M_obs / clauses | passes | inner its | true ‖G‖/‖G0‖ | error at T_M | f-count (to T_M; scaled to 400 h) | wall s | limiter activations (interp faces / flux sum; total, max per step) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | adopted, 20-step probe | bisection from 5 h | 20 per try | pending | | | | | | | | |
| 2 | adopted | 2, 5, 10, 20, 30, 40, 50, 60, 70 h (+ M_obs) | ⌊400/M⌋ − 1 | pending | | | | | | | | |
| 3 | current best (1e-6) | same ladder | same | pending | | | | | | | | |
| 4 | RK3 at h_RK3 = 1.02e-4 | 1 h | 400 | pending | | | | | | | | |
| 5 | RK3 + split heat, τ_CG 1e-10 | 2, 5, 10, 20 h + own max (CFL 0.9) | 200/80/40/20/~8 | pending | | | | | | | | |
| 6 | references RK3 h/4, h/2 | 2.55e-5, 5.1e-5 | 1600, 800 | pending | | | | | | | | |

## 3. Compare (pending)
1. Cost at equal error and error at equal cost (log–log on rows 2, 3, 5, both measured columns; RK3 = equal-time point).
2. Linear weights vs WENO-Z side by side per method and Δt (M_obs, clause counts, passes, inner its, ‖G‖/‖G0‖, error,
   cost; WENO-Z limiter counters "not recorded" except the SETUP supplement along E12's h/4 states).
3. Orders: RK3 global (≈ 3) and our scheme's error vs Δt (≈ 4) across converged cells; reference certified by the
   observed order.
4. Limiter activations per cell (both limiters, total and max per step), every method.
5. Cross-reference difference at t₀ + 400 h: by field (scheme norm with the normalising max, absolute RMS) and by
   spherical |k| shell ([1,2), [2,4), [4,8), [8,16), [16,32), [32,64], corners, k = 0; energy of the difference and of each
   reference), full periodic box, no window; slice plot report/plots/xref_diff_slice_zmid.png (seismic, raw units).

## 4. Verdict on "WENO-Z switching causes the Taylor–Green stall" (pending)
Rule R17 (E20): linear-weight M_obs ≥ 2 × WENO-Z M_obs (E15: 6) → switching is the stall → follow-up E22 (exact
linear-weight JVP chord products, κ′ + exactly linear products; to use the ruled 1e-6 stop per the E15 verdict).

## 5. Unreconciled / rulings needed
- pending.
