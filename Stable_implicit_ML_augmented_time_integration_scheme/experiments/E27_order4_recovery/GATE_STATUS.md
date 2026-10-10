# GATE STATUS — order-4 gate (weekend orders 2026-10-09, E29 §0)

**Status: IN PROGRESS** (Taylor–Green 128³ and strong heater complete; Taylor–Green 64³, weak heater, hot bump queued
— chains A2 25464139 and C 25464140). Last update: see the git log of this file.

## Adopted weight set (candidate): pe_run — "polynomial-exact" numerators, running denominator
The step E u_{n+1} − Δt (EW_{n+1}) N_{n+1} − Δt² (EW_d) Ṅ_{n+1} = P u_n + Δt (EW_n) N_n + Δt (EW_{n−1}) N_{n−1} is made
exact on every cubic-in-time solution for every x = Δtλ (E·D_J ≡ 0 as polynomials, J = 0..3) with the x → 0 values
29/48, 5/12, −1/48, −1/8. For a degree-5 E this is a square 24×24 linear system (o1_design.poly_exact_set).
E = (1 − γx)^5 and P = T4(E e^x) are the running ones (γ unchanged), so the preconditioner (5 real 6c factors) is
unchanged; only the four numerators change. Coefficients (constant first; full precision in results/O1/sets/pe_run.json):
- E, P: as production (e8_weights ECO, PCO)
- EW_{n+1}, EW_n, EW_{n−1}, EW_d: results/O1/sets/pe_run.json keys Wnp1, Wn, Wnm1, Wd
Checks: joint order conditions and x → 0 values hold to 1e-16; ρ ≤ 1 on the option-B map to z_L = −2000 and on the
imaginary z_N axis to 1000 (max over z_L < 0: 0.9901 at z_L = −0.01, z_N = 0.5i, the physical root); scalar PR model
within 2.7× of the exact φ-weights (4–8 decades below running). Hermite interpolant untouched ⇒ 7/1440 unchanged.

## Evidence so far
### Taylor–Green 128³ (Δx = 1/128, h_RK3 = 1.0200e-4, window 400 h_RK3, E17 RK3 h/4 reference; flag on, band on)
| M (Δt) | steps | error at 400 h | raw f | wall s | clauses |
|---|---|---|---|---|---|
| 2 (2.04e-4) | 199 | 1.572e-10 (solver floor; = running 1.58e-10) | 2795 | 275 | S0 199 |
| 5 | 79 | 3.135e-11 | 1684 | 171 | S0 77, E1 2 |
| 10 (1.020e-3) | 39 | 1.422e-10 | 987 | 103 | S0 33, E1 6 |
| 20 (2.040e-3) | 19 | 1.777e-9 | 665 | 71 | S0 14, E1 5 |
| 40 | 9 | 4.839e-8 | 533 | 56 | E1 9 |
| 80 | 4 | 2.558e-7 | 597 | 63 | E1 4 |
| 120 | 2 | 6.91e-7 (at 360 h) | 851 | 93 | E1 2 |
| 135 | 1 | 6.85e-7 (at 270 h) | — | — | E1 1 |
| 150 | 1 | FAILED (floor 7.7e-3‖G0‖) | 1061 | 112 | — |
Floor-free scheme order (whole window with the answer check's tight solve at every step): 20× 1.593e-9, 40× 2.318e-8,
80× 2.545e-7 ⇒ **3.86 (20→40), 3.46 (40→80)**; the same with the running weights: 1.482e-8, 4.861e-8,
2.345e-7 ⇒ 1.71, 2.27. Production order: 3.64 (10→20, 10× at the solver floor ~1.5e-10),
4.77 (20→40 at t = 400 h; 40× inflated by solve error), 2.40 (40→80 at t = 400 h), 2.16 (80→120 at t = 240 h,
the common checkpoint: 2.12e-7 → 5.09e-7; the 120× cell ends at 360 h, so end-of-window values are not paired).
Answer checks: 10× 4/10 pass (ratios 0.005–0.65), 40× 3/10 (0.002–7.2); running weights at 40× 4/10 (0–1.8).
Ceiling: pe_run [135×, 150×); running and pe_pfloor pass 150× (same config, one change each).

### Strong heater 128³ (Δx = 1/128, h_RK3 = 2.8021e-6, window 9000 h_RK3; gate ceiling 450 h)
| M | error at 9000 h | raw f | wall s | clauses |
|---|---|---|---|---|
| 10 | 1.576e-6 | 6328 | 757 | E1 886, S0 13 |
| 20 | 3.107e-6 | 3241 | 398 | E1 449 |
| 50 | 7.79e-6 | 1477 | 181 | E1 179 |
| 90 | 1.418e-5 | 980 | 108 | E1 99 |
| 450 | 7.052e-5 | 1580 | 112 | E1 18, S0 1 |
| 1000 | FAILED step 1 (floor 0.020‖G0‖); running weights fail identically | 3016 | 163 | — |
No failed step up to 450 h. Order ≈ 1.0 on every pair, identical for the running weights (10×, 20× equal to 5
digits): the case limits every method — ~40 000 interpolation-limited faces (0.6 %) active along the reference, and
RK3 itself is order 0.56–0.88 in the front band (pre-registered regions; error 6.6e-8 front vs 3e-14 hot, 4e-11 cold).
Answer check 90×: 10/10 (ratios ≤ 3.5e-3); 450×: pending.

### Determinism
`--xla_gpu_deterministic_ops=true` works: flag-on pair bitwise identical (G0 404.6852414600889, G/G0
0.02025451079335811); flag-off pair differs (0.020223496736 vs 0.020223421739).

## Interpretation (DECISION FOR SANAA — provisional, coordinator)
(a) Order is judged on Taylor–Green (non-stiff range, solve-clean pairs) and on any heater variant shown smooth; the
heaters give ceiling, stability and cost at equal error. The stiff-range slope ≈ 2 is structural for every weight set
of this step (exact φ-weights included: PR model and 3D) and is recorded, not gated.

## Pending
Taylor–Green 64³ 20×; weak heater ladder + answer checks 20×/90×; hot bump 50–3000 Δt_cond; strong heater answer check
450×; cost-at-target-error tables (report/GATE_tables.md); set choice
pe_run vs pe_pfloor by cost at target error using the largest passing Δt.
