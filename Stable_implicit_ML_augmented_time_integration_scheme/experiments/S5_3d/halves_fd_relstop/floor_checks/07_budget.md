# 07 — Error budget per rung (TGV and KH, 64³)

Data: job 27818706, `run_hfr/json/halves_fullT_vs_ark3_3d/runs/<arm>/<case>_N<N>.json` (all 4 arms, all rungs),
copied read-only via orcdw. Code: commit 3160b723, `integrators/scheme/rhem3.py` (line numbers below are at that commit).
Error at T = `err_T_scheme_norm` unless marked "rel" (the brief's numbers are `err_T_rel_l2`; ratio ≈ 1.6, same trends).
Norms: e_est / e_prev / |D| all use the scheme's weighted norm (Prob3D.norm, weights from Norm(u0)); err_T uses the same
formula with weights from u_ref(c). Same units, comparable.
Arms: A1 = 66884ca4 + halves, A2 = plain + halves, A3 = 66884ca4 + all changes, A4 = 14ac168d + all changes.

## 0. The fact that reframes the budget: the formula is almost never run

| rung N | formula steps taken (A4 TGV / A4 KH) | accepted fallback piece sizes h (all arms) |
|---|---|---|
| 20 | 0 / 0 | TGV 0.0051–0.0102, KH 0.00479 |
| 25 | 0 / 0 | TGV 0.00816 (+0.00408), KH 0.00383/0.00767 |
| 33 | 0 / 0 | TGV 0.00618/0.01236, KH 0.00581 |
| 40 | 0 / 0 | TGV 0.0051/0.0102, KH 0.00479 |
| 50 | 0 / 0 | TGV 0.00816, KH 0.00383/0.00767 |
| 65 | 0 / 0 | TGV 0.00628, KH 0.0059 |
| 80 | 72 of 77 / 0 | TGV 0.0051, KH 0.00479 |
| 100 | — / 6 of 97 | KH 0.00383 |

At every rung N ≤ 65, 100% of macro steps fall back (nsubfb = nsteps, all arms). The pieces are dt/2^k, with k chosen by
contraction, so h stays near the contraction limit (TGV ≈ 0.005–0.008, KH ≈ 0.004–0.006) whatever dt is.
**The quantity being refined along the ladder is not the step that integrates.** Runs on the same piece grid give the same
error at T, even though dt, start ramp and stop thresholds differ:
- TGV A4: N25 6.847e-8 vs N50 6.861e-8 (both h = 0.00816; 0.2%). N20 1.070e-7 vs N40 1.058e-7 (mostly h = 0.0102; 1.1%).
- KH A3: N20 / N40 / N80 = 4.279e-7 / 4.267e-7 / 4.279e-7 (all h = 0.00479; 0.3%). KH A4: N20 4.278e-7 vs N80 4.288e-7.
- KH A2: N40 4.402e-7 vs N80 4.448e-7. TGV A2: N25 1.470e-7 vs N50 1.443e-7.

## 1. Term by term

### (a) Truncation of the order-5 three-step formula, from e_prev
e_est = h·‖E⁻¹·EW_ω·α‖, the exact embedded estimate at the accepted state (rhem3.py:1880–1906). The next step uses it as
e_prev (rhem3.py:1949).
- Clean e_est exists only where formula steps were accepted. TGV N80: A4 72 steps, Σ = 1.89e-6, mean 2.63e-8 per step at
  dt = 0.0102. A1 48 steps, mean 2.3e-8. A3 11 steps, mean 3.3e-8. A1 and A4 give the same e_est at the same c, e.g. c = 300:
  1.5e-8 / 1.4e-8, c = 1025: 2.0e-8 / 2.0e-8. So the estimate tracks the solution and is not iteration noise.
  KH N100: 21 steps, mean 1.59e-7 at dt = 0.00767.
- Independent cross-check: the rejected attempts' first estimates at the predictor (attempts[].e_prev, rhem3.py:1840)
  follow the clean mean scaled by dt⁶. TGV A4 median vs ē·(dt/0.0102)⁶: N65 1.2e-7 vs 9.1e-8, N50 4.0e-7 vs 4.4e-7,
  N40 2.0e-6 vs 1.7e-6, N25 1.5e-5 vs 2.8e-5. KH is similar within 2–4×. So the estimates are truncation-dominated and
  scale as order 5 (local ∝ dt⁶).
- Triangle sum Σe_est vs measured at N80 TGV: 1.89e-6 vs 1.70e-7. Damping the sum at the measured start-error decay rate
  (4.5 per time unit, from 1.64e-7 at c = 100 to 3.80e-8 at c = 900) gives 8.3e-7. Visibility factor
  κ = measured/Σ ≤ 0.09. This is an upper bound on κ because it assumes N80 is all truncation. KH N100 (A4 minus A3,
  4 extra formula steps): κ ≈ 0.04.
- **Pure-truncation prediction if the formula had integrated every step** (A4), Σ = (N−3)·ē·(dt/dt_ref)⁶:

| N | TGV Σ / ×κ / measured | KH Σ / ×κ / measured |
|---|---|---|
| 20 | 1.8e-3 / 1.6e-4 / 1.07e-7 | 4.2e-2 / 1.7e-3 / 4.28e-7 |
| 25 | 6.2e-4 / 5.6e-5 / 6.85e-8 | 1.4e-2 / 5.7e-4 / 4.42e-7 |
| 33 | 1.6e-4 / 1.4e-5 / 1.81e-7 | 3.7e-3 / 1.5e-4 / 5.09e-7 |
| 40 | 6.2e-5 / 5.6e-6 / 1.06e-7 | 1.4e-3 / 5.7e-5 / 1.55e-6 |
| 50 | 2.1e-5 / 1.9e-6 / 6.86e-8 | 4.8e-4 / 1.9e-5 / 6.77e-7 |
| 65 | 5.7e-6 / 5.1e-7 / 3.49e-8 | 1.3e-4 / 5.2e-6 / 5.85e-7 |
| 80 | 2.0e-6 / 1.8e-7 / 1.70e-7 | 4.7e-5 / 1.9e-6 / 4.29e-7 |
| 100 | — | 1.5e-5 / 6.2e-7 / 2.80e-7 |

  **KEY answer: e_prev predicts formula truncation at or ABOVE the measured error at every rung**, 15–1500× above for N ≤ 65
  even after κ. The prediction is not below the measurement. The formula's truncation is invisible at N ≤ 65 for a
  different reason: no formula step is taken there, so the term contributes 0. It is visible only at TGV N80, where it is
  the likely dominant term. A4 N80 (72 formula steps) gives 1.70e-7, against 7.16e-8 for A3 N80 (11 formula steps,
  pieces at 0.0051). The error rises from 6.2e-8 at c = 1700 to 1.70e-7 at c = 2000 while e_est climbs to 5e-8–1.3e-7.

### (b) Accumulated iteration-stop error
- Triangle bounds Σ F(q)·|D_last| over accepted pieces and formula steps, F = q/(1−q) (rhem3.py fac_g7) are loose. A4 TGV:
  1.8e-7 to 6e-7. A2/A1 (abs stop): about 2–5e-5. Even the tightest of these sums exceeds the measured error, so the bound
  alone decides nothing.
- Direct evidence instead. A4 TGV N25 and N50 stop the same pieces at different thresholds: median e_piece 9.7e-9 vs
  1.24e-8 (rhem3.py:1283–1290), and 610 vs 647 total passes. Yet err_T agrees to 0.2%. So in A3/A4 the iteration remainders
  are ≲ 1e-10 at T: **negligible**.
- Exception, KH A4 N40 (1.55e-6, 3.6× its neighbours). The carried e_ref is inflated (it is the first estimate at the
  predictor), so θ·e_piece = 7.1e-7. Two h = 0.00959 pieces then stop after 2–3 passes, with |D| = 1.8e-6 at c = 650 and
  3.8e-6 at c = 700. The error jumps from 2.2e-7 at c = 600 to 1.6e-6 at c = 700. **(b) dominates this rung.**
- A1/A2 use the absolute piece stop min(1,q)|D| ≤ 1e-7(1+|u|) (rhem3.py:1346, START_TOL_1D = 1e-7 at :276; 1+|u| ≈ 1.64
  from stop_value). At the same h, TGV A2 is 1.1–1.8e-7 and A1 3.3–5.0e-7, against A4 3.5e-8–1.1e-7. **In TGV, (b)
  dominates A1 and A2.** In KH the absolute stop adds ≤ 4% (A2 4.45e-7 vs A3 4.28e-7 at h = 0.00479).

### (c) Fallback-piece truncation (one-step member, nominal order 4 at h)
- No per-piece error estimate is logged. The code's own model, e_piece = e_ref·(h/dt_ref)⁵ (rhem3.py:244, 1289), is built
  on the inflated first-step e_ref. Its Σ over pieces is 1e-6 to 2e-4, far above the measurement, so it is not usable as a
  budget.
- Empirical. In A3/A4 the error at T is a deterministic function of h alone (section 0 pairs). It does not depend on dt,
  start or stop. This is the signature of the fallback chain's own global error. **(c) is the dominant term at every
  all-fallback rung (TGV N20–65, KH N20–80, A3/A4).**
- Observed order in h, with arm fixed: TGV A4 p = 2.57 / 1.97 (LS 2.30, h 0.00628 → 0.00816 → 0.0102). KH A3 p = 2.44 /
  1.45 (LS 1.97). KH A4 LS 1.70. **This is not 4.** A pure h⁴ law would give 5.6× between KH h = 0.00383 and 0.0059; the
  measured ratio is 2.3×. Order reduction of the member at large h·L (diffusion number ≈ 50 per dt) is one candidate.
  Some other deterministic h-dependent term is another. It is not tested here; see 04/05.
- Even at p ≈ 2.3, h changes by only ×1.6 along the whole ladder (TGV 0.0063 → 0.0102), so err_T changes only ×3:
  3.5e-8 → 1.1e-7. This is the "flat, non-monotone" floor. Non-monotone because h jumps with the halving depth, not with N.

### (d) Start error
- The ramp is pieces dt/16, dt/16, dt/8, dt/4, dt/2, then 2×2 half-steps, all with the absolute 1e-7 stop
  (rhem3.py:1610–1634). Its error at the first grid point is large and the same for every arm. TGV N80 c = 100: 1.64 / 1.67
  / 1.66 / 1.81e-7. KH N80 c = 100: 2.2e-7 for all arms.
- At T it is forgotten. TGV's error decays ×4.3 by c = 900. Runs whose starts differ at fixed h (N20/40/80 KH; N25/50 TGV)
  agree to 0.2–0.3% at T, against 50% at c = 200. So the start's contribution to err_T is ≲ 1e-9: **negligible at T.**

### (e) Reference error
own_error_at_T (h/4 vs h/8 RK3): TGV 5.9e-12, KH 6.8e-11. That is ≤ 2e-4 of the smallest measured err_T (3.5e-8):
**negligible.**

### (f) Solver tolerance and FD noise
- In inexact mode the last pass's solve tolerance is 0.1|D_(K−1)|/(1+|u|), capped at 1e-6 (rhem3.py:229–233). Σ over pieces
  of 0.1·|D_(K−1)| gives a bound of 4e-8 to 1.2e-6 in A3/A4. But that tolerance moves with the stop, and the N25/N50 pair
  (different passes, same err_T to 0.2%) bounds its effect at T to ≲ 1e-10.
- FD J·v (ε = √eps·(1+|u|)/|v|) is deterministic, so the pairs do not exclude it. But exact-J A2 is not lower than FD A3/A4
  at the same h: KH 3.10 / 4.45 / 5.14e-7 vs A3 2.48 / 4.28 / 5.78e-7. The old exact-J job 27728303 also sat near 1e-7.
  FD noise is at most a ~10% effect: **not the floor.**

## 2. Dominant term per rung (A4; A3 same unless noted)

| N | TGV err_T (rel) | dominant | KH err_T | dominant |
|---|---|---|---|---|
| 20 | 1.07e-7 (rel 1.05e-7) | (c) pieces, h ≈ 0.0102 | 4.28e-7 | (c), h = 0.00479 |
| 25 | 6.85e-8 (4.36e-8) | (c), h = 0.00816 | 4.42e-7 | (c), h mix 0.00383/0.00767 |
| 33 | 1.81e-7 (1.08e-7) | (c), h mix 0.0062/0.0124 | 5.09e-7 | (c), h = 0.00581 |
| 40 | 1.06e-7 (6.54e-8) | (c), h ≈ 0.0102 | 1.55e-6 | **(b)**: loose relative stop on h = 0.00959 pieces (A3: 4.27e-7, (c)) |
| 50 | 6.86e-8 (4.37e-8) | (c), h = 0.00816 | 6.77e-7 | (c), h mix |
| 65 | 3.49e-8 (2.07e-8) | (c), h = 0.00628 | 5.85e-7 | (c), h = 0.0059 |
| 80 | 1.70e-7 (1.05e-7) | **(a)** formula truncation (72 formula steps) | 4.29e-7 | (c), h = 0.00479 |
| 100 | — | — | 2.80e-7 | (c), h = 0.00383, plus (a) from 6 formula steps |

A1/A2, TGV: (b) (absolute 1e-7 piece stop) dominates. (d), (e) and (f) are below 1% of err_T everywhere.

## 3. Verdict
Truncation of the order-5 formula does NOT sit below the floor. e_prev predicts it 15–1500× above the measured error for
N ≤ 65. It is absent only because no formula step is taken there. It shows at TGV N80, the only rung that ran the formula.
The floor is the fallback chain's own error at its contraction-limited piece size h. That error depends on h alone,
reproduces to 0.2–0.3% across rungs on the same h-grid, and scales as h^~2 (not h⁴). Since h hardly moves with N, the
floor is flat.
