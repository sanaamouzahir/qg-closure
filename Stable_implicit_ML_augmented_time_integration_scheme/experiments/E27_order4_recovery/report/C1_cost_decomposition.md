# C1 — where the cost goes on the heat-dominated gate cells, and what to fix first

Lane C1 (weekend program 2026-10-10). Data: the fetched gate entries only (results/GATE = pe_run weights + production 6c;
results/GATE_T = pe_run weights + 6c in temperature form; results/GATE_TP = pe_pfloor + T form). Code:
code/c1_decomp.py (my table, writes results/C1_decomp.json); it agrees with O1's report/GATE_cost_decomposition.md to
every printed digit (e.g. strong heater 450 h: 11.9 f/step = 3.7 + 2.7 + 5.5 in both).
All costs are measured raw f calls and measured wall seconds on the L40S (t_f = 61.5 ms on 128³, 7.1 ms on 64³).

## 1. The answer in one line

**85–99 % of our f (and 50–99 % of our wall) on the large-step heater and hot-bump cells is the RK3 start interval, not
the scheme.** Our scheme needs one earlier state u_{n−1} and its N_{n−1}. Today that state is made by M explicit RK3
steps at h_RK3 over the first interval: 3M f calls. At M = 450 that is 1350 f, while all 19 scheme steps cost 213 f.

## 2. Decomposition (T-form cells, pe_run; per scheme step unless marked)

f per scheme step = res_base + res_slope + prod1:
- res_base: one f(u) for every true residual G (pass 0 and after every pass);
- res_slope: one f(u + ε f(u)) for every true G except pass 0 (the FD quotient J f for the slope Ṅ = J f − L f; the
  pass-0 slope is extrapolated from the last two steps, reuse item 5);
- prod1: one FD chord product J_n v per inner GCRO iteration. **One chord product costs exactly 1 f** on the heaters and
  the hot bump: the second product J_n(J_n v) of the Ṅ term is lagged (reuse item 3), so prod2 = 0. On Taylor–Green
  (item 1 only) both products are formed: 2 f per inner iteration.
- predictor (exact-L SBDF2), right side, preconditioner build: **0 f** (heat CG and exact-L applications only).

| cell | steps | f total | start f (share) | scheme f | f/step = base + slope + chord | passes/step | inner its/pass | wall total s | start wall s (share) | wall/step s | f share of step wall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| strong heater 90 h | 99 | 977 | 273 (28 %) | 704 | 7.1 = 3.0 + 2.0 + 2.0 | 2.03 | 1.00 | 106.8 | 14.6 (14 %) | 0.93 | 47 % |
| strong heater 450 h | 19 | 1566 | 1353 (86 %) | 213 | 11.2 = 3.7 + 2.8 + 4.7 | 2.74 | 1.71 | 107.8 | 72.1 (67 %) | 1.88 | 37 % |
| weak heater 90 h | 29 | 528 | 273 (52 %) | 255 | 8.8 = 3.3 + 2.4 + 3.1 | 2.34 | 1.31 | 50.6 | 14.7 (29 %) | 1.24 | 44 % |
| weak heater 300 h | 8 | 1067 | 903 (85 %) | 164 | 20.5 = 5.4 + 4.5 + 10.6 | 4.38 | 2.43 | 76.6 | 48.2 (63 %) | 3.56 | 36 % |
| hot bump 500 Δt_cond | 30 | 1849 | 1503 (81 %) | 346 | 11.5 = 4.1 + 3.1 + 4.4 | 3.07 | 1.42 | 18.4 | 9.4 (51 %) | 0.30 | 27 % |
| hot bump 1000 (pe_run) | 1 (fails, pass cap) | 3051 | 3003 (98 %) | 48 | — | 10 | 2.6 | 20.5 | 18.8 (92 %) | — | — |
| hot bump 1000 (pe_pfloor, passes) | 30 | ≈3369 | 3003 (89 %) | 366 | 12.2 = 4.1 + 3.1 + 5.0 | 3.07 | 1.63 | ≈31 | 18.9 | 0.41 | 21 % |

Where the step wall goes that is not f (strong heater 90 h, per step 0.93 s): 7 f = 0.43 s; the 6c heat preconditioner
(Jacobi-CG on frozen-κ L, 5 real factors, ≈260 CG iterations/step) 0.20 s; the exact-L applications and Horner passes
the rest. At 450 h the preconditioner is 0.73 s of 1.88 s (1100 heat-CG iterations/step).

**The split's counting, checked.** Its raw f is 3 per acoustic substep (RK3 on f − f_heat); at the gate steps the
acoustic CFL allows one substep per step on the heaters and the hot bump (strong heater 450 h: 20 substeps, 60 f). Its
conduction costs no f but real wall: Jacobi-CG to 1e-10 at every SDIRK2 stage, 227 CG iterations/step at 90 h. Its wall
per step is 0.25 s (strong heater 90 h) against our 0.93 s: **3.7× per step in wall but 2.4× in f**, so equal-wall
ratios are always worse for us than equal-f ratios; both are reported below.

## 3. What the premises of the candidate list look like against the data

- "Many inner iterations remain although 6c is near-exact": **not true at the working steps.** Inner iterations per
  pass are 1.00 at 10–90 h on the strong heater (T form), 1.3 on the weak heater ≤ 100 h, 1.3–1.4 on the hot bump. Only
  450 h (1.7) and weak 300 h (2.4) carry extra iterations.
- The scheme step itself costs 7 f at its floor: 2 passes (E1 needs two passes to measure a contraction), 3 true
  residuals at 2 f each minus the extrapolated pass-0 slope, and 1 chord product per pass. Accepting after one pass is
  ruled out by the guard ‖G_k‖ ≤ 1e-3‖G0‖ at the useful steps: G1/G0 ≤ 1e-3 holds in 93–100 % of steps at 10–20 h but in
  0–5 % at 50–450 h (median 2e-3 … 7e-3), and the second update is ~0.4–1× the step's own error estimate there.

## 4. Fixes ranked by estimated gain (one change per arm; estimates from the table, before any run)

Equal-error comparator values are interpolated log-log on the split ladder of the same window (no extrapolation).

| rank | fix (one change) | estimated effect | cells it helps |
|---|---|---|---|
| **1** | **cheap starter**: make u_{n−1}, N_{n−1} from 2 f instead of 3M f (design below) | strong heater 450 h: 1566 f / 108 s → ≈226 f / 38 s (6.9× f, 2.8× wall). At equal error 7.05e-5 the split needs ≈93 f / 11.8 s ⇒ **2.4× f, 3.2× wall** (gate table today: 4.3–4.5× f, 6–9× wall). Weak heater 90 h: 528 → ≈266 f (split ≈56 f at 1.0e-4 ⇒ 4.7×, was 9.4×); weak 300 h: 1067 → ≈187 f (split ≈24 f ⇒ 7.9×, was 38×). Hot bump 500: 1849 f / 18.4 s → ≈359 f / 9.4 s; equal time 3.9× the split's f but 7.8× more accurate; at equal error (split order 1.64 on this case) ≈1.1×. Hot bump 1000 (pe_pfloor): ≈380 f vs the split's ≈400 f at equal error ⇒ **≈ break-even** | every heater / hot-bump cell with M ≳ 50; the larger M, the larger the gain |
| 2 | larger accepted steps (O2's stall2, candidate only; NOT mine to change) | useless today (the start alone is 3M f: at 1000 h it is 3003 f); after fix 1: strong heater 1000 h ≈ 9 × 12 + 2 ≈ 110 f; at its likely error (order 1: ≈1.6e-4) the split needs ≈58 f ⇒ ≈1.9× f | strong heater, weak heater 400 h |
| 3 | looser τ_in (3e-2 → 1e-1) at the large-step cells | upper bound: inner its/pass → 1 saves 0.7 × 2.74 ≈ 1.9 f/step at 450 h (−17 % of step f, −2 % of today's total), ≤ 6 f/step at weak 300 h, ≤ 1.3 f/step on the hot bump; zero at 10–90 h (already 1.0); risk: more passes | 450 h, weak 300 h, hot bump |
| 4 | heat-preconditioner CG tolerance 1e-3 → 1e-2 (wall only) | −20…−35 % of the M⁻¹ wall ⇒ −5…−15 % step wall | wall at every M |
| — | analytic heat JVP instead of FD | **≈0**: an FD chord product costs one full f; its heat part is f_heat/f = 1.6 %. Replacing only the heat part does not remove the convective f | none |
| — | chord reuse across k steps | **≈0 f**: the chord costs no f (the FD base f_n is reused); its build is 2.5 ms + exact-L setup | none worth an arm |
| — | skip the slope f | the slope f is 2 of the 7 f, but it is half of every TRUE residual, which E1 and the guard need; removing it needs item 2 (ruled OFF on heaters) | none (needs a ruling) |
| — | better predictor | heaters already sit on the 2-pass floor of E1; the hot bump (2.7–3.1 passes) would gain ≈2–3 f/step, but its start from u_n (arm ii5g) is RULED | hot bump only, needs a ruling |

**Reconciliation with O1's report/GATE_cost_equal_error.md (one implementation: code/o1_cost_equal.py).** Same
definitions: scheme-step wall = Σ step wall_s, start = total − steps; split interpolated log-log at our error. My
estimates = O1's start-excluded accounting (b) plus what a starter must add (2 f + one extra scheme step, since the
first scheme step replaces the RK3 interval): strong heater 450 h, pe_run + T form: O1 (b) 213 f / 35.6 s ⇒ 2.28× / 3.03×;
mine 226 f / 38 s ⇒ 2.4× / 3.2×. Weak heater 300 h: O1 (b) 164 f ⇒ 6.94×; mine 187 f ⇒ 7.9×. The 2.24× / 4.24× and
6.18× figures are O1's GATE_TP rows (pe_pfloor + T form), a different weight set (its wall per step is higher, §6). No
contradiction. Measured starter cells will be pushed through o1_cost_equal.py, not through my interpolation.

## 5. The starter design (rank 1) — two arms, one change each

The step is E u_{n+1} − Δt(EW_{n+1})N_{n+1} − Δt²(EW_d)Ṅ_{n+1} = P u_n + Δt(EW_n)N_n + Δt(EW_{n−1})N_{n−1}, with
N = f − Lu and Ṅ = Jf − Lf (L = exact heat Jacobian at u_n, frozen in the step). At t₀ we have u₀ and can form f₀ and
the FD quotient Jf₀ (1 f each). We then start the scheme AT t₀ (the first scheme step goes t₀ → t₀ + Δt; the window
end and step count stay as in the gate cell, one more scheme step replaces the RK3 interval).

- **TS1 — first-order Taylor history (2 f).** u_{−1} := u₀ − Δt f₀, f_{−1} := f₀ − Δt Jf₀. Then
  N_{−1} = f_{−1} − L u_{−1} = N₀ − Δt Ṅ₀ exactly: the stiff L-terms cancel identically, so nothing stiff is
  extrapolated. The defect is Δt²N̈/2 in N_{−1}, entering once with weight Δt·EW_{n−1} (x → 0 value −1/48): local error
  ≈ Δt³N̈/96 in ONE step. On order-1-limited cases (heaters, hot bump) this is below the scheme's own one-step error; on
  Taylor–Green it would cap the order at 3 (not proposed there).
- **TS2 — TS1 plus one redo of the first step (≈ 2 f + one step).** After the TS1 step gives u₁*, f₁* and Jf₁* (stored
  by the step), re-run the first step from u₀ with N̈₀Δt ≈ Ṅ₁* − Ṅ₀ (same L₀):
  u_{−1} := u₀ − Δt f₀ + (Δt/2)(f₁* − f₀), f_{−1} := f₀ − Δt Jf₀ + (Δt/2)(Jf₁* − Jf₀) ⇒
  N_{−1} = N₀ − ΔtṄ₀ + (Δt/2)(Ṅ₁* − Ṅ₀): defect O(Δt³N⃛) ⇒ local O(Δt⁴) once ⇒ compatible with global order 4.
- Not chosen: the corrected split over the first interval. Measured in E26's split entries, its one-interval error is
  far larger than our whole-window error (strong heater 450 h: 1.25e-4 after one interval vs our final 7.05e-5; hot bump
  500: 1.33e-2 vs our 5.6e-4 after step 1).
- Stability: the starter changes only the history data of one step; the step, weights, preconditioner, stop rule and
  guard are unchanged. The SBDF2 predictor sees u_{−1} with an O(Δt f₀) stiff part; it is damped by the predictor's own
  implicit solve (factor ~1/(1 + 2x/3)); the hot bump uses no predictor (u_n start). Ceilings are checked by running the
  ceiling cells (strong heater 450 h, hot bump 500/1000).

Measurement plan (per arm, against the GATE_T cell of the same M): raw f and wall split into start / steps; error at the
window end and at every checkpoint; error of the first state vs the reference; failed steps; cost at equal error vs the
split. Cells: strong heater 450 h (and 90 h), weak heater 90 h and 300 h, hot bump 500 and 1000 Δt_cond.

## 6. Wall per scheme step, split by kind of work (coordinator request 2026-10-10)

Measured unit times from the same jobs: t_f = 61.5 ms, exact L 2.33 ms (0.038 f), frozen-κ L 0.46 ms (0.0075 f) on 128³.
f = n_f·t_f; exact L = n_L·t_Lx; frozen-κ L = the heat-CG matrix-vector products n_Lk·t_Lk; Krylov linear algebra =
inner-solve wall minus its A and M⁻¹ parts (GCRO orthogonalisation, projections); other = the rest (heat-CG vector
operations, Horner sums, Python dispatch, device syncs). Shares of the step wall in brackets.

| cell (pe_run, T form) | wall/step s | f | exact L | frozen-κ L (heat CG) | Krylov lin. alg. | other |
|---|---|---|---|---|---|---|
| strong heater 90 h | 0.931 | 0.438 (47 %) | 0.118 (13 %) | 0.149 (16 %) | 0.017 (2 %) | 0.210 (23 %) |
| strong heater 450 h | 1.876 | 0.688 (37 %) | 0.196 (10 %) | 0.587 (31 %) | 0.051 (3 %) | 0.354 (19 %) |
| weak heater 90 h | 1.238 | 0.541 (44 %) | 0.153 (12 %) | 0.238 (19 %) | 0.030 (2 %) | 0.276 (22 %) |
| weak heater 300 h | 3.555 | 1.265 (36 %) | 0.380 (11 %) | 1.050 (30 %) | 0.207 (6 %) | 0.653 (18 %) |
| hot bump 500 | 0.299 | 0.082 (27 %) | 0.027 (9 %) | 0.059 (20 %) | 0.025 (9 %) | 0.106 (35 %) |
| Taylor–Green 20× | 3.655 | 1.933 (53 %) | 0.409 (11 %) | 0.556 (15 %) | 0.208 (6 %) | 0.548 (15 %) |

With pe_pfloor (GATE_TP) "other" doubles (strong heater 450 h: 1.28 s, 49 %): its preconditioner factors are not all
counted as frozen-κ L applications; the heat block is the place where pe_pfloor costs wall.

Reading: f is 37–47 % of our heater step wall; the heat block (exact L + heat CG + most of "other") is 45–60 %; GCRO
linear algebra is small (2–6 %). The split's whole step at 90 h is 0.25 s, i.e. **our f alone (0.44 s, 7 f) is already
1.75× the split's entire step.**

### Levers ranked against BOTH ratios (strong heater, start excluded, O1's equal-error table: 2.2–3× f, 4–5× wall)

| lever (one change) | f per step | wall per step | comment |
|---|---|---|---|
| cheap starter (rank 1, §5) | — | — | removes the start (start-included ratios fall to the start-excluded ones); no per-step effect |
| heat-CG tolerance 1e-3 → 1e-2 in the 6c factors | 0 | −10…−20 % (frozen-κ share 16–31 % plus its vector ops) | wall only; inner its may rise if M⁻¹ degrades (they are 1.0/pass now, so there is slack) |
| heat CG as one jitted loop (removes per-iteration Python dispatch / syncs) | 0 | up to −15…−20 % ("other" 19–23 %) | engineering, no numerics change; needs the code's CG loop checked first |
| looser τ_in | ≤ −17 % at 450 h, 0 at ≤ 90 h | ≤ −10 % at 450 h | small |
| larger steps (stall2, O2) | ≈ same per step, fewer steps | same | 1000 h ⇒ ≈1.9× f at equal error after the starter |
| one-pass acceptance (stop rule) | −43 % (7 → 4) | ≈ −35 % | blocked by the ruled guard at ≥ 50 h (G1/G0 > 1e-3); needs a ruling |

**Target check (strong heater ≤ 1× in f and wall at equal error).** It needs ≈2.2× fewer f per step and ≈4× less wall
per step at equal error. The step floor under the ruled E1 + guard is 7 f (3 residual f, 2 slope f, 2 chord products);
nothing on the list removes f from that floor except one-pass acceptance (needs a ruling) or larger steps at the same
per-step cost. With the starter, 1000 h (stall2) and both wall levers, my estimate is ≈1.9× f and ≈2.5–3× wall at equal
error. **≤ 1× is not reachable on this case with the ruled stop rule; this is a decision point for Sanaa** (it rests on
the 2-pass minimum of E1 and the guard, not on the weights).

## 7. Measured levers (running record; full tables in report/C1_starter_tables.md)

| lever (one change) | cells | result (raw f / wall s, error at the window end) | verdict |
|---|---|---|---|
| starter ts1 (2 f) vs RK3 start, pe_pfloor + T form | strong heater 450 / 90 h, weak heater 300 / 90 h | 450 h: 216 / 51.1 vs 1562 / 122.1 (error +2.1 %); 90 h: 713 / 110.7 vs 977 / 124.6 (same error); weak 300 h: 172 / 40.8 vs 1049 / 82.0 (+2.4 %); weak 90 h: 267 / 45.0 vs 524 / 57.0 (+0.7 %) | **ADOPTED for heaters** (2026-10-10) |
| starter ts1, pe_run + T form | same + strong heater 1000 h | 450 h: 228 / 38.1 (7.20e-5); 1000 h COMPLETES 164 / 33.8 (1.51e-4; RK3 start fails at step 2) | heater family = pe_run + ts1 + T form (ADOPTED) |
| starter ts2 (ts1 + redo of step 1) | strong heater 450 h | 236 / 56.3, error = ts1 (7.20e-5) | no gain over ts1 |
| starters ts1 / ts0 / tsl on the hot bump | 500, 1000 Δt_cond | all fail step 1 (floor); G0 2090 / 65044, identical for all three histories (0.069 from the RK3 state) | start layer: first Newton solve from u0 fails; ramp tsr under test |
| heat-CG tolerance 1e-3 → 1e-2 (pe_pfloor + ts1) | strong heater 450 / 90 h | 450 h: inner its 87 → 231, 216 → 372 f, 51 → 98 s; 90 h: 713 → 1001 f, 111 → 146 s; error unchanged | **REJECTED** (the block's accuracy keeps inner its at 1 per pass) |

Equal error vs the split (o1_cost_equal, start included), heater default pe_run + ts1: strong heater 2.47× f / 3.26× wall
(450 h), 3.00× / 4.32× (90 h), 2.75× / 3.84× (1000 h); weak heater 4.80× / 5.86× (90 h), 7.79× / 8.80× (300 h).

Profile of one step (pe_pfloor, strong heater 90 h, 1.09 s): heat block 0.37 s (2 applications × 0.185 s ≈ 3 f-eq each;
pe_run's block is ≈ half), two true residuals 0.31 s, G0 0.10 s, chord products + Horner 0.17 s. Residual reuse: under
E1 + item 2 off every true G is needed (G_k feeds the next pass, G_final's f and Jf are already the next step's history
and item-5 slope), so no residual can be fused or skipped without a stop-rule change.

Why the remaining heater gap is structural (estimate, before the diagnostic arm): the step's floor is 7 f (2 passes, 3
true residuals, 1 chord product per pass) + 2 heat-block applications, against the split's 3 f + conduction CG; on these
order-1 cases our error per step is only ~2× smaller than the split's, so at equal error we stay ≥ 2.3× in f. The only
lever found that changes the floor is accepting after one pass (7 → 4 f per step, step logs): a stop-rule change,
run as a DIAGNOSTIC for Sanaa (folder C1_ts1_op2, |G1| ≤ 1e-2|G0|); the skipped second update is 1–7× the step's error
estimate, so its end-error cost must be measured before any claim.
Not run, with reasons: FFT-at-mean-κ preconditioner for the frozen-κ CG (heater κ ∝ T³ varies strongly; an FFT pair in
float64 on the L40S costs about as much as 2–3 Jacobi-CG iterations, so 14–36 → ~5–10 iterations would gain ≤ 30 % of
the block ≈ ≤ 10 % of the step wall; multigrid is the robust option but a large build); CG warm starts (successive
applications act on unrelated vectors: the pass-k residuals; the Richardson correction's x0 = 0 is already optimal).
