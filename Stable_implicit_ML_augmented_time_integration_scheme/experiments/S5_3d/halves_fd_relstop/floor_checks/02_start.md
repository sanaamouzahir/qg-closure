# Floor check 02: the start phase

Candidate: the start that builds the three-level history sets the flat error floor at T.
Code: commit 3160b723, integrators/scheme/rhem3.py. Data: ORCD run_hfr (job 27818706) and run_hfa (job 27728303), json/*/runs/<arm>/*.json, read-only.

## Verdict: PARTIAL
- The start leaves about 1e-7 relative error at its end. That is the size of the floor, and it does not depend on Δt.
- In TGV that error is damped away: it falls to 1–2e-8 by mid-window. The error at T then comes back from later in the run. In TGV the start is not what sets err_T.
- In KH (arms 3 and 4) the damped remainder stays flat to T. err_T is then about 0.35 × the error just after the start. There the floor is set in the first part of the window: the start plus the first few steps. The rows cannot tell those two apart.

## 1. What the code does
- Driver: march3.py:47–48. With start 'ramp1d' it calls `start_ramp1d(u, t, dt)`.
- `start_ramp1d` (rhem3.py:1610–1645) works like this:
  - Five one-step-member pieces of size Δt/16, Δt/16, Δt/8, Δt/4, Δt/2 take u from t0 to t0 + Δt (lines 1621–1624).
  - Then two macro steps, each made of two Δt/2 pieces, give the levels t0 + 2Δt and t0 + 3Δt (lines 1626–1632).
  - That is 9 pieces in total. The history is (u(t0+Δt), u(t0+2Δt), u(t0+3Δt)). The first three-step step comes after that.
- Piece formula (rhem3.py:417–422, `one_step_1d`): a Padé (2,3) denominator. The order conditions are imposed for k < 4 (order=4). So each piece has local error O(h⁵) and is order 4 (comment at line 244: "local error of the order-4 one-step member ~ h^5").
- Piece solve (`_onestep_1d_solve`, rhem3.py:1254–1375):
  - The guess is Taylor-2 or rational (lines 1544–1553).
  - Then Picard passes u ← u − G(u). L is refreshed on pass 0 and whenever the rate is above 0.2, at most 3 times.
  - Stop (line 1346): min(1, rate)·‖D_k‖ ≤ 1e-7·(1 + ‖u^P‖), with START_TOL_1D = 1e-7 (line 276).
  - Hard limits: 60 passes, and a rate above picard_rate after 3 refreshes. Either one halves the piece (`_onestep_1d`, lines 1229–1252), at most 4 halvings.
  - The start always keeps this absolute rule. It never uses piece_stop 'relative' (lines 1283–1285, option text line 213), the net (line 1276) or the inexact solves (line 223, S5_SOLVE_TOL).
- The norm ‖·‖ is the scheme norm: an RMS with field-max weights w_i = 1/(s_i·√(5·ncell)), where s_i = max|u0,i| (jaxfluids_heat.py:54–56, 127). So ‖u‖ ≤ 1 and the tolerance is 1e-7 to 2e-7 per piece. In effect it is a relative tolerance of about 1e-7.
- Since rate ≤ 1 at the stop, the iteration error left in a piece is about q·‖D‖/(1 − q) ≤ tol/(1 − q). Here q is the contraction rate.

## 2. What the rows record about the start
- `starts` holds only `{"kind": "start_ramp1d", "status": "accepted"}`. part, stop, n_corr and G_final are all None. There is no start error, no pass count and no stop value.
- The start error is NOT RECORDED.
- What is recorded:
  - `ledger_by_comp.start`. Example, arm 4 TGV N80: f 28, solve_r 16. So 9 pieces take 16 passes, about 1.8 passes per piece. At N20 it is f 548 and solve_r 506, so many halvings.
  - `counters.n_rampsteps`.
  - `n_starthalve`. This counter is shared with the fallback pieces (line 1250), so it cannot be used to count start halvings.
- The best proxy is the error series `errors_rel_l2[c]` at the first checkpoint c ≥ 3M, where c is in RK3 steps h and the start ends at c = 3M. At N20 (M = 100), c = 300 is exactly the end of the start.

## 3. Error just after the start vs error at T (relative ℓ2, job 27818706)
| arm, case | N | first c ≥ 3M | err there | err_T |
|---|---|---|---|---|
| arm 4 TGV | 20 | 300 (= start end) | 1.52e-7 | 6.59e-8 |
| arm 4 TGV | 25 | 400 | 2.02e-8 | 4.36e-8 |
| arm 4 TGV | 40 | 200 | 7.38e-8 | 6.54e-8 |
| arm 4 TGV | 50 | 200 | 4.16e-8 | 4.37e-8 |
| arm 4 TGV | 65 | 400 | 1.81e-8 | 2.07e-8 |
| arm 4 TGV | 80 | 100 | 1.23e-7 | 1.05e-7 |
| arm 4 KH | 20 | 300 (= start end) | 1.15e-7 | 4.08e-8 |
| arm 4 KH | 80 | 100 | 8.78e-8 | 3.88e-8 |
| arm 4 KH | 100 | 100 | 9.25e-8 | 2.73e-8 |
| arms 1, 2 TGV | 20 | 300 (= start end) | 9.56e-8 | 4.91e-7 / 5.67e-8 |

(N33: M = 60.6, so only c = 2000 is stored. No post-start point exists.)

- **Δt dependence.** Arm 4 TGV, N20 against N80: Δt is 4× larger, yet the post-start error is 1.52e-7 against 1.23e-7, a factor 1.2. If the start's truncation error dominated, the difference would be about 4⁵ ≈ 1000×, since a fixed number of pieces each have local error ∝ h⁵. So what the start leaves is set by the tolerance, not by truncation. It is about the same for every N. This part of the hypothesis holds.
- **Correlation.** The log-correlation of (post-start, T) over all 52 completed rel_l2 rows is 0.64. By arm and case it ranges from 0.85 (arm 4 TGV) down to 0.00 (arm 2 TGV) and 0.23 (arm 4 KH, rel_l2). n = 6–7 per group, so this is weak evidence.

## 4. How it propagates (time series, arm 4)
- **TGV.** The start's error decays:
  - N80: 1.23e-7 (c = 100), 4.0e-8 (c = 600), 2.3e-8 (c = 1000).
  - N20: 1.52e-7 (c = 300), then 2.7e-8 after ONE macro step (c = 400).
  - The decay is faster at large Δt. This fits error left in stiff, strongly damped modes that the implicit step damps more per step at larger Δt.
  - The error then grows again late in the window, at the same c for different N. N20 and N40 both go to 3.4e-8 at c = 1300, 4.4e-8 at c = 1800, 6.4e-8 at c = 1900 and 6.6e-8 / 6.5e-8 at T. Their starts left different errors (2.7e-8 and 3.9e-8 at c = 400).
  - So err_T in TGV is a late part that does not depend on Δt. It is not inherited from the start. Its source belongs to another candidate: it is common across Δt, so look at the reference and the initial condition.
- **KH.**
  - N80: the error decays from 8.8e-8 to 3.7e-8 by c = 400, then stays flat to 3.9e-8 at c = 2000. That is 64 steps that add less than 2e-9.
  - N100: 2.5e-8 from c = 800, then 2.7e-8 at T.
  - N20: 3.8–4.1e-8 from c = 1100 on.
  - The floor is fixed early, in the start plus the first ~10–30 steps, and carried unchanged to T. With no start-only record, the two parts cannot be separated. The exception is N20, where c = 300 is the start end and the error there is 1.15e-7 → 4.1e-8 at T.
- **Growth factor err_T / err_after_start.** Median log₁₀ ratio, rel_l2: TGV +0.02, KH −0.45. So G ≈ 1 in TGV, but only because the late regrowth roughly offsets the early decay. In KH, G ≈ 0.35.
- **Different norms.** In KH the scheme-norm error rises (arm 4 N80: 2.2e-7 → 4.3e-7) while rel_l2 falls. The scheme norm weights each field by 1/max, so small fields count for more. This is a different population, not a contradiction.
- **Arm 2 (plain Picard) TGV.** Its error swings between about 5.7e-8 and 2e-7 at every checkpoint, with no decay after the start. That looks like a tolerance level of about 1e-7 at every step, not a start effect.

## 5. Analytic estimate (start error not recorded)
- e_start ≲ tol × n_pieces × G = 1e-7·(1 + ‖u‖) × 9 × G.
  - ‖u‖ ≤ 1 in the scheme norm, so tol ≤ 2e-7.
  - n_pieces = 9 without halvings, more at N20 (start ledger 506 solves).
  - The bound is about 1.8e-6·G.
- Observed at the start end (N20, scheme norm): 1.15e-7 (TGV, arms 3/4), 7.9e-8 (TGV, arms 1/2), 2.65e-7 (KH, arms 3/4), 3.85e-7 (KH, arms 1/2).
  - That is 0.5–2 × one tol, well inside the 9 × tol bound. Pieces stop below tol and errors partly cancel.
- Same start formula but different arms: 7.9e-8 against 1.15e-7 (TGV N20). The non-truncation part of the start's own error is therefore at least 4e-8, consistent with the tolerance. Caveat: the start ledgers differ (503 against 548 f), so the halving schedules may differ too.

## 6. What would settle it (not run: no submissions)
- Record the start error: error at c = 3M against the reference for every N, and the last min(1, q)·‖D‖ and q of each of the 9 pieces.
- One test run with START_TOL_1D = 1e-10. If err_T in KH drops about 10×, the start is confirmed as the KH floor. If TGV's err_T does not change, the start is ruled out for TGV.
