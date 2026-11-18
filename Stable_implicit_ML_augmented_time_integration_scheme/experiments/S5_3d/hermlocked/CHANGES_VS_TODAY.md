# hermLOCKED 3-D: every rule of Sanaa's table, today against hermLOCKED

Spec: `experiments/spec/HERM_LOCKED_spec_20261118.md` (binding, not edited).

**Today** = the 3-D HERM as the cs16 sweep ran it. That is `integrators/scheme/rhem3.py` with preset g10p, rules g7.
The blob is identical on cs-20261116, benign-v1-20261118 and at the sweep commits 833a6f88 / 8d9b61a4. Line numbers below
are of that blob. The same line numbers appear in the step-by-step audit of 17 Nov.

**hermLOCKED** = `integrators/scheme/hermlocked.py` (`make`, `install`, `patch_nof_core`), on branch
hermlocked-3d-20261118, made from cs-20261116. No existing file is edited. Each change has its own flag. All flags off
reproduces rhem3 g10p bit for bit (test (2)).

## Full step

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| L: L(u_k), re-formed before every pass; r rebuilt | rhem3.py:2531-2538 (L at u_P), 3113 (re-formed at every iterate) | same code (hermlocked.py does not touch it) | no | yes |
| Predictor: quintic; rational on the first step after the start (until the pilot) | rhem3.py:2231-2302 (2233-2234 rational when e_prev is None and not after a fallback) | same code | no | yes |
| Predictor guard: replace u_P if inadmissible or ‖u_P − u_n‖ > 3‖u_n − u_(n−1)‖ + 0.5‖u_n‖; a failed quintic tries the rational first | rhem3.py:2267-2296 | same code | no | yes |
| Order of tests: non-finite, threshold accept, rate reject, θ accept, exit, cap | rhem3.py:3076-3079 / 3088-3091 (non-finite), 2999-3012 (_v3_decide: threshold, rate, θ), 3119-3121 (cap). No exit. | the same, plus the exit test inside the wrapped _v3_decide, after rhem3's three tests and before the cap: hermlocked.py:115-130 (exit_decide, hermlocked.py:77-88) | yes (exit added) | yes |
| Non-finite: ‖d_k‖, q_k or u_(k+1) not finite → reject | rhem3.py:3076-3079 (rate_nonfinite), 3088-3091 (diverged) | same code | no | yes |
| Threshold accept: ‖d_k‖ ≤ τν from k = 0, τ = 3e-10 | rhem3.py:3005, 3033 (floor = newton_tol = 3e-10, g10p rhem3.py:371-377) | same code (hermlocked.py:37 TAU = the g10p value, asserted by the test) | no | yes |
| Rate reject: q_k > 1 from k = 2 | rhem3.py:3007-3009 | same code | no | yes |
| θ accept: F(q_k)‖d_k‖ ≤ θ e_ref from k = 2 (F = fac_g7, clip 0.98) | rhem3.py:3010-3011, fac_g7 rhem3.py:703-709 | same code | no | yes |
| Carried rate c: not used | not read by _passes_v3 | same | no | yes |
| Exit rule: from k = 2, when no test decided; T = max(τν, θe_ref·(1−q)/q); j = ⌈ln(‖d_k‖/T)/ln(1/q_k)⌉; reject if k + j > 19; full steps only | none (in the 4-arm job only: experiments/S5_3d/nn2_inloop1/cs16/r4_rules.py at 631b422c) | hermlocked.py:55-130: verbatim copy of r4_rules.py passes_needed / exit_target / exit_decide / _log / install_exit_rule (the test checks the copy against that file and that file against git 631b422c); installed at hermlocked.py:248 with B = 19 (line 39) | **yes** (flag `exit_rule`) | yes, except the open point below |
| Slow-pass rule: none | none under v3 | none | no | yes |
| Cap: no decision at k = 59 → reject | rhem3.py:95 (PASS_CAP 60), 3119-3121 | same code | no | yes |
| No e_ref yet: only the threshold accepts; the exit uses T = τν | rhem3.py:3010 (θ only when e_ref exists), 3019 | same; exit_target returns floor·ν with no e_ref (hermlocked.py:69-74) | no (the exit part is new with the exit rule) | yes |

## After the step

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Accept guard: u finite, ‖u‖ ≤ 1e6(1 + ‖u_n‖), admissible; else fallback | rhem3.py:1452-1458 | same code | no | yes |
| α = −(1/36)N_(n−2) + ¼N_(n−1) + ¼N_n + ½hṄ_n − (17/36)N_(n+1) + (1/6)hṄ_(n+1) | rhem3.py:2392-2393 (alpha_parts, ALPHA3) | same code | no | yes |
| Estimate e = (3/10)h‖α‖; also record ‖h E(X)⁻¹(3/10)α‖, not used, not charged | rhem3.py:2396, 2414-2416 (bound used); exact estimate not recorded | bound unchanged; exact estimate recorded at hermlocked.py:151-210 (step record `e_exact_rec` and `sch.hl_est_log`). The ledger, counters, audit, warm-start stores, solve log and timers are restored after the action, so nothing is charged and nothing is traced. | **yes** (flag `exact_est_record`) | yes |
| e_ref ← e after every accepted full step; a fallback does not change it | rhem3.py:1468-1474 (accepted steps only), 3019 | same code (test (4) checks that fallbacks leave e_ref unchanged) | no | yes |
| Retry: none | rhem3.py:2531-2538 (one attempt, no retry) | same | no | yes |

## Fallback

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Schedule: Δt/2 + Δt/2 with HERM₁; a failed piece halves down to Δt/32; past that the run stops as failed | rhem3.py:441 (halves), 1528-1548, 1695-1705 (depth ≥ 4 → StepFail; depth 0 = Δt/2, depth 4 = Δt/32), march3.py:73-76 (run fails) | same code (hermlocked.py:42 MAX_DEPTH = 4, documented; test (4) forces a failing piece: smallest h = Δt/32, then StepFail) | **no: today's depth-4 limit already equals Δt/32** | yes |
| Piece solve: L(u_k) every pass; accept ‖d_k‖ ≤ τν; reject q_k > 1 from k = 2, 60 passes, non-finite | rhem3.py:1725 → _piece_v3 3129-3241 | same code (the exit rule is not installed on pieces: test (3)/(4)) | no | yes |
| After a fallback: the next step is a full step | rhem3.py:376 (skip_after_fallback off), 1584-1599 | same | no | yes |

## Start-up

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Ramp: Δt/16, Δt/16, Δt/8, Δt/4, Δt/2, then Δt/2 + Δt/2 twice | rhem3.py:2112-2148 | same code | no | yes |
| Sub-step solve: accept min(1, q_k)‖d_k‖ ≤ τν (was 1e-7ν) | rhem3.py:437 (START_TOL_1D 1e-7), 829 (floor_knobs start_tol), 1745, 1830 | rhem3's own option start_tol = 3e-10: hermlocked.py:220-231 (construction), 245-246 (driver-built instances). Pieces do not read it under v3 (rhem3.py:1725 returns to _piece_v3 first), so nothing is split. | **yes** (flag `start_tol`) | yes |
| Cost: excluded | rhem3.py:2127 (component "start"), nof.py:505-509 | same | no | yes |

## Changes made against Sanaa's list (3-D: "Exit rule added. Start tolerance 1e-7 → 3e-10. Exact estimate recorded")

| Her item | Flag | Made |
|---|---|---|
| Exit rule added | `exit_rule` | yes (the 4-arm job's code, B = 19, full steps) |
| Start tolerance 1e-7 → 3e-10 | `start_tol` | yes |
| Exact estimate recorded | `exact_est_record` | yes (not used, not charged) |

No other rule differs. No STOP.

## Open point for Sanaa: the exit-rule target T

The table writes T = max(τν, θ·e_ref/F(q_k)) with F(q) = q̃/(1 − q̃), q̃ = min(0.98, q). It also says "same, as run in the
4-arm job". The 4-arm job (r4_rules.exit_target) computes θ·e_ref·(1 − q)/q with the **unclipped** q.

- For q ≤ 0.98 the two are identical.
- For 0.98 < q < 1, the 4-arm T is smaller. Example at q = 0.99: 0.00101·θe_ref against the table's θe_ref/49 = 0.00204·θe_ref.
  So the 4-arm rule predicts more passes and can reject earlier.

hermLOCKED 3-D uses the 4-arm code, as the brief ordered. The table's literal version is in hermlocked.py
`exit_target_table`, for comparison only. hermLOCKED 1-D follows the table literally (clipped F), because 1-D has no
4-arm code. If Sanaa wants the two codes identical here, it is a one-line choice in either code.

## Tests

`integrators/tests/test_hermlocked.py`: 48/48 pass on the laptop. It uses the 24-point numpy toy marched by the
production march3. It covers:
- the copy of the exit-rule code;
- the pure formulas;
- flags off equal to rhem3 g10p bit for bit (4 runs, with and without injected rejections, plus the pass_hook event stream);
- each flag alone;
- the table rules (test timing per pass, e_ref under fallbacks, piece depth Δt/32 then StepFail, start tolerance at every
  ramp solve).

The recorded exact estimate equals, to the last bit, the e of the same first step under est_mode 'sharp'.
