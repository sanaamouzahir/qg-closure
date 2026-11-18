# hermLOCKED 1-D: every rule of Sanaa's table, today against hermLOCKED

Spec: `Stable_implicit_ML_augmented_time_integration_scheme/experiments/spec/HERM_LOCKED_spec_20261118.md` (binding, not edited).

**Today** = the locked 1-D HERM: the uncommitted working copy of `integrators/sanaa/rhem3.py` (sha256 8ff1e020…) and
`integrators/sanaa/rhem2.py` (sha256 45a5994e…), rules g7 + NaN guard, run through `ml/hermes_1d_rerun/hermes_scheme.py`
(RHEM3Halves). Line numbers below are of those files.

**hermLOCKED** = `integrators/sanaa/hermlocked.py` (class RHEM3HermLocked, `make_hermlocked`). Each change has its own flag.
All flags off reproduces today bit for bit (test (2)). Line numbers below are of hermlocked.py.

Paths are relative to `HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/`.

## Full step

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| L: L(u_k), re-formed before every pass; r rebuilt | rhem3.py:981 (setup(L(u)) after each pass), 1003 (L at u_P before pass 0) | hermlocked.py:668, 690 (copied) | no | yes |
| Predictor: rational, L at u_n | rhem3.py:636-650, 653, 675 | hermlocked.py:319-333, 336, 358 (copied) | no | yes |
| Predictor guard: inadmissible or ‖u_P − u_n‖ > 3‖u_n − u_(n−1)‖ + 0.5‖u_n‖ → 2u_n − u_(n−1), else u_n | rhem3.py:676-687 | hermlocked.py:359-370 (copied) | no | yes |
| Order of tests: non-finite, rate reject, accept (θ or threshold), exit, cap | rhem3.py:735/758/795 (non-finite), 778 (rate), 779-782 (slow), 915/966 (non-finite), 972-974 (accept), 983 (cap). No exit. | hermlocked.py:419/442/480 (non-finite), 462 (rate), 600/651 (non-finite), 658-660 (accept), 666 (exit), 670 (cap) | yes (exit added; slow removed) | yes |
| Non-finite: ‖d_k‖, q_k or u_(k+1) not finite → reject | rhem3.py:723-727 (_fin), 735, 758, 795, 915, 925, 966 | hermlocked.py:407-411, 419, 442, 480, 600, 610, 651 (copied) | no | yes |
| Threshold accept: ‖d_k‖ ≤ τν from k = 0, τ = 3e-10 | rhem3.py:702 (tol = newton_tol, default **1e-9**), 720 (ntol = tol·ν), 945, 973 | hermlocked.py:386 (`TAU` = 3e-10, line 88), 404, 630, 659 | **yes** (flag `threshold`) | yes |
| Rate reject: q_k > 1, from k = 1 | rhem3.py:733 (rho = 0 at k = 0), 769, 778 | hermlocked.py:417, 453, 462 (copied) | no | yes |
| θ accept: F(q_k)·‖d_k‖ ≤ θ·e_ref, from k = 0, q_0 = min(1, c) | rhem3.py:792 (q_0 = min(1, crate_p)), 922-924 (rule, stop_factor rhem3.py:150-159), 973 | hermlocked.py:477, 606-608, 658-659 (with an e_ref: today's test exactly) | no (only guarded for "no e_ref", see that row) | yes |
| Carried rate c: c = 1 at the run start; at pass 1, c ← max(0.3c, q_1) | rhem2.py:119; rhem3.py:951-952 | rhem2.py:119 (inherited); hermlocked.py:636-637 (copied) | no | yes |
| Exit rule: from k = 2, T = max(τν, θe_ref/F(q_k)), j = ⌈ln(‖d_k‖/T)/ln(1/q_k)⌉, reject if k + j > 19 | none | hermlocked.py:110-145 (exit_F, exit_target, exit_passes_needed, exit_rejects; F clipped at 0.98), 190-198 (_hl_exit), 666 (call after the accept tests) | **yes** (flag `exit_rule`) | yes |
| Slow-pass rule: removed | rhem3.py:779-782 (rate in (0.98, 1] counted; the 4th rejects) | hermlocked.py:463 (flag on: nothing happens; 464-467 today's code when off) | **yes** (flag `no_slow`) | yes |
| Cap: no decision at k = 59 → reject | rhem3.py:728, 983 | hermlocked.py:412, 670 (copied) | no | yes |
| No e_ref yet: only the threshold accepts; exit uses T = τν | rhem3.py:692-699 (estimate made at the predictor instead), 716 (no estimate → Newton solver) | hermlocked.py:375 (no estimate at the predictor), 384 (pass loop runs), 658 (θ test only with an e_ref), 115-121 (T = τν without e_ref) | **yes** (flag `eref`) | yes |

## After the step

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Accept guard: u finite, ‖u‖ ≤ 1e6(1 + ‖u_n‖), admissible; else fallback | hermes_scheme.py:50-54 | hermlocked.py:1003-1007 (copied) | no | yes |
| α = −(1/36)N_(n−2) + ¼N_(n−1) + ¼N_n + ½hṄ_n − (17/36)N_(n+1) + (1/6)hṄ_(n+1) | rhem3.py:1046-1048 (ALPHA3, coefficients.py) | hermlocked.py:734-736 (copied) | no | yes |
| Estimate e = ‖h·E(X)⁻¹·(3/10)·α‖ | rhem3.py:1073-1075 (EWom = [0.3], coefficients.py:187) | hermlocked.py:761-763 (copied) | no | yes |
| e_ref ← e after every accepted full step; a fallback does not change it | rhem3.py:1075 (set); hermes_scheme.py:70 (**reset to None after a fallback**) | hermlocked.py:763 (set); 1000 (saved before the step), 1022 (restored after a fallback) | **yes** (flag `eref`) | yes |
| Retry: none | rhem3.py:985-998, 1008 (rule-5 retry from u_Q / u_H) | hermlocked.py:695 (flag on: re-raise → fallback) | **yes** (flag `no_retry`) | yes |

## Fallback

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Schedule: Δt/2 + Δt/2 with HERM₁; a failed piece halves, down to Δt/32; past that the run stops as failed | hermes_scheme.py:21, 62; rhem2.py:166 (depth ≥ 4 raises: depth 0 = Δt/2 … depth 4 = Δt/32) | hermlocked.py:1015, 1027-1028; 815 (copied) | no (today's depth limit already = Δt/32) | yes |
| Piece solve: L at u₀; refresh after pass 0 and after q > 0.2, ≤ 3 times; accept min(1,q)‖d‖ ≤ 1e-7ν, q_0 = 1; reject q > 0.98 after the 3 refreshes, 60 passes, non-finite | rhem2.py:207, 245 (tol), 251, 254, 257-262, 270-276 | hermlocked.py:859, 897 (pieces: `opts start_tol` default 1e-7; the option is refused, so 1e-7), 904, 910-916, 923-929 (copied) | no | yes |
| After a fallback: the next step is a full step | hermes_scheme.py:70 (no skip) | hermlocked.py:1022-1024 | no | yes |

## Start-up

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Ramp: level 1 Δt/16, Δt/16, Δt/8, Δt/4, Δt/2; levels 2 and 3: Δt/2 + Δt/2 | rhem3.py:552-554; rhem2.py:285-288, 304, 327-335 | hermlocked.py:232-236, 939-942, 958, 981-989 (copied) | no | yes |
| Sub-step solve: accept min(1,q)‖d‖ ≤ τν (was 1e-7ν) | rhem2.py:245 (start_tol 1e-7, **shared with the pieces**), 271 | hermlocked.py:897 (ramp: START_TOL_LOCKED = 3e-10, line 92; pieces keep 1e-7), 924 | **yes** (flag `start_tol`; the shared option is split) | yes |
| Cost: excluded | base.py:242 (component 'start') | inherited | no | yes |

## Changes made against Sanaa's list (1-D: "Threshold 1e-9 → 3e-10. Retry removed. Slow-pass rule removed. Exit rule added. e_ref rule. Start tolerance 1e-7 → 3e-10")

| Her item | Flag | Made |
|---|---|---|
| Threshold 1e-9 → 3e-10 | `threshold` | yes |
| Retry removed | `no_retry` | yes |
| Slow-pass rule removed | `no_slow` | yes |
| Exit rule added | `exit_rule` | yes |
| e_ref rule | `eref` | yes |
| Start tolerance 1e-7 → 3e-10 (ramp only; pieces 1e-7) | `start_tol` | yes |

No other rule differs. No STOP.

## Notes for Sanaa

1. **Predictor-fallback trigger on first steps.** Today, a step entered without an estimate first makes one at the
   predictor; such a step then also has the trigger "rate > max(0.98, 2c) → reject" (rhem3.py:777, `fb_on_switch`).
   Under the e_ref rule there is no estimate at the predictor, so this trigger never arms. A threshold-only step then
   rejects only on rate > 1, as the table says. This is part of the e_ref change, not a separate change.
2. **Exit target uses the clipped F.** T = max(τν, θe_ref/F(q)) with F(q) = q̃/(1 − q̃), q̃ = min(0.98, q), as the table
   writes it. The 3-D 4-arm job computed θe_ref(1 − q)/q **without** the clip. The two differ only for q in (0.98, 1).
   See the 3-D CHANGES_VS_TODAY.md.
3. **Toy observation (not a run):** on the coarse steep toy (F3, M = 64, 16 steps) today's steps take 32–44 passes.
   The exit rule rejects 13 of them there. On the toys whose steps take ≤ 13 passes, it never rejected.
4. **Bookkeeping kinds.** The ledger labels bookkeeping by reading the calling line, but only inside a file named
   rhem3.py. hermlocked.py applies the same text rule itself (hermlocked.py `_hl_site_kind`). Without it, the costs
   would still match, but the bookkeeping labels would not.

## Tests

`ml/hermlocked_1d/test_hermlocked_1d.py`: 57/57 pass on the laptop (toys M = 64, seconds each). It covers:
- the copy against the working copy, line by line;
- flags off equal to today bit for bit (10 toys plus 2 with injected rejections);
- one flag at a time;
- the rules of the table;
- git HEAD anchoring.

## Record-only guard (no arithmetic change)

The record hook `pass_trace` wrote θ·e_ref. On a threshold-only step there is no e_ref, so that line would crash.
It now writes NaN there (hermlocked.py, the line marked `hermLOCKED[eref]: record only`). `evaluate._attach_trace` sets this
hook after construction.
