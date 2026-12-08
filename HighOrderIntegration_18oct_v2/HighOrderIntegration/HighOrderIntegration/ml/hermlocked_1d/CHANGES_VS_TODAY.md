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

## Gate G1 additions (campaign spec v2, 18 Nov evening)

### Tested switch, pending Sanaa: `piece_tol` (HERM_LOCKED_1D_piece_tol_switch_20261118.md)

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | In the lock? |
|---|---|---|---|---|
| Piece accept min(1, q_k)·‖d_k‖ ≤ tol·ν: tol 1e-7 → 3e-10 (the number only; the test is unchanged) | rhem2.py:245 (start_tol 1e-7, shared) | hermlocked.py `SWITCHES`, `PIECE_TOL_SWITCH` (module top); the tolerance line of `_one_step_solve` marked `hermLOCKED[start_tol] ... [piece_tol]` | only when the switch is on | **no: tested switch, pending Sanaa.** Default off; `FLAGS_TODAY` and `FLAGS_LOCKED` leave it off; `hl_tags['flags']` lists the six lock flags only, `hl_tags['switches']` the switch |

Tests (test_hl_records_driver.py, group S): all flags off with the switch off = today bit for bit (3 toys, one with injected
rejections); the switch alone leaves the start ramp and the full steps unchanged, agrees up to the first piece's 1e-7 stop and then
goes on, and every accepted piece stops at 3e-10·ν and not before; with the lock on, the record checks read the 3e-10 piece tolerance.

### Records (R2, Section 3.2): record only, no arithmetic change

- `ml/hermlocked_1d/hl_records.py`: the per-run records of Section 9 (runs.csv, steps.csv, passes.csv, pieces.csv, start.csv; plus
  steps_ledger.csv for the ledger-sum check) with one column list per file (`SEC9`) and a definition per column (`COLUMN_DEFS`).
- No edit of hermlocked.py for the records: the recorder wraps, on one scheme instance, `_step_body`, `_one_step`, `_one_step_solve`,
  `_hl_exit` and the RunStats `begin / stop / reject`, wraps the stop rule `_stop_rule.fn`, and uses the existing record-only hook
  `opts['ramp_recorder']` (removed again at `finish()`, so the run metrics' `arm_opts_json` is unchanged).
- The lock's counters are written under scheme `hermLOCKED` (exit tests, exit rejects, steps with no e_ref, retries removed, slow passes
  ignored); the exit values T, j, k + j are recorded on every exit test (the wrapper evaluates the pure `exit_rejects` with the
  scheme's own arguments); the provenance hashes hermlocked.py and the scheme files under it (`SCHEME_FILES`).
- The fullT tracer's frame match (rhem3.py only) is not needed: the records do not use the tracer. Left as is.
- Tests (group R): records on and off give identical states, counters, ledger, bookkeeping kinds, e_log, run metrics, rules tag and
  hermLOCKED counters, on the 10 toys and the 2 injected-rejection toys, flags off and flags on (24 pairs). Group C: every Section 10
  record check passes on the 20 recorded toy runs; the exit values are on every exit test. Groups P and W: pricing algebra, CSV
  headers exactly the Section 9 lists, README coverage, provenance.

### Driver (Section 3.3): `ml/hermlocked_1d/hl_driver.py`

- Production protocol: `benchmark/protocols.py` (ramp start, constant Δt, `PR.BACKEND` = Banded), references and errors through
  `hermes_core.case_eq / errors`, headline cost through `hermes_core.price_record` (the stored campaign's own code).
- Arms: `on` (six flags on), `off` (today: identity / control); `piece_tol` only as an explicit switch. Every option of
  `REFUSED_OPTS` is refused, and so is any other option. The plan table (case, rung, arm, output folder) is written first.
- Tests (group D): 60 cells (52 + 8), fill-in rungs, short flag, plan written with no run, refusals, one toy through `run_one`.

### Statement (Section 3.4)

**The differences from today are exactly the listed changes**: the six of Sanaa's 1-D row (threshold 3e-10; retry removed; slow-pass
rule removed; exit rule with the clipped F, as built; e_ref rule; start tolerance 3e-10 with the start / piece option split), plus
record-only additions (no arithmetic change, tested bit for bit), plus the tested switch `piece_tol`, which is off by default and is
not part of the lock. R1 needs no 1-D arithmetic change: the 1-D exit target already uses the clipped F (`exit_F` = `stop_factor`
with the 0.98 cap, hermlocked.py `exit_target`), so the 1-D code is unchanged by R1 (confirmed by test (1): F clip at 0.98, T at q = 0.99).

Tests: test_hermlocked_1d.py 57/57, test_hl_records_driver.py 76/76 (laptop toys, M = 64; HL_MAIN = the production working copy).

### Section 9 names shared with the 3-D code (18 Nov, late)

- `section9.py` is the 3-D lane's file, copied verbatim (sha256 54778bd6…323e). Every 1-D file now uses exactly its names; the
  recorder translates its internal keys (`to_run`, `to_step`, `to_passes`, `to_piece`, `to_start`). The 1-D runs.csv adds three
  columns, marked ADDED: `scheme` (= hermLOCKED), `retries_removed`, `slow_passes_ignored` (spec 3.2 lock counters). The plan table
  uses the shared six columns plus 1-D ADDED columns.
- The cost parts follow the shared definitions: accepted full steps split into C_predictor / C_L_formation / C_estimate / C_passes;
  C_rejected_attempts; C_pieces; C_other = C minus the parts (0 up to rounding in 1-D, checked).
- Record only; tests 76/76 and 57/57 again.

### Predictor (evening ruling 5): rational on every full step, no change in 1-D

hermlocked.py:111 `FIXED_OPTS pred='rational'` (any other value refused, :176; `pred_given` refused, REFUSED_OPTS); :341 pmode =
'rational'; :343 forced rational again when there is no e_ref (the first step after the start and the step after a fallback);
:365 the guess is `rational_pred()`. The quintic branch (:353) and the ML branches are unreachable copies. Note: the quintic
extrapolation u_Q is still formed and charged (5 axpy + 1 scale, component 'pred', :347-348) as in today's code and in every stored
run; under the lock it is used by nothing (its only reader is the removed retry, :684). Left as built (no arithmetic change).

## Sanaa's rulings, later the evening of 18 Nov (HERM_LOCKED_rulings_20261118_evening.md, "Later the same evening")

| Item | Today (file:line) | hermLOCKED | Changed? | In the lock? |
|---|---|---|---|---|
| 1. O2: headline C = stored convention hermes_1d_v1 (estimate's E^-1 action charged); column C_estimate_Einv_1d kept | hermes_core.price_record | unchanged | no | as ruled |
| 2. B as a tested switch `budget`: 19 (default) or 13 | none (exit rule new) | hermlocked.py `SWITCHES` / `BUDGETS_ALLOWED`; `self.hl_budget`; `_hl_exit` passes it to `exit_rejects` | switch | default 19 = the present build bit for bit |
| 5. Seventh flag `no_quintic`: u_Q not formed and not charged | rhem3.py:657-658 (working copy), copied: 5 axpy + 1 scale per full-step attempt, component 'pred' | hermlocked.py:354-356, the three lines marked `hermLOCKED[no_quintic]` in `_step_core` | **yes** (flag `no_quintic`) | **yes** (in FLAGS_LOCKED). Needs no_retry (u_Q's only reader is the removed retry; refused otherwise) |

Tests (test_hl_records_driver.py): (B) budget 19 explicit = the default build bit for bit (4 toys); budget 13: every exit test rejects
exactly when k + j > 13, every Section 10 check passes with B = 13 (incl. "no full-step attempt above B + 1 passes"), at least one
reject on the toys; other values refused. (Q) lock with no_quintic on vs off: states, counters, e_log and bookkeeping identical, run
ledger differs by exactly 5 axpy + 1 scale (component 'pred') per full-step attempt (6 toys, 2 with injected rejections); all flags
off = today; no_quintic without no_retry refused. test_hermlocked_1d.py (0): 16 flagged lines replacing 9 listed originals.

Campaign (hl_job.py, mode campaign): four series, all lock flags on (incl. no_quintic), piece tolerance {1e-7, 3e-10} x B {19, 13},
one output folder per series; gates and the identity run (all flags off) once; Section 10 checks per series read the run's own B and
piece tolerance; hl_post.py at the end: exact P* per series from pieces.csv, B rule floor(median P*) - 1, the 42-run before / after
table (before side: build_before42.py -> expected/before_42.csv). NOTE_over20_correction_20261118.md corrects the lock note's
"no step above 16 passes".

**Statement:** the differences from today are exactly the listed changes: the six of the lock plus `no_quintic` (cost only: states
bit-identical), record-only code, and the tested switches `piece_tol` (off by default) and `budget` (19 by default).

## HERMES on the lock, 1-D (ruling 8 + item 9 of HERM_LOCKED_rulings_20261118_evening.md, 19 Nov)

| Item | hermLOCKED (hermlocked.py) | Changed? | Test (test_hl_records_driver.py, group N) |
|---|---|---|---|
| The net, exactly as today's 1-D HERMES | `make_hermlocked(..., net=True)` adds `HERMES_OPTS` = pass_net n2_v3_loop1, pass_stop corrected_rate, pass_gate 0.2 (arm_tree.py:70, :124-125); any other value refused; a net without net=True refused. The net path is the copied production `_step_core` (verbatim, test (0)) | arm added | all flags off + net == rhem3 with the arm's options bit for bit (3 toys without a fallback); refusals |
| Net pin | `NET_PIN`: n2_v3_loop1 weights.pt 4d4b8858…, manifest.json a01b5008… = job 1904010's pin (scripts/submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh:61-65) = mseas D/models (read 19 Nov). The job refuses other bytes. The laptop copy (d306d8f0…) is NOT that net: toy tests only | record / guard | test_hl_hermes_job (H): wrong bytes and the laptop copy refused |
| 9.2 slow-pass rule after the net removed | lock flag `no_slow_net` (in FLAGS_LOCKED): one inserted line before the post-net slow-pass branch, marked hermLOCKED[no_slow_net] | yes (HERMES only) | HERM lock with the flag on == off bit for bit |
| 9.3 exit test reads the stop rule's own rate and norm | the exit call passes (nd_t, srate) instead of (nd, rate) | no change under HERM (proved) | HERM: nd_t == |d_k| and srate == q_k bit for bit on every pass (281); HERMES: every exit test reads q_D, |D_k| |
| e_ref missing: threshold-only stop | the plain pre-test before the net runs only with an e_ref (hermLOCKED[eref] on that line) | defect fix (no e_ref before only arises under the lock) | HERMES lock toys run; every no-e_ref step ends on the threshold; Section 10 checks pass |
| Gate (i) | HERMES with the net never firing (gate closed) == the HERM lock, each of the 4 series | — | states, counters, ledger + bookkeeping, e_log identical; the run-metric fields that differ are only the arm options string and its gated-off pass count (records naming the arm) |
| Records | passes.csv ADDED net_fired, applied_update_norm, q_stop_rule, theta_eref, eps_abs; steps.csv ADDED C_step and its split (accepted attempt, rejected attempt, pieces, network), net_calls_step; runs.csv ADDED net, net_calls, net_fire_share, C_net, C_net_stored_timed | record only | records on == off with the net (flags on and off) |

Test (0) of test_hermlocked_1d.py: 18 flagged lines replacing 10 listed originals.
