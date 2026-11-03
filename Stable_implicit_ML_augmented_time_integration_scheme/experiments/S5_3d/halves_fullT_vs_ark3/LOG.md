# halves_fullT_vs_ark3 — LOG

Spec: experiments/S5_3d/spec/HALVES_FULLT_VS_ARK3_spec.md (v1.4 window + cost rule; v1.3 equal-error rule).
Branch halves-fullt-vs-ark3-20261102 off cf983b31 (ARK3 comparator; 42aed9cf = ft3d is an ancestor, so ft3d is in the tree).

## 1. Design (2 Nov)
- code/hfa.py: thin driver. Stages `ref`, `arms`, `ark3`, each its own interpreter, one case per process.
  - arms: nnj.run_arm inside s5_run.cell, repeats 0 (each run executed ONCE, v1.4), with the ft3d wiring
    (warm start off) + rhem3 fallback_schedule 'halves' + substep_net 'on' (a) / 'off' (c). Ladder in whole N on the
    2000·h_RK3 window (KH N 100…20, TGV 80…20), stop at the first break.
  - per-step record (record only): every attempt of every step from rhem3 `_last_st['attempts']` (rejected ones
    included, every pass incl. the rejecting pass and its tested rate) + rhem3 piece_log (arrays dropped at once) +
    counter diff + ledger. Part C lacked the rejected attempts' passes; this records them.
  - break = status not ok, non-finite state, N_t != N, not on T, or a numerical exception (ValueError incl.
    LinAlgError, FloatingPointError, ArithmeticError: type, message, time and number of observed states). Any other
    exception = a code error row (.error.json), retried once, never called a break.
  - ref: the stored E31 h/4 files are extended (never rewritten): 4 h/4 RK3 steps from the stored c_last − 1 must
    reproduce the stored c_last file bit-exactly (else refused); then h/4 to 2000, saved on the 100·h grid; h/8 from
    the same state, the h/4 − h/8 difference in both norms at every grid point (own error of the extension).
  - ark3: equal Δt (N of every arm run) + the exact integer search per completed arm run: N* meets (err ≤ e_arm),
    N* − 1 misses (or breaks), both measured; probes guided by the measured slope (never a result); one extra probe at
    N* − 2 as the local monotonicity check; a contradiction among measured runs flags non-monotone.
- code/hfa_report.py: counts × the 27564772 L40S unit-price table (ft3d.cost_of / reclass / nn_specs → cost3d), per
  run and per step (attempt vs pieces); counts f, J·f, E⁻¹ actions, shifted solves, Krylov vectors, L forms /
  refreshes, net calls + MACs; q (a3c_metrics); tables per (case, Δt); PNG + CAPTIONS.md.
- Retrained follow-up: same tree, HFA_NET / HFA_NETSHA / HFA_ARMS=nn2_halves; rows go to runs/nn2_halves__w<sha8>/,
  references, plain arm and the ARK3 cache are reused; the ark3 stage then matches the new rows.
- Deviation noted: spec 3 RK3 — job 27564772's RK3 rows end at 400·h_RK3, not at this T, so none brackets (stated).

## 2. Tests (laptop CPU, u1venv; test_hfa.py; run via a junction %TEMP%/claude/hfaj, the worktree path is > 260 chars)
Run 1: (1) plan; (2) exact search on synthetic err(N); (3) ref: toy base, bit-exact last state, extension, h/8 own
error; a 1e-15-tampered base refused; (4) arms, both, forced rejections (test opts picard_rate 0.3, max_slow 0): every
formula step recorded, rejected attempts with their passes and the rejecting pass's tested rate, halves pieces chain to
Δt, no net in the plain arm, resume skips, a wrong sha refuses; (5) ARK3 equal Δt + 4 exact matches (N* meets, N* − 1
misses, both measured), the gate refuses; (6) report: every row priced (counts × unit prices), sum checks pass, csv / md
/ png + CAPTIONS.md, a NaN row ok; (7) sha gates. All passed. Every stage in a fresh interpreter, JAX_ENABLE_X64 unset.

## 3. Review (fresh-context Opus, diff vs spec v1.4)
2 blockers + 3 majors + 10 minors (docs/INCIDENT_LOG.md 2026-11-02). Fixed: tries count error rows only; break only when
raised inside integrators/ (else a code-error row); (a) ÷ (c) per NN2 arm_id; non-monotone bracket stops and is
recorded; c 0 file = u0 check; strict file regex; exception rows carry dt / N; options required; break step index +
message; E⁻¹ action rule labelled per method; plain words for weights on the canvas; restart cap 8. Verified, not
changed: the bit-exact check (job 27564772 ref8: own h/4 from u0 = stored file, rel l2 0.0, same rk3.make_rk3 path);
e31_run_x4r2_v3.py is sha-pinned by e31ctx at import (not re-gated here). Not changed: a code-error row ends the stage
with rc 1 and is retried only on a later requeue / resubmission (no in-process retry).
Run 2 (after the fixes): full suite (1)-(7), every stage in a fresh interpreter: all passed.

## 4. Pre-launch fixes (Sanaa, from an independent audit of 7d011ec2; coordinator 2 Nov)
1. Per-attempt ledger: every full-step attempt (main, learned-start rate fallback, rule-5 retry; accepted or rejected)
   carries its own ledger, recorded directly: from the entry of rhem3 _solve_g7 (or the end of the previous attempt) to
   the end of that attempt's pass loop (its operator setup included). Report: priced per attempt; per step accepted /
   rejected attempts / pieces / rest (predictor, estimate, bookkeeping). "converged" = the pass loop returned;
   "accepted" = the step kept it (never on a fallen-back or failed step). A failing step keeps its own ledger.
2. Reference self-error over the base too: h/8 from u0 over the whole window; |h/4 − h/8| in both norms at every grid
   point (base and extension), at c_base and at T.
3. Accepted as is. 4. True contraction skipped.
5. An exception escaping the march: the row keeps the live scheme's / ARK3 instance's ledger (by key and component),
   counters, the grid errors in both norms and the CFL series so far.
6. Provenance, the approved fallback (a tree-local E31 chain is not possible without a GPU smoke: part of it is not in
   git, e.g. E19 e19_gpu.py, and it reads results data by relative path): the chain stays read from the main tree;
   code/hfa_mainchain.sha256 (21 core modules, shas read on ORCD; ORCD e16_gpu / e17_gpu differ from the laptop copies)
   is sha-checked by hfa.slurm before python starts; code/hfa_mainall.sha256 (every .py of the main tree's E*/X* code
   folders, 247, ORCD shas) is the runtime rule: a repository module loaded from outside the stamped tree must be listed
   with the same sha, else the stage is refused. json/.../provenance/<stage>.json: every loaded repository module (path,
   sha256, in-tree flag, gated sha), the main tree's JAXFLUIDS source modules (recorded), refs.json (as the runner
   resolves it: sha, keys; REFUSED if it remaps KHr_64 / TGVL_64), S5_EXPERIMENTS. base_dir asserted (DS/ref/KHr_64,
   DS/ref/TGV64). The reference record lists the sha256 of every file read (c 0, c_base − 1, c_base, grid ≤ c_base) and
   written; every later stage re-hashes them (refused on a change).
Re-review (fresh-context Opus, the fix diff): 3 majors + 6 minors. Fixed: outside-tree modules must be listed (the broad
manifest); the failing step's own ledger (it was {} -> false report check failures); fallen-back attempts never
"accepted"; rule string; ref resume needs the new fields; reference files re-hashed; md table. Not changed: a setup
that raises before its pass loop is booked into the next attempt's ledger (totals exact).

## 5. Supervisor rulings on the loosened-checks list (2 Nov) — deliberate deviations
- Deviation 1 (accepted): a repository module loaded from outside the stamped tree that hfa_mainall.sha256 does not list
  is recorded (path + sha256 in the provenance record) and WARNED, not refused (HFA_MAINALL_STRICT=1 restores the
  refusal); a listed module with a changed sha256 is always refused. Condition: the login-node dry run runs
  code/hfa_importwalk.py (no jax init: the module-level chain as `hfa.py plan`, then a static ast + PathFinder walk of
  every import, function-level ones included) and prints every unlisted / changed outside-tree module; any found are
  added to the manifest so the job runs with zero warnings.
- Deviation 2 (accepted): the laptop test gates the 21 core chain paths at the laptop's own shas (the ORCD e16_gpu /
  e17_gpu differ); the committed ORCD shas are checked by hfa.slurm's sha256sum -c, which the login-node dry run
  executes against the real ORCD files (must print the PASS line).
- Deviation 4 (tightened instead): exact attempt accounting — ledgers = attempt records + attempts refused before their
  first pass (flag refused_before_first_pass per ledger, count per step in the report); any other count is a check
  failure.
- Tightened: the tamper test requires the bit-exact refusal message; arm (a)'s test runs its gate at 0 (test only) and
  asserts NN2 ran inside at least one fallback piece; the near-tautological accepted assertion is replaced by
  "fallen back -> no attempt accepted; else the last attempt accepted and converged".
- ORCD e16 / e17 vs laptop: e16 run_entry (eid passed to guarded), e17 entries (order), recon_tests (record-only
  fields), new poly_tests, run_setup (a record-only check): none is called by the job's chain (e26 / e27 / e31 runner /
  e19). The fresh-process suite was run with the ORCD copies on the import path (overlay of the laptop main tree's
  experiments/*/code with the ORCD e16_gpu / e17_gpu).
- Re-review of the changed lines (fresh-context Opus): 2 majors in the import walk, fixed — a runtime-only name with no
  listed or in-tree file now FAILS the walk (KNOWN_UNUSED: x3r_switch, 'x3r' option only); runtime-listed candidates are
  walked and sha-checked (ambiguous names flagged); relative imports resolved; an unresolved stage module or a jax
  backend = walk failure (rc 2); hfa.slurm's dry run STOPs on rc 1 / 2; the in-tree test no longer counts a file whose
  realpath is in the main tree. Tests: strict-refusal message asserted, a changed HFA_MAINALL entry refuses without
  STRICT, earlier attempts of an accepted step never accepted / converged, the walk (rc 1 off ORCD, no jax backend).
  Notes (not changed): the rule-5 retry's Hermite predictor is booked into the retry attempt's ledger (so "rest" =
  predictor of the main attempt, estimate, bookkeeping); on a fallback the step ledger relabels "refresh" to
  "refresh_rejected" while attempt ledgers keep "refresh" (prices are per key: f-eq unaffected); dynamic loads
  (importlib of e31_run_x4r2_v3, rhem3 addon_*.py in the tree) are not static imports (known gaps, both covered: the
  first is in the core chain, the second inside the stamped tree).
- Full ORCD overlay (coordinator, 2 Nov): 23 of the 308 manifest files differ between ORCD and the laptop; all 23 ORCD
  copies fetched read-only into the overlay (overlay = ORCD for every listed file, 0 CHANGED). The walk (to a fixpoint)
  on that overlay reaches 86 listed outside-tree files; 4 of them differ: e16_gpu (run_entry only), e17_gpu (entries,
  recon_tests, new poly_tests, a record-only check in run_setup), E31 WINS/wins_arms.py (older on ORCD; imported only
  with a WINS option token, e31_run_x4r2_v3.py:2733) and E31 e31_run.py (the old runner, older on ORCD; reached only
  by the static over-approximation; the job's runner is e31_run_x4r2_v3). No changed function is on the job's call
  path. The fresh-process suite passed on the overlay.
- The halves pieces' rate threshold = 0.98: _onestep_1d_solve tests `rate > o["picard_rate"]` (rhem3.py:1087); the
  job's options are RULES_G7 (picard_rate 0.98, rhem3.py:306; merged in RHEM3.__init__ at :485; nnj.scheme starts from
  RULES_G7; this job sets only warm_start / fallback_schedule / substep_net). Recorded per row (piece_rate_threshold,
  piece_reject_rule) and in hfa_runs.csv.
- Dry run of cc220fc3 (login008): main-chain gate 21 modules sha ok; import walk 0 UNLISTED / 0 CHANGED files, but one
  runtime-only name without a listed file: x1_gcro_block (X1 x1_run.py, inside a function), reached only through E31
  WINS/wins_arms.py (option-gated import, e31_run_x4r2_v3.py:2733); absent on ORCD. Added to KNOWN_UNUSED with that
  reason; the walk STOPped the dry run as designed (rc 1 -> exit 4).
