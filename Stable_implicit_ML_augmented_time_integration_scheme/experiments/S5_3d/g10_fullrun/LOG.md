# g10_fullrun — decision log (coder + launcher, 4 Nov 2026)

Spec: experiments/S5_3d/spec/G10_LOCK_AND_FULLRUN_spec.md v1 (Sanaa approved g10 and the 4 arms). Code worktree:
scratchpad/wt_g10 (branch g10-fullrun-20261104, off 2e3e65c6 = the night commit with est_mode 'bound' and the e_ref bug fix).
Python on the laptop through `subst X:` (Windows MAX_PATH); git itself is fine.

## D0. Orientation
- Read: the spec; beat_ark3_night PLAN / LOG / RESULTS_bn (job 27859760); halves_fd_relstop RESULTS_hfr_20261103 (job
  27818706) / RESULTS_hff_20261104 (job 27843588); nn2_piecedata_3d/RESULTS_n2p (job 27794414); hfa.py, hfr.py, bn.py,
  bn_report.py, bn_probe.py, the three slurms + stage scripts; rhem3 OPTIONS / __init__ / _step_1d / _piece_eref; nnj.scheme.
- Mapping of the 7 g10 switches onto the rhem3 options at 2e3e65c6 (all exist, all tested by the night / floor-fix jobs):
  1 jf 'fd'; 2 piece_stop 'relative' + piece_eref 'capped' + piece_stop_cap 1e-7 (the bug fix; floor = S5_PIECE_FLOOR 1e-9);
  3 pred 'quintic' + pred_after_fallback 'free' (the first step after the start stays rational: rhem3 rule); 4 inexact 'on'
  (eta 0.1, cap 1e-6, floor = S5_SOLVE_TOL 1e-12); 5 skip_after_fallback 'on' (SKIP_M 4, q_hat < 0.5; a failed piece counts
  as q >= 1: rhem3 _onestep_1d / _onestep_1d_solve); 6 warm_start 'on'; 7 est_mode 'bound'.
  So g10 = hfa's bn_est options exactly (= ff_B + est 'bound').  The "unchanged from g7" items are the g7 rule set + the
  hfa wiring (halves) + the slurm env (S5_SOLVE_TOL 1e-12, S5_PIECE_FLOOR 1e-9), and are checked per row by the report.
- The arm-P weights (job 27794414): /orcd/pool/005/sanaamz/S5_3d/n2p/models/n2rt_P_pieces (path in the fetched run items),
  weights.pkl sha256 97f7069209b179e49bafe832992610dad6f82f8cb8197dafdb9681c286ef6ffc = the fetched copy and its manifest's
  weights_sha256; variant 'picard', complete, 540 MAC/pt (same arch as 66884ca4). Gated by g10.slurm (netchk: weights sha +
  manifest complete / picard / manifest sha) and again by hfa (C.load_net with the full sha).

## D1. The preset (rhem3)
- New option `preset` (None | 'g10') + `preset_override` (None | {switch: value}); `PRESETS`, `G10_SWITCHES` (number, words,
  options), `preset_switches()`. Semantics: the preset's switches WIN over every other option, explicit ones included.
  Needed because nnj.scheme passes the whole RULES_G7 set (pred 'rational') explicitly and hfa.wire_scheme passes
  warm_start 'off' explicitly; a preset that lost to those would silently not be g10. The only way to change a switch is
  preset_override (used once: the identity arm). A preset needs rules 'g7'; an orphan override is refused.
- preset None = no option touched (bit-identical: test (2), 5 toy marches vs 2e3e65c6's rhem3; the records gain two keys
  'preset' / 'preset_override' = None in scheme_options, nothing else).
- The preset holds the 7 switches only (as the spec lists them); halves / theta / q cap / floors stay the base. Not pinned in
  the preset: piece_floor / inexact constants (env-driven today; pinning would not change a number). The report checks the
  EFFECTIVE values on every row instead (floor_knobs + scheme_options + S5_SOLVE_TOL against the locked list).
- Recorded per row (hfa.arms, preset arms only): rule_preset = name, override, switches_effective (every preset key, from the
  live scheme's options), switches_by_number (1..7 with words), the scheme's own preset_record.

## D2. Driver (reuse hfa / hfr / bn; new code is the import, the identity rule, the report)
- hfa.py: arms g10_net (net = job input; arm id g10_net__w<sha8>), g10_plain, g10_id; `expected_options(spec)` = the old
  option check (base + arm options) + the preset's switches (test (4): identical to the old check for all 32 non-preset arms).
  The row's 'warm_start' / 'fallback_schedule' fields now come from it too (for the old arms the same values).
- g10.py import: byte-identical copies (bn._copy: never overwritten) of 27818706's 2 reference records, 27728303's 116 stored
  ARK3 runs, and the night job's window-2000 cold ARK3 runs that 27728303 does not have (KH 147 - 66, TGV 126 - 50 on the
  laptop copy); a night copy of a stored run must be byte-identical (else REFUSED). Window 400 and warm-400 runs are not
  imported (other window). No warm ARK3 run exists at window 2000: the warm searches run fresh.
- Identity (spec: "arm (b) with g10, minus switch 7 and the bug fix" vs 27818706's arm-4 row): arm g10_id = preset g10 +
  override {est_mode sharp, piece_eref attempt, piece_stop_cap None} = OPTS_ALL = 27818706's nn2_halves_all options (test (3)
  on the toy: bit-identical). Rungs KH N 65, TGV N 50 = job 27843588's idprev rungs (bit-equal there on afd2d2dc).
  Rule (g10.judge): hfr.compare_rows (counters, ledger, ledger_by_comp, scalars, per-step counters / pieces exact) AND
  errors BIT-equal AND the effective switches equal. Two relaxations, both listed in the record: (i) counter keys that did
  not exist at 3160b723 (n_est_bound, added 4 Nov) must be 0 and are dropped before the compare; (ii) options the stored row
  does not have (est_mode, piece_eref, piece_stop_cap) are taken at their rhem3 default = that tree's behaviour.
  GATE: a mismatch writes STOPPED_IDENTITY.txt, runs the report and stops the job (exit 7): an unproven tree is not run.
- Report (g10_report.py; the night's pricing path bn.price_row -> hfa_report.flat_run, headline = total - start): per (case,
  dt) the 4 arms side by side; net / plain at the same dt (cost headline + total, error both norms); every arm vs ARK3 cold
  and warm, each norm, exact pair only (N*, N* - 1, f-eq, ratio); records (leaf histogram + sum h^5, stop-error sums,
  inexact count + tol range, bound-estimate steps, skips, per-field errors at T); csv with every column. Checks: preset
  record = g10, locked floor knobs and options on every row (test (7): it catches bn_win's 1e-10 solve_tol and a row without
  the record), cost priced, exact N* error <= ours, identity PASS.

## D3. The night job's stage-0 bug (fixed; no probe in this job)
- bn_probe.main called H.C.device() (imports jax) before the first `import nnj` -> nnj's assert. Fix in the caller (main
  imports nnj first); nnj.py unchanged (its assert is the safety of the deterministic XLA flag; its sha stays as gated).
  Machine check (second occurrence of the jax-first class): test_g10 (8), stub jax via a meta-path finder; the old probe
  fails the same check (negative control). docs/INCIDENT_LOG.md entry written.

## D4. Stages, order, budget
- import -> identity GATE -> arms (b) 14ac168d, (a) 66884ca4, (c) 97f70692, (d) plain, each KH 100,80,65,50,40,33,25,20 +
  TGV 80,65,50,40,33,25,20 at window 2000 (= job 27818706's ladders) -> ARK3 cold rel l2, cold scheme, report -> ARK3 warm
  rel l2, warm scheme -> report. Every stage resumes on requeue (rows / matches / identity records skipped).
- GPU-h estimate (ESTIMATE from the walls of jobs 27818706 / 27728303): net arms ~21 min each over both cases at window 2000
  (27818706 arm 4: 757 + 533 s; est 'bound' saves ~20-40 %), plain ~25-40 min (27728303 plain: 1403 + 1256 s) -> arms
  ~1.5 h; identity ~5 min; cold searches mostly cached (273 runs imported; new ones only below the stored range) ~0.3 h;
  warm searches fresh, ~150-250 ARK3 runs at ~20-25 s -> ~1-1.7 h; JIT / provenance per process ~0.3 h. Total ~3-4.5
  GPU-h, inside the 11:55 limit (requeue + resume beyond it).
- Slurm: mit_preemptable, 1 L40S, --exclude=node3006, 11:55:00, --requeue + USR1 self-requeue 15 min before the limit,
  restart cap 8. Gates: 60 files (g10 + hfr + every file bn.slurm gates), the main-tree chain manifest, the 3 nets.
- Restamped: bn.slurm, hfr.slurm, hff.slurm, hfa.slurm (rhem3 / hfa / bn_probe changed; every default bit-identical).

## D5. Tests (laptop, one python process each, numpy toys; test_g10.py) — 8 / 8 pass; test_bn 8 / 8 pass
(1) preset definition / refusals; (2) g7 bit-identical to 2e3e65c6 (5 marches); (3) preset through the nnj + wiring path =
explicit switches on 2e3e65c6 (incl. a forced-fallback cell, 21 fallbacks), g10_id = arm-4 options; (4) hfa option check;
(5) import on a synthetic tree; (6) identity rule on the real 27818706 KH N 65 arm-4 row (PASS with the new zero counter;
non-zero new counter / count / 1-ulp error / switch / step counter each FAIL); (7) report on the night's TGV N 800 row
relabelled as the 4 arms (headline = total - start, ratios, exact ARK3 pair, checks); (8) import order (stub jax, negative
control); (9) gates + bash -n. Temporary artefacts: tempfile dirs, removed by the tests.

## D6. Fresh-context review (Opus subagent, read-only, diff vs 2e3e65c6) and fixes
No CRITICAL. Verified: preset precedence (RULES_G7 pred 'rational' and the wiring's warm start 'off' both lose to g10), no
false-PASS path in the identity judge, default g7 untouched, import-order fix, import folders, report keys, stage / slurm.
1. MAJOR, report had no completeness check (a failed arm / rung or an unsearched ARK3 slot would read "0 check failures").
   FIXED: every (arm, case, N) of the ladders must have a row (MISSING flagged, .error.json named); stage 6 runs the report
   with --final, which flags every completed row not searched in all 4 (norm, variant) slots. Test (7) covers both.
2. MAJOR, a stored identity verdict was reused across commits. FIXED: reuse requires the record's code_commit = this tree
   (else REFUSED, rc 2 -> the gate stops); the report flags any row whose commit is not the identity tree's.
3. MINOR, "N* - 1 breaks, N* meets" was shown as no exact pair. FIXED: accepted as exact (both measured).
4. MINOR, imported ARK3 runs were classified by folder only. FIXED: refused when the row's window_h_rk3 is not 2000, its
   ark3_variant not cold, or its reference record sha differs from the imported reference (laptop copies: all 273 pass).
5. MINOR, netchk passed a manifest without weights_sha256. Kept, explicit: present -> must equal; absent (older manifests;
   cannot be checked from the laptop) -> printed as absent; weights.pkl itself is sha-gated just above, and hfa re-checks.
6. MINOR, actions per step mixes counter and ledger. Renamed actions_per_step_approx, column "(approx.)".
7. MINOR, docstring overclaim. FIXED wording: rel l2 at T and on the grid, scheme norm at T.
8. MINOR, manifest label. FIXED: the row's own job is in the label.
9. MINOR, a requeue import collision: NOT changed (the night job has finished; a collision refuses = fails safe).
Not imported (deliberate): job 27818706's own ARK3 runs (the spec names 27728303 and the night job only).
Re-run: test_g10 8 / 8, all five slurms restamped.

## D7 (2026-11-04) deploy c44e0227 - STOPPED at dry run, NOT submitted
- Deploy OK: 357 files into ~/s5_trees/c44e0227/..., DEPLOY_COMMIT.txt = c44e02274211e3fc6ddab65a90dd71c44b1d1e89.
- Dry run (DRYRUN=1 bash g10.slurm): sha gates ok, import walk PASS, then RC=4:
  "ModuleNotFoundError: No module named 'numpy'" at integrators/scheme/rhem2.py:106 (_pf), via rhem3.py:55.
  "== STOP: the g10 preset does not load". Login-node python has no numpy (venv not active in dry run).
- No job submitted.
