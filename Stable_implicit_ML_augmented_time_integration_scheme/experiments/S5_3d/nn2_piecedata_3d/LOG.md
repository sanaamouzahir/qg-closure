# NN2 piece data (halves) + arm P (+ arm B if skipped) + coverage, one job -- LOG

Spec: experiments/S5_3d/spec/NN2_PIECE_DATA_ARMP_spec.md v1 (2 Nov 2026, binding); the plan it implements:
experiments/S5_3d/nn2_retrain_3d/PLAN_better_arms_and_piece_data_20261102.md. Branch n2-piecedata-armP-20261102 off
203d8e32 (the halves retrain; it already contains the halves / substep_net code of cf983b31 via merge 3a758d8f).
Code: ml3d/g7/n2p.py (campaign), small switches in ml3d/g7/data.py (piece_rule), ml3d/g7/n2rt.py (load_pool source hook,
row labels, arm name BP), experiments/S5_3d/nn2_retrain_3d/code/n2rt_halves.py (arm BP, reused arms, provenance hook).
Job: n2p.slurm + code/n2p_stages.sh + code/n2p_stamp.py; provenance: code/n2p_mainchain.sha256, code/n2p_mainall.sha256,
code/n2p_importwalk.py. Tests: code/test_n2p.py.

## 1. Decisions (each open to the supervisor; D-numbers are referenced in the code)

- **D1 data (spec 1).** Three in-loop splits (66884ca4 in the full-step attempt AND in every piece; gate q > 0.2; halves
  fallback, depth <= 4, no ramp): trainph_loop (KH dU0.9333, dU1.067 r3-r5; TGV V00.325, V00.375 r3-r4: 10 runs),
  valph_loop (KH dU0.88 r3-r5, TGV V00.38 r3-r4: 5 runs) = the retrain's 15 runs, piece records only (no three-step
  draw); covx_loop (coverage, D8). New root /orcd/pool/005/sanaamz/S5_3d/n2p/records: nothing is written into
  27703749's roots. An in-loop-only split has no base split to continue the generator chain from: its chain starts at
  SEED (the `from` field says so); the piece draw has its own generator (SEED, crc32(run key + '/n2p')).
- **D2 piece records.** The recorder (piece_extras) tags every one-step row with its solve's pass count P (ALL passes,
  before the kmax-20 cut), a solve id and the solve's accepted flag; arrays are written only for eligible rows. Eligible
  = a halves FALLBACK piece with P >= 3 and 1 <= k <= P - 1. The spec's "1 <= k <= P - 2 (and the last after polish)" is
  read as: k = P - 1 is excluded under the raw proxy u_P (a self-label) and is admitted here because every target is a
  polished or a Newton root, never u_P. Draw: pieces grouped by (time third of the piece start, size h / dt), strata in
  order, round robin, one piece per stratum per round, <= 2 passes per piece (random), <= 36 per run. Channels = the
  full-step records' (u, un = the piece start, dup, dup_prev, kappa, D_(k-1), q_in; arm A and arm B inputs) + piece size
  h / dt, depth (rhem3 _pdepth: the dt/2 halves are depth 0), P, target kind, the polish series.
- **D3 polish (record only).** After the march (the target stage of the data lane: the march never sees it; tested bit
  for bit, test (2)), from the converged piece's end state u_P: u_(j+1) = u_j - G1(u_j), G1 = rhem3.onestep_full_ops
  (L re-formed at every iterate: the plan's "L refresh every pass", the same equation whose root the data lane's Newton
  target solves), uncounted. rho_j = |d_j| / |d_(j-1)|, est_j = |d_j| / (1 - rho_j), est at u_P = |d_0| / (1 - rho_1).
  Stop: rho_j < 0.9 and est_j <= 0.01 est_0 -> u_pol = u_j + d_j. Give up: rho_j > 0.98 (NaN = give up), 40 passes, or a
  non-finite value: the piece's records are kept with NO target key (L010), counted (stats_piece polish_reasons). Label
  y = (u_pol - u_k - d_k) / s through train.n2_record (the stored root is `ustar` with target_kind 'polish'; e_k and
  q_exact are against it, so n2rt.validate's identity check holds).
- **D4 failed pieces.** The Newton root of the piece's one-step equation (data.ustar_of, full-Jacobian NK from the piece's
  predictor uP, as every data-lane target, ruling c), record only; budget 0.5 GPU-h = 1800 s over the job, kept in
  <root>/_n2p_ledger.json (seconds per run; a rerun of a run replaces its own entry). Budget spent or no convergence = no
  target (counted). target_kind 'newton'.
- **D5 audit (pre-registered, spec decision (d)).** On each held-out run the first 4 polished pieces of the draw (in pick
  order) also get a Newton root (<= 20 pieces, <= 40 records); r = |u_pol - u*| / |u* - u_k - d_k| (scheme norm) per
  record. PASS iff >= 10 audited records and r <= 0.02 on >= 90 % of them (spec: over the audited records; the per-cell
  table is reported); an audited record whose Newton root did not converge counts as a failure (L026). FAIL = arms P and
  BP are not trained (STOP arm P, report); the job goes on (B if due, costing, report). Consistency line (L003): the
  measured root gap / (rho x est at the polish stop), median (~1 = the polish error estimate is right).
- **D6 arms (spec 2).** P = arm A's pool (27703749: old train + train_loop kmax 6, trainx + trainx_loop kmax 20) + the
  piece records (trainph_loop) + the coverage records (covx_loop three-step + pieces); 23 inputs, A's recipe (warm
  66884ca4, lr 2e-3 / 3, 20 epochs, StepLR x0.3 / 6, batch 32, weight min(1, max(q, 1e-2))), early stopping on the old
  val + val_loop records only. **Bundled change, declared:** P adds two data sets at once (pieces + coverage), as the spec
  orders; no ablation (pieces only) is scheduled in this job -- flagged. B (only if 27703749's gate_after_A.json has ok
  False) = A's pool with the 12 extra inputs, aux constants = A's population (= 27703749's pool.json, asserted). BP = B's
  inputs + P's records (one change vs B; one change vs P); trained only when B is (reading of "and also B+P" inside the
  B clause). If 27703749 trained B, it is reused in the report (read only), not retrained. Every arm: step-0 equality
  exact (n2rt.step0_assert) on 8 records (piece val first). The base pool is checked against 27703749's stored
  train/pool.json (records per group + aux constants; L008): a mismatch STOPs.
- **D7 validation = diagnostic (no gate).** n2rt.validate tables (old + new val; the held-out pieces apart), the HOT
  check, and diagnostic_arm_<X>.json / .md: population = passes where the net is called (pieces k >= 1 and min(1, q_in) >
  0.2; full steps the stored q_phi > 0.2), cells (case, dt) [+ h / dt for pieces], 'k <= 3' and 'all k in accepting
  cells' (a cell is accepting when >= half of its attempts are accepted -- the coder's operationalisation of "cells whose
  attempts are accepted"); paired EV and mean true contraction of the arm and 66884ca4 on the same records, dEV / d rho
  with 90 % cluster-bootstrap intervals over whole attempts (2000 resamples, seed 0); a cell counts only with >= 20
  records from >= 5 attempts (else 'undecidable'). Plots: EV vs k per held-out cell (PNG, captions file).
- **D8 coverage (spec 1, approx 2.5 GPU-h).** covx_loop, in-loop, halves, three-step records (the retrain's in-loop
  q-quota draw, 18 per run, kmax 20, Newton targets) + piece records: the KH LHS point with the lowest kappa0 near the
  KHr Mach, KH_dU1.2_a0.025_k0.0004668 (Pe 0.226; the train points have kappa0 3.5e-3 / 4.9e-3), at r4 (CFL 1.5, the
  middle of the KH costing cells 1.22-1.96); KH CFL 0.98 (new rung r6) on the two KH train points; TGV CFL 0.88 (r5) and
  1.41 (r6) on the two TGV train points: 7 runs. **Deviations flagged:** 7 runs (the plan's 6) ~2.9 GPU-h; the new point's
  dt / h_RK3 is NOT measured on the laptop (it is recorded in the run's meta, rung M_rk3): if it is far from 20-40 the
  supervisor may swap the point (one constant, COV_NEW_POINT). The extra rungs are appended after the retrain's
  (data.EXTRA_CFL KH (1.2, 1.5, 1.95, 0.98), TGV (1.1, 1.75, 0.88, 1.41)): r3-r5 are unchanged.
- **D9 costing / report (spec 3).** n2rt_halves measure (27703749's procedure: job 27483236's recorded march with 66884ca4,
  every formula step replayed as paid from the same state, the arm's net in the attempt and in every piece) for this
  job's trained arms only (rtP / rtB / rtBP_halves_subnet); report = part C's tables + the pre-registered accept rule
  (cost < plain_halves AND < nn2_halves_subnet in >= 4 of 8 cells, error <= 1.5x each, same steps, every step
  completed) with rtA_halves_subnet and anderson_halves (and rtB if 27703749 trained it) read from 27703749's
  cost_halves (n2rt_halves --reuse / --reuse-arms, read only) and the reference arms from part C (27632634).
- **D10 provenance (as the full-run job).** n2p_mainchain.sha256: 36 main-tree modules the job's chain can load from
  $MAIN/experiments (the import walk + the full-run job's 21 + E6_scheme_ml_free/code, shas READ ON ORCD 2 Nov);
  sha256sum -c before python starts (STOP on a difference). n2p_mainall.sha256: every .py under experiments/*/code on
  ORCD (313, depth <= 5, S5_3d excluded: shipped in the tree). Runtime: every n2p command and n2rt_halves measure /
  report write json/provenance/<stage>.json (every loaded repository module, path, sha256, in-tree flag, gated sha); a
  listed module with another sha256 exits 4; an unlisted outside-tree module is recorded and warned (N2P_MAINALL_STRICT=1
  refuses; the full-run job's ruling). The login-node dry run runs n2p_importwalk.py (no jax init).
- **D11 ordering.** The slurm STOPs if `squeue -j 27703749` still lists the job, or 27703749's pool.json, gate file,
  train marker or its 82 halves items of rtA / anderson are missing (the dry run reports them without stopping).

## 2. Switches (off = as before; tested bit for bit vs 203d8e32, test (1))
- data.generate_run(piece_rule=None), Recorder(piece_extras=None): exactly the old recorder / draw / files / meta (the 5
  new meta keys are None / 0 / []).
- n2rt.load_pool(src_of=None): the old sources; the extra row labels are read by n2p only.
- n2rt_halves: arm BP added to the table; --reuse / --reuse-arms absent = the old report; the provenance hook only with
  N2P_PROV_OUT set.

## 3. Laptop environment note
The worktree path is longer than MAX_PATH: tests run through the junction %TEMP%/claude/n2p (removed at the end). The
ORCD overlay: %TEMP%/claude/n2p_orcd_ovl holds the 29 main-tree code files whose ORCD sha differs from the laptop's
(fetched read-only, sha-verified against the ORCD listing); test_n2p builds an overlay of the laptop main tree's
experiments/ (junctions + those files) and runs every stage with S5_EXPERIMENTS / INTEGRATORS_EXPERIMENTS on it.

## 4. Budget (L40S)
Piece runs 15 x ~0.2 h (march ~690-740 s, no three-step Newton targets; polish <= 3 min / run) ~3.2 h; audit ~0.25 h;
failed-piece Newton <= 0.5 h; coverage 7 x ~0.42 h ~2.9 h; train: load ~0.8 h + P ~2 h [+ B ~1.9 h + BP ~2.2 h];
validation + diagnostic ~0.5 h; halves costing ~1.2 h per arm on the 8 cells [x 1 or 3]; report 0.2 h.
P only: ~11.5 GPU-h; with B and BP: ~18 GPU-h (24 h limit, self-requeue, restart cap 8).

## 5. Fresh-context review (Opus, 2 Nov) -> fixes
Blocking: (1) the n2p.py pin was stale after the --expect-sha edit -> restamped after the last edit, --check, the tests
rerun on the final bytes. Major: (2) the audit rule is pooled (the spec's wording) where the plan says "in every audited
cell" -> NOT changed (the spec is binding), the plan's form is computed and recorded beside it (audit.json
plan_rule_every_cell.would_pass): **supervisor ruling wanted before launch**; AUDIT_MIN = 10 (L016: a share of a tiny
sample) also flagged; (3) the diagnostic took the old val (early-stopping) records and pooled in- and out-of-loop
records -> held-out records only (held_out_only), the split in every cell key, in-loop records judged by their recorded
net_on (proxy-vs-net_on agreement reported, L003), decidable on the FINITE records, the bootstrap flag precomputed (9, 10,
11); (4) the spool held every eligible piece pass of a run (~1.5 GB per heavy stored step) -> reservoir sampling in the
recorder (Algorithm R per (time third, size) stratum, capacity per_run / per_piece = 18 pieces, 2 passes chosen at store
time, evicted pieces' files deleted; meta piece_spool records the peak bytes, pieces seen, evicted): worst case ~18
pieces x ~120 MB x the number of strata per run; the final draw is unchanged in law (uniform within a stratum);
(5) the coverage point's dt / h_RK3 is unmeasured -> flagged (D8). Minor fixed: (6) polish absolute floor (|G1| <= 1e-12
(1 + |u|) = success, reason 'floor'); (7) the ledger written after every failed-piece Newton solve, keyed split/case/rung
(the overshoot of at most one solve remains, documented); (12) a failed run is printed loudly by check. Not changed:
(8) a piece accepted by its solve and then found inadmissible (halved by the march) keeps piece_accepted 1 (its polished
target is still the root of its equation; the recorder does not see rhem3's later inadmissibility test); (13) the
provenance check runs at the end of each command (the slurm's sha256sum -c of the main chain runs BEFORE python);
(14) readings left for the supervisor: k <= P - 1; BP includes the coverage records; "accepting" = >= half the attempts
accepted; bootstrap clusters = whole pieces / whole attempts; 7 coverage runs.
Tests strengthened (review): the bootstrap test uses attempt-heterogeneous gains (a real interval width; a constant gain
gives zero width), the 20-records-from-4-attempts boundary, in- vs out-of-loop cells apart, net_on vs proxy, the
held-out filter; polish give-up on real ctx files (no target key); the ledger across runs; the audit PASS path end to end
on the toy's real records (AUDIT_MIN lowered to the toy's count INSIDE the test only, restored after); test 2 compares
candidates / record scalars without ctx_file (the name of a temporary spool file: the tagging recorder writes fewer
spool files, so the numbering differs; not march data).
