# nn3_g7_confirm — LOG

Spec: experiments/S5_3d/spec/NN3_3D_G7_CONFIRM_spec.md v1 (2 Nov). PREPARE ONLY: not submitted until Sanaa says so (after
the in-loop data and the NN2 retrain).
Branch nn3-g7-confirm-20261102: created at cf983b31, fast-forwarded to 7d011ec2. That is the hfa job's head; it only adds
the hfa study files, so the branch stays in the cf983b31 lineage.

## 1. Design (2 Nov)
- integrators/scheme/rhem3.py (defaults bit-identical in the numerics):
  - est 'learned': allowed under rules g7 ONLY, and only by that explicit value. It runs the existing learned-estimate
    branch of 'ml': e = e_bound 10^min(0, net). Under g7, 'ml' is still refused; outside g7, 'learned' is refused.
  - est_check 0 = no periodic exact check. The default stays 32 (and so does the 'ml' path).
  - est_shadow 'on' (record only): the exact estimate of every accepted step, computed UNCOUNTED. The context manager
    _uncounted restores the ledger counts, the counters and their cycle list, the audit, the problem's solve list, the
    timer, the warm-start store and _nest. Written as e_exact_shadow.
  - Every step record carries est_used ('exact' / 'learned') and e_prev_kind (the kind of the e_prev its stop test used:
    'exact_first' | 'learned' | 'exact'). The record dict gains these 3 keys in every run; the numerics are unchanged.
  - A sub-step fallback record, with a learned estimate only, also keeps the rejected attempts' passes (g7_attempts) and
    their e_prev_kind, so that a late stop which turned into a rejection is visible.
- code/n3g.py (thin driver; the number paths are reused):
  - train: warm start from the full-campaign net (weights sha256 178fdd39…, best val 0.0053).
    - Data: the full-campaign estimate records (wle.FeatureSink rows: the 9 features + the exact e_sharp per accepted
      step; 1-D-rules production marches, warm start on), each file sha-pinned (n3g_estdata.sha256, shas read on ORCD =
      the laptop copies).
    - Split, PRE-REGISTERED:
      - train: hot bump 64³ (48 rows), Kelvin–Helmholtz variant (131)
      - validation: Taylor–Green variant (131)
      - held out: Kelvin–Helmholtz 131, Taylor–Green 131, strong heater 47, weak heater 61
      - SLAB EXCLUDED (out of scope, Sanaa 30 Oct) and 128³ EXCLUDED (scope ruling 22 Oct: 64³ only;
        the hot bump 128³ rows, 46); coordinator notes 2 Nov.
    - Loss: squared error on y = log10(e_sharp/e_bound), under-estimates (ŷ < y) weighted 10×. Full-batch Adam, lr 1e-3,
      ≤ 3000 epochs, patience 600, best epoch on the validation loss. The parent's mu / sd are kept.
    - Gate (pre-registered), on every held-out (case, M) cell: share(learned/exact ≥ 0.5) ≥ 0.99 and min ≥ 0.25. A
      failed gate is recorded and the learned arm is refused (exit 2); the exact arm runs either way.
  - run: nnj.run_arm inside s5_run.cell with the ft3d wiring (27564772's windows, ladders, references; error in both
    norms; first non-finite time).
    - Both arms: warm start off, fallback 'halves' (Sanaa's 2 Nov strategy; N3G_FALLBACK=ramp is the alternative),
      substep_net off, plain Picard (no NN2, no NN1).
    - Learned arm: est 'learned', est_check 0 (the 1-D g7 NN3 run had no periodic check, online_core.py:7), the net
      behind nn13_scheme.GuardedNet (non-finite output → e_bound, counted). est_shadow is on for the COLD run only, so
      the timed walls carry no shadow.
    - Inertness check, L008 (two independent runs): the cold run (shadow) and the timed run (no shadow) must have the same
      ledger, counters, passes, estimates, fallbacks and end-state norm.
  - report: per (case, dt), never pooled.
    - Columns: cost = counts × the 27564772 L40S unit prices (cost3d.cost_fields on the ft3d booking; net at the arithmetic
      price, 416 MAC + 32 tanh, ONE point per call); error at T in both norms; cost ratio and error ratio; passes; steps
      with fewer / more passes than the exact arm (index-aligned); fallbacks; net calls + MACs; the learned/exact ratio
      online.
    - Decision flips: on the recorded passes, would the exact e_prev have changed a stop? A late stop that turned into a
      rejection is included.
    - Identity check (L003): exact rows with no fallback vs the 27564772 plain Picard rows (counts and error must match).
- Provenance, as the hfa job:
  - n3g_mainchain.sha256 / n3g_mainall.sha256 = copies of the hfa coder's ORCD-read manifests (the E31 runner chain in
    the MAIN tree), re-verified by sha256sum -c in n3g.slurm.
  - Runtime module record + refusal on a changed listed module (n3g.provenance).
  - Login-node import walk in the dry run (n3g_importwalk.py, adapted from hfa_importwalk.py).
- Deviations, stated:
  - The exact arm is rerun rather than reused from 27564772 (same node, same day, and halves instead of ramp). The
    27564772 rows are the identity check on cells with no fallback.
  - The optional NN2 pair is not built (NN2 retrain pending).
  - The first-step estimate stays exact in the learned arm (the net was trained on accepted-state α).

## 2. Tests
Laptop, u1venv, JAX_ENABLE_X64 unset, every stage in a fresh interpreter.
- Run 1 (light, before review): test_n3g.py light, 35 checks, all pass.
- Run 2 (heavy, before review): test_n3g.py stages, 33 checks, all pass.
  - Toy training: the gate fails and refuses the learned arm (exit 2); the gate passes; the training resume skips; a toy
    parent is refused against the ruled sha.
  - Both arms on TGV16 (M 3, 4; window 24): options; every step's estimate kind; one net call per accepted step; no
    exact check; a shadow only on the cold run; shadow inert.
  - L003: step 1's shadow = the exact arm's estimate, 1.6411321112874721e-07 in both.
  - The resume skips; repeats 0 is refused; the report prices every row.
- Existing rhem3 tests:
  - test_rhem3_hooks, test_scheme_identity_1d, test_ledger3d, test_rhem3_nk: pass.
  - test_rhem3_id1d FAILS (F3 steep h = 0.3: nLrefresh 43 vs 52, trace not identical). PRE-EXISTING: the same failure,
    with byte-identical output, on an untouched detached worktree of 7d011ec2 (the base). Not caused by this change.
    Not loosened, not skipped: recorded here.
- ORCD-module overlay: the 23 main-tree files that differ between ORCD and the laptop (sha256sum -c of the ORCD-read
  manifests against the laptop main tree; E16, E17, E21, E25, E29, E30, E31, group_meeting_plots_v3) were fetched
  read-only (tar | base64), each sha verified. The overlay experiments tree = laptop junctions + the ORCD bytes on the
  paths to those files.
- Run 3 (after the review fixes, ON THE OVERLAY: S5_EXPERIMENTS = INTEGRATORS_EXPERIMENTS = the overlay):
  - light: 39 checks, all pass;
  - stages: 38 checks, all pass, including: the provenance record lists the E31 chain, and the loaded e17_gpu.py is
    the ORCD file (sha); report without --old-fullt refused; a tampered 27564772 row flagged (rc 1); cold run =
    timed run in both arms.
  - rhem3 tests rerun after the fixes: same results as Run 2 (id1d output byte-identical to the base).
  - After Run 3 only the report header text changed (the fallback ruling): light rerun, 39 pass.

## 3. Review (fresh-context Opus, diff vs spec v1)
No blocker; 4 majors + 14 minors (docs/INCIDENT_LOG.md 2026-11-03). Fixed:
- The online gate is enforced in the report's exit code. New columns: "a-priori gated" (the Δt is inside the held-out
  record ladder the gate checked; otherwise it is verified online only) and "net data" (the hot bump is a training case:
  in-sample).
- Identity vs 27564772: a missing row is a failure; --old-fullt is required; the slurm oldcheck STOPs if a rung has no
  old row.
- The shadow never raises into the step (NaN + record-only failure list). A row whose shadow is not inert is written as
  .error.json.
- Step-record keys are added only with a learned estimate. floor_ok is recorded per pass, and flips skip floor-held
  passes.
- _uncounted also restores the problem's heat-JVP counter and the operator's set-up cache keys.
- apriori: a non-finite prediction fails its cell.
- The loss stays on the raw output (stated in LOSS; the gate uses the run-time min(0, ŷ)); the unused seed is dropped;
  best_epoch -1 is recorded (retrained False) and warned.
- MAC / tanh are read from the manifest; nn_nonfinite is counted per cell.
- Cold-vs-timed check on BOTH arms (the exact arm is the determinism control).
- N3G_MAINALL_STRICT=1; the import walk STOPs the dry run; the train stage writes provenance.
- The parent and GPU checks moved from inline python -c into n3g.py (parentcheck / gpucheck). OUT is fixed (the log
  path is fixed).
- Every check runs over rows, not pairs. The learned compile_s is labelled. The assert lines are reformatted.
Fallback RULED (coordinator, 3 Nov): keep 'halves' as the job default (Sanaa's 2 Nov ruling: NN2 + halves is THE
strategy), with N3G_FALLBACK=ramp available. rhem3's own default stays 'ramp' (bit-identical). The report header states
it.

## 4. Deploy and dry run
- 09c3a978 deployed to s5_trees/09c3a978 (DEPLOY OK 334 files). The deploy.sh logic was run from a temporary copy whose
  only change is ssh -o BatchMode=yes -o ConnectTimeout=20 (coordinator rule 3 Nov: never a fresh login); deploy.sh
  itself is unchanged. Login-node dry run: every gate passed (49 file gates, 21 main-chain, 308 main-code, 22 records,
  parent, 36 old rows), then the import walk STOPPED with WALK-FAIL: the dotted stage names (ml3d.models3d, ...) do not
  resolve before their packages are imported. Fix: n3g_importwalk imports models3d / nn13_scheme / cost3d at module
  level (pure python); the extras are top-level names only. The 09c3a978 tree stays on ORCD (no delete), superseded.
