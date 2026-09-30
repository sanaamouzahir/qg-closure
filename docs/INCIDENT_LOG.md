# Incident log — error/problem -> action (all branches)
*Mandated by LAB_DOCTRINE.md §9 (Sanaa order 2026-07-23). Every resolved
error/problem gets an entry IN THE SAME SESSION: symptom -> root cause ->
action -> standing rule (where codified). FIXED or FLAGGED, never silent.
Append-only; newest at top. An unlogged fix is an unfinished fix.
2026-07-23: merged with the parallel-session ERRORLOG (entries marked E-nn).*

Format:
```
## YYYY-MM-DD [branch] one-line title
Symptom:  what was observed
Cause:    root cause, once proven
Action:   what was done (with the verification)
Rule:     the standing rule that came out of it + where it is codified
```

---

## 2026-09-30 [e1-land] GMv2 grid profiles: pilot pairing tolerance 1e-4 refused the C3 / S / K1 / P1 re-runs
Symptom:  gm_gridconv.py exited "grids not paired" for C3, S, K1, P1 (jobs 24472821/27/29/30), e.g. C3 at
          t = 0.4: 64^3 output 0.40336 vs 128^3 output 0.40108.
Cause:    the adaptive re-runs write each output at the first step past the save time, so output times lag
          by up to 0.4 dt_save (C3: 7.8e-3 at save 0.02).  The pilot's 1e-4 held for Q1 only.
Action:   tolerance 0.15 dt_save of the coarsest run (stated in the footer; exact times in the sidecar);
          C3's middle panel moved from 0.80 (outputs 4.5e-3 apart) to 0.82 (5e-4 apart).  Deployed sha
          c501a4bc, all grid folders re-run; BLOBS profiles placed earlier replaced (old versions in
          old_v2/interim_pairing_0p1dtsave/).
Rule:     a cross-grid pairing tolerance is set from the save cadence of the data and printed on the
          figure, never copied from one case.

## 2026-09-30 [e1-land] GMv2 time-step figures: extrapolation arrow used the top rung's error, E3 uses the max
Symptom:  SLAB time-step figure failed its own machine check (job 24470421): spec 9, k 18, pop hot, rho:
          dt_top (tol/e)^(1/3) / h_acc - 1 = 0.154 (tolerance 1e-8).
Cause:    the pilot figure took e = err_rich of the LARGEST tested step; E3 (e3_combine, RK3_top3) takes
          e_top = max over all tested rungs of err_rich, anchored at dt_top (C_value column).  They coincide
          when the ladder error decreases monotonically with dt (Q1, all pilot panels passed); SLAB's hot
          region has err(dt0/2) > err(dt0), so the arrow start, the footer formula and the check were wrong.
Action:   gm_stepconv.py uses e_top = max err_rich (checked equal to h_acc.csv C_value to 1e-8), the arrow
          starts at (dt_top, e_top/||u_ref||), footer defines e_top = max_dt e_R(dt).  Deployed sha dd73709d;
          all nine E3 cases re-run (Q1 included: its numbers are unchanged, only the footer text).
Rule:     a figure that redraws a pipeline quantity reads its definition from the pipeline code (units /
          definitions are the pipeline's contract, lesson 2) and machine-checks against the stored column.

## 2026-09-30 [e1-land] GMv2 all-folder conventions: time-step figures crashed on empty E3 populations
Symptom:  gm_stepconv.py (all-folder version) failed for KH and SLAB (ORCD jobs 24469821 / 24469822):
          IndexError at rr[0]["ref_rms"] while drawing a region panel.
Cause:    the restart-ladder panels now use each ladder's own two output times (Sanaa 2026-09-30).  At some of
          those outputs an E3 population has no cells: KH 'rest' at t = 2.0 (the whole box is above
          0.5 max T), SLAB 'between' at t = 0.44 / 0.56 (thermal front and shock bands coincide).  E3 writes
          such rows with err_rel = ref_rms = NaN; the pilot code assumed every population is non-empty.
Action:   gm_stepconv.py detects an empty population (every ladder row of (k, pop) has ref_rms NaN) and
          titles that panel "(region empty: n_P = 0)" without data, in the global and the one-step figures;
          the sidecar records empty = "n_P = 0".  Redeployed (sha 25bf5c12), KH / SLAB conv re-run.
Rule:     a region-resolved figure must handle an empty population explicitly (say so on the panel), never
          index the first row of a filtered list without checking it.

## 2026-09-30 [e1-land] GMv2 pilot conventions: footer wrap corrupted items that contain words
Symptom:  first pilot step-convergence figure failed the footer symbol check: every runplots symbol
          (E, T, gamma, kappa, ...) reported "without a definition" although the items were present.
Cause:    animplots.plotstyle._wrap merged footer items as cur[:-1] + sep + s[1:], i.e. it assumed every
          item is one pure "$...$" segment.  Items with words outside math ("$\Delta t$: fixed step ...")
          lost a character and a "$", shifting all later math delimiters, so the symbol parser (and the
          rendered footer) was garbled.  Latent since v1.0: the animation footers only used pure items.
          Also: grid pairing tolerance 1e-6 was tighter than the output-time jitter (1.1e-5) of the reruns.
Action:   _wrap merges with \quad only when both sides are pure single segments, else joins with a plain
          ", " separator (footers of pure items unchanged).  Pairing tolerance 1e-4 (save interval 0.02).
          Pilot re-run on the final code (ORCD job 24464311); symbol check passes on every figure.
Rule:     keep the fail-loud symbol check in plotstyle.definitions on for every figure family, including
          convergence figures with prose footer items (it is what caught this).

## 2026-09-30 [e1-land] GMv2: anim2d crashed on the S (kappa0=0) runs, log trace of an all-zero history
Symptom:  plot jobs 24376897 / 24376898 (S N128 / N64) FAILED; 3d, surf_rho, collapse ok,
          2d returncode 1: matplotlib "Data cannot be log-scaled because all values are <= 0".
Cause:    anim2d always draws the history trace ratio = lambda_diff/lambda_ac on a log axis;
          with no conduction (kappa0 = 0) that history is identically 0, so the log locator
          has no positive data. Deterministic: a plain resubmit would fail the same way.
Action:   anim2d.py keeps a log trace only if its history has a positive value (and prints the
          traces used); deployed sha 9b1a7854; gm_dispatch --force -> 24451348 / 24451349
          COMPLETED, 2d 61 frames each, traces [maxmach, Ms].
Rule:     a log-axis panel must check for positive data first; a physics switch (kappa0 = 0,
          mu = 0, ...) can make a diagnostic identically zero.

## 2026-09-30 [e1-land] GMv2: Q10 N64 (and C3 N64_t2.5, BLOBc N64/N128_t1.0) had 0 convergence PNGs
Symptom:  Q10 N64_t1.2 convergence/ empty although convergence_plots/grid has Q10 64-vs-128 plots.
Cause:    gm_convergence.py put grid PNGs only in the finest-grid folder (Q10 N128_t1.1); N64
          folders are filled only from E3 step-size ladders, and Q10 / BLOBc have no E3 ladder
          (not in step_plots.py CASEMAP); the C3 archived t2.5 run was in neither table.
Action:   GRID_ALSO table in gm_convergence.py copies the case's grid PNGs into those folders too
          (deployed sha f328f2be; job 24451350 ok, TOTAL 145 PNG; Q10 N64 6, C3 N64_t2.5 6,
          BLOBc N64/N128_t1.0 9 each).
Rule:     every group-meeting run folder gets at least the case's grid-convergence figures;
          STATUS.md "conv. PNG = 0" on a P1/P2 folder is a defect to chase.

## 2026-09-29 [e1-land] GMv2 re-runs: lane build_case.py --check refused the denser-save case JSON
Symptom:  first denser-save re-run (baseline blast N64, job 24375022) exited 3 in 0 s
          ("build_case mismatch"); nothing simulated.
Cause:    each lane's run slurm byte-compares setup/case_*.json against what
          its build_case.py writes; build_case.py (or p3_cases.py) hard-codes
          save_dt (0.05 / 0.1 / 0.15 / 0.04 / 0.025; C03: END_TIME, SAVE_DT
          tuple), so patching only the JSON broke the check.
Action:   prep_rerun.py now patches save_dt in ALL setup/case_*.json of the
          scratch copy AND the same literal in the copied builder, then runs
          the lane's own `build_case.py --check` line from its run slurm on
          the copy and refuses to continue unless IDENTICAL (32/32 prepared
          copies IDENTICAL or no check line). Failed copy moved to
          reruns/_failed_attempts/ (nothing deleted).
Rule:     a re-run with a changed output cadence changes save_dt in the
          lane's single source (builder) too, verified by the lane's own check.

## 2026-09-29 [e1-land] GMv2: plotenv.sh aborts under `set -u` (PYTHONPATH unbound)
Symptom:  gmv2_selftest job 24375608 failed at once: "PYTHONPATH: unbound variable".
Cause:    tools/runplots/tools/plotenv.sh appends to $PYTHONPATH; with set -u
          and an empty environment the expansion is an error.
Action:   gm_plots/selftest/gm_py slurm export PYTHONPATH=${PYTHONPATH:-}
          before sourcing (as run_conv.slurm does); selftest 24375865 ok
          (pyvista off-screen ok, sedov xi0 1.1517 / 1.0328 ok).
Rule:     every slurm that sources plotenv.sh under set -u pre-sets PYTHONPATH.

## 2026-09-29 [e1-land] GMv2: regex written through a heredoc carried a literal backspace
Symptom:  prep_rerun.py found no SAVE_DT literal in the C03 builders although
          the text is there.
Cause:    the pattern was inserted with a python one-liner inside a bash
          heredoc; "\b" became the control character 0x08 in the file.
Action:   byte replaced by "\b" from a script file; C03/C03m copies re-prepared
          (check IDENTICAL).  Edits containing backslashes go through a file
          or the Edit tool, never nested quoting.
Rule:     none new (tooling hygiene).

## 2026-09-29 [e1-land] GMv2: plot dispatcher lost a submitted job id / refused a finished dependency
Symptom:  gm_dispatch.py raised after the first sbatch (json/ folder missing),
          leaving job 24376804 unrecorded; later sbatch refused
          --dependency on an already-finished job ("Job dependency problem").
Cause:    record folder not created before the first write; Slurm rejects
          afterok on purged completed jobs.
Action:   job recorded by hand; dispatcher checks sacct: COMPLETED -> submit
          without dependency, FAILED -> skip and report. All 34 plot jobs
          submitted once.
Rule:     record-before-submit folders created up front.

## 2026-09-29 [e1-land] E3: local gates G2L/G2LPE used the restart rung step instead of the one-step test's step
Symptom:  E3_report said G2LPE "fails where the one-step test sits at round-off (K1@2, G125@12)". On restart specs
          G2L/G2LPE were ~0 and the round-off-excluded fraction was ~0 even where PE was large.
Cause:    e3_combine.py normalized the one-step local error with h[2] = dt0_K/2 (restart rung.json dt). The local test is
          taken in the REFERENCE run with h_loc = plan dt0/m (e3_ladder l.292-298; target M_REF/m ref steps later).
          For restarts, dt0_K > dt0, so the prediction was off by (dt0_K/dt0)^4: up to 4.3 (K1@2), 7.9 (G125@12),
          15-30 (SLAB) and 59 (C3b@12), before the 4th power. From-IC specs (ratio 1) were unaffected.
Action:   h_loc = dt0/m at the 5 local sites only (local_pred, local_pred_PE, above_ro, G2LPE, G2L); global gates keep
          h[m]. Machine check added: assert h_loc[m] == (M_REF/m) x the reference rung.json dt (the step the ladder
          took). Deployed sha-checked (b4cf8d68). combine + table rerun on ORCD CPU (Slurm 24342346/24342347). The old
          results were backed up to results_pre_hloc_20260929/. The new checks.json G2L/G2LPE/RO match an independent
          numpy recompute (scratchpad h2chk/recompute_out.json) in 48/48 (spec, pop) cells, 0 mismatches. Only the
          local keys changed (G2L, G2LPE, G2LV, local_cells_below_roundoff_frac). In ladder.csv, only local_pred and
          local_pred_PE changed. h_acc.csv and norms.csv are byte-identical. Report l.227+ corrected: G2LPE now passes on
          K1@2, K1@12 amb, C3v@12 and S@12 core. The restarts that "failed at round-off" were the artifact. Specs with no
          testable cell print "FAIL (nan)" in table.md; read these as n/a.
Rule:     a normalizing step is taken from the code path that took the step, never from a sibling run's metadata;
          asserted in e3_combine.py (lesson: units/step are a function's contract).

## 2026-09-28 [e1-land] E4: TGVr_128 state failed the set-G wrapper-vs-stepper check; excluded after the face-flux test
Symptom:  E4 state build TGVr_128 (TGV_k2, min-ratio output t = 1.200025) failed E2's wrapper-vs-EULER-stepper check on
          set G only: rel-l2 1.45e-11 at the stepper dt (threshold 1e-11, state-rounding floor 1.65e-11) and 1.25e-11 on
          the x1000 scaled-dt re-check (floor 1.65e-14), i.e. a dt-independent f-level difference; C, E, A, V pass.
Cause:    not proven. Coordinator hypothesis: summation-order round-off amplified by cancellation in the heat-flux
          divergence (rms f_G / mean face-flux sum 0.042 at 128^3 vs 0.083 at 64^3).
Action:   measurement groups held (results/HOLD); driver changed to BLOCK (never record) groups of a failed build.
          Coordinator L003 test (plan group DIAG|TGVr, code/diag_tgv_g.py, results/L4/diag_TGVr_G.json): max over cells
          |f_G,wrapper - f_G,stepper| / sum_faces|F_face|/dx = 6.9e-11 (p99 3.1e-12) vs criterion 1e-13. INCONCLUSIVE
          (coordinator correction): the criterion was too strict -- the passing TGVr_64 also exceeds it (max 8.3e-12,
          p99 1.5e-12) -- and S was a numpy 2nd-order face-flux estimate, not JAX-Fluids' own flux. The builder check was
          exceeded by 1.45e-11 vs 1e-11 at the stepper dt (below that check's 1.65e-11 rounding floor) and 1.25e-11 at
          dt x1000. Likely benign (round-off-level T difference amplified by the nearly uniform late-time T). State
          EXCLUDED CONSERVATIVELY (not_verified), not shown defective; TGVm_128 is verified.
Rule:     a failed state check blocks its measurements until a documented ruling; acceptance only through
          setup/ACCEPTED_STATES.json with the evidence (codified in e4_driver.state_status / e4_common.State).

## 2026-09-28 [e1-land] E4: right-preconditioned GMRES with inexact inner solves floors at ~inner tol (L3 (ii))
Symptom:  E4 staging, H1_64 h x5, M = T4(-hL) by four inner GMRES solves at tol 1e-10: outer Givens estimate 1e-14,
          recomputed true residual 1.1e-10 at every one of 2996 restarts (3000 its, 878 s).
Cause:    standard right preconditioning forms x = M^-1 y with a fresh inexact M^-1 and assumes a fixed M; the
          inexact/variable preconditioner puts a floor ~ inner tol x amplification under the true residual.
Action:   plain right-prec rows kept as comparison with a 3-cycle stagnation stop (not_converged + stagnated);
          coordinator ruling: FGMRES (Saad Alg. 9.6, z_j stored, x = Z y) is the primary L3 (ii) solver, validated
          (L3val|H1|64: inner 1e-10 true res <= 1e-12; inner 1e-13 FGMRES == right-prec) before production. Result:
          FGMRES 160/160 converged, true residual <= 8.9e-13; plain right-prec 35/160 not_converged (floors to 2e-4).
Rule:     inexact inner solves inside a Krylov preconditioner require a flexible outer method; a Givens estimate
          below tol is never taken as convergence (true residual recomputed at every cycle end, E2 convention).

## 2026-09-27 [e1-land] E3: ladder S died on the HOME disk quota; E3 runs/ moved to POOL
Symptom:  chain job 24068029 stopped at 00:21 (ladder S exit 1): OSError 122 "Disk quota exceeded" while the S
          reference rung wrote its stencil states. A combine run also failed to create its output folder. The
          other E3 posts (Q1@12, K1@2, K1@12) had finished before the quota hit (logs: exit 0, rows complete).
Cause:    ORCD HOME quota full. E3 runs/ held 46.5 GB (31 stencil states x 24 outputs x 10.5 MB per case
          reference, plus rungs), on top of the other lanes.
Action:   the queued E3 chains were held; later singleton jobs exited on CHAIN_STOPPED (no work lost).
          e3_move.py (CPU job 24073506, payload sha-checked in POOL) copied all 4516 files (46.47 GB) to
          /orcd/pool/005/sanaamz/E3/runs and sha256-verified every file (0 mismatches). Only then were the sources
          removed; runs/ is now a symlink to POOL, so future E3 outputs land on POOL through the same paths.
          Manifest: /orcd/pool/005/sanaamz/E3/MOVE_MANIFEST_runs.tsv. The S ladder resumes from its last
          checkpoint (rungs m = 1, 2, 4 were complete; reference partial, recorded as failed on quota, not a
          result). No E3 deploy ran while HOME was full (last before: 22:56; next after the move: sha equal).
          Queue resubmitted in order (S/P1/T1, G125 restarts, contrast, P3).
Rule:     bulky E3 outputs live on POOL; an OSError 122 run is recorded as failed-on-quota and re-run, never
          read as physics.

## 2026-09-27 [e1-land] E3: singleton-dependent chain blocked by EARLIER held jobs of the same name
Symptom:  after reordering the queue (hold the G125/P3 chains, submit the S/P1/T1 chain), the new chain stayed
          PENDING (Dependency) with no e3_chain running.
Cause:    --dependency=singleton waits for every EARLIER-submitted job with the same name and user to end. The held
          earlier jobs never end, so they block the later one: a deadlock.
Action:   the held jobs were cancelled and resubmitted AFTER the priority chain in the wanted order. The pending
          jobs were checked to start one at a time.
Rule:     with singleton chains, reorder by cancel + resubmit in the wanted order, never by holding earlier jobs.

## 2026-09-27 [e1-land] P3: HOME quota full -> 256^3 chain died, and a deploy TRUNCATED the ORCD family_jobs files to 0 bytes (FIXED)
Symptom:  1. The BLOBc_k1 256^3 chain link 24069551 died at step 3200+ (t = 0.0264) with OSError(122, 'Disk quota
             exceeded').  Links 2-5 died within a minute each.
          2. A later guarded deploy of experiments/P3_physics_variety/family_jobs reported the remote sha256 of every file
             as e3b0c442... (the empty-file hash).
Cause:    ORCD HOME is at or above its 200 GB quota (~/orcd/.quota said 192.1 GB at 00:06, stale).  The 256^3 data itself
          is on POOL.  In the deploy, `cat > file <<EOF` truncates the target first and then cannot write.  The deploy
          script only prints both sha lists and never fails on a remote write error, so the existing ORCD copies of
          family_jobs/*.slurm and *.py (all finished-run scripts) are now EMPTY on ORCD.  The local copies are intact.
Action:   no further writes; the 6th chain link was cancelled.  The data move to POOL approved by the coordinator was
          refused by the permission classifier ("Modify Shared Resources") and was NOT done.  Reported to the P3
          supervisor.
          RESOLUTION (2026-09-27): E3 moved its runs/ (46.5 GB) to POOL (entry above), which freed HOME.  The P3 move was
          DROPPED by coordinator ruling and was never done.  Live check: du ~ = 158 GB of 200 GB, and a 200 MB write
          probe succeeded.
          family_jobs was redeployed with the fixed deploy: "DEPLOY OK: 17 files, sha256 equal both sides", every
          remote file non-zero (1680-6590 bytes), no temp files left.  The N256_t0.6 code was redeployed: "DEPLOY OK:
          24 files".
          The chain layout was reverted: output/ and snapshots/ stay on POOL; setup/, tables/, logs/ and -o stay in HOME.
          A second defect found before relaunch: run_chain.py only stitched steps.csv at a graceful segment end, so after
          a killed link the seam row needed for the restart was missing.  Fixed: a killed segment is now re-stitched
          from its flushed steps_seg<k>.csv before continuing.  Dry-checked on a scratch copy (stitch_check.py, CPU job
          24074166).  The chain was relaunched from the t = 0.025 h5.
Rule:     a deploy must FAIL LOUDLY when the remote write fails.
          MACHINE CHECK (added 2026-09-27, local): the P3 deploy template (shared_code/make_p3_tree.py DEPLOY) and all 27
          run deploy.sh files plus family_jobs/deploy_family_jobs.sh, all regenerated from it, now:
            (a) run the remote payload under `set -e`;
            (b) write every file to .<f>.deploytmp and `mv -f` it onto the target, so a failed write aborts and never
                truncates the existing file;
            (c) compare the remote sha256 list with the local one, line for line after normalising `sha256sum -b`
                output, and exit 1 ("DEPLOY SHA MISMATCH") on any difference, a missing line, zero lines, or the
                empty-file hash e3b0c442...
          Tested with a stubbed transport (DEPLOY_REMOTE_CMD, no ORCD contact):
            - clean deploy: exit 0, "DEPLOY OK: 14 files";
            - re-deploy over existing files: exit 0, no temp files left;
            - blocked temp name (write failure): exit 1, and the old target content was preserved;
            - transport failure: exit 1;
            - a stub that empties a file after writing: exit 1 (e3b0 caught);
            - --dry-run: nothing sent.
          Also required: a quota/space check before writing.
          Long runs check the HOME quota file AND real free space (du ~, a write probe) before launch, and keep the big
          data (output, snapshots) off HOME.  A restart chain must recover from a KILLED link, not only from a graceful
          stop (run_chain.py re-stitch; stitch_check.py).

---

## 2026-09-26 [e1-land] P3 compare_grid matched only 3 of 31 outputs across grids (cross-grid time tolerance too tight)
Symptom:  the TGV_k2 64 vs 128 grid test (diag128 job 24045904) paired only t = 0, 3.000 and 3.300.  The
          E_kin/E_kin0 gate (window t <= 2 t_c) had 0 outputs, so it was null and the verdict was FAIL.
Cause:    compare_grid.py paired the two grids' snapshot times with the 1e-6 tolerance that P3_DESIGN §3 meant
          for matching a file time to its diagnostics.csv row.  JAX-Fluids writes each output at the first step
          at or after k*save_dt, so the grids differ by up to one step (e.g. 64^3 0.150191 vs 128^3 0.150045).
          The smoke test compared a run with itself, where the times are identical, so it could not catch this.
Action:   pairing tolerance is now 0.1 save_dt (unique, because outputs are save_dt apart).  The offset is
          recorded per row (dt_pair), along with the unmatched times and max |dt_pair|.  The 1e-6 file<->row
          tolerance is unchanged.
          Re-tested on the REAL TGV 64/128 tables: 31/31 matched, max |dt_pair| = 3.2e-4.  The self-test still
          matches 31/31 with dt_pair 0.  Redeployed with the guarded script (sha256 equal) to the 3 N128 runs;
          TGV diag128 rerun as job 24046210.  The not-null gate logic stayed as it was: it correctly FAILed the
          empty window.
Rule:     a comparison script must be smoke-tested on two DIFFERENT real runs (two grids), not only on a run
          against itself: a self-comparison hides every pairing and tolerance defect.  Temporal selection
          between independently-stepped runs needs a tolerance tied to the output cadence and a recorded
          offset (L024).

## 2026-09-26 [e1-land] E3: deploy CR guard blind on Git Bash (grep without -U)
Symptom:  P3 lane report (via coordinator): E3 deploy.sh's CR-byte check used plain grep; on Git Bash
          grep strips CR in text mode, so a CRLF file would pass the guard unseen.
Cause:    grep text mode on Windows (MSYS) removes the CR before matching.
Action:   both byte checks in E3 deploy.sh now use grep -U (binary mode); tested on a deliberate CRLF
          file (refused, exit 3) - plain grep misses it, grep -U detects it.  Re-verified every deployed
          E3 file: remote CR count 0 for all 17 code/spec files and remote sha256 == local (LF) sha256.
Rule:     byte-level guards on Windows use grep -U (or a python/od byte count), and are tested on a
          planted bad file before they are trusted.

## 2026-09-26 [e1-land] P3: escape-corrupted scripted edit put real newlines into string literals (same class as the E3 CR entry below)
Symptom:  make_p3_readmes.py (experiments/P3_physics_variety/shared_code) raised SyntaxError "unterminated
          string literal" right after it was patched.
Cause:    the patch was a python script inside a Bash heredoc in the agent's tool call.  The escaped \n
          did not reach python intact.  It was written into the source as a real line break inside string
          literals.
Action:   the block was rewritten with the Edit tool, using triple-quoted strings (no escapes).  ast.parse is
          OK and the READMEs were regenerated.  The generator is local-only and never deployed; ast.parse
          caught the error before any use.  Every deployed P3 payload was sha-checked on both sides.
Rule:     same class as the E3 entry below.  MACHINE CHECK (second-occurrence rule): the E3 deploy guard was
          ported into every P3 deploy script: the generator shared_code/make_p3_tree.py, family_jobs/
          deploy_family_jobs.sh, deploy_all.sh (passes flags through) and all 21 existing run code/deploy.sh.
          The guard refuses any payload file with CR bytes, control characters [\x00-\x08\x0b-\x1f] or no
          trailing LF, with exit 3 before any ssh.  deploy.sh --dry-run builds and checks the payload and sends
          nothing.
          Tested on an ssh-free scratch copy: clean exit 0; an injected ESC byte exit 3; a missing trailing LF
          exit 3; CRLF exit 3.
          DEFECT FOUND WHILE TESTING (also present in E3 deploy.sh): on Git Bash, grep without -U strips the CR
          of CRLF, so `grep -q $'\r'` and the -P control-character test both MISSED a CRLF line (the first test
          passed a CRLF file).  Fixed in P3 with grep -U.  E3's deploy.sh was not edited: that is flagged to its
          owner.  Edits that contain escapes go through the Edit tool or a .py file, never an inline shell
          heredoc.  The run PROVENANCE.txt files were not regenerated: they list the pre-guard deploy.sh sha,
          and deploy.sh itself is never deployed.

## 2026-09-26 [e1-land] E3: escape-corrupted scripted edit put CR bytes into plot mathtext (2nd occurrence today; machine check added)
Symptom:  after a scripted edit of E3_step_size_resolution/code/e3_plots.py the file failed to parse
          (unterminated string at the h_acc legend); 10 raw carriage returns had replaced "\r" in
          r"$h_{\rm acc}$"-type labels.  Same class as the runplots P3 entry below (same day).
Cause:    the edit helper held the replacement text in a NON-raw Python string, so "\r" became CR.
          Found later the same session (and matches the P3 entry above): the agent's shell tool collapses
          a doubled backslash inside heredoc text, so a heredoc-written patch script loses one escape
          level before Python sees it (a "\\n" search pattern arrived as "\n" and no longer matched).
Action:   CRs replaced (byte scan: 0 control characters left in every E3 .py/.slurm/.sh); E3 deploy.sh
          now refuses any file containing bytes 0x00-0x08 or 0x0b-0x1f (tested: detects a planted BEL,
          passes tab/LF), in addition to its CR check.  Caught before any deploy of the broken file.
Rule:     second occurrence -> machine check (lessons retro rule): the E3 deploy refuses control
          characters; edits containing backslashes go through the Edit/Write tools (patch scripts
          are written with Write, never through a shell heredoc).

## 2026-09-26 [e1-land] E3: jax.jit(R.f) after R.set_point could reuse a stale trace (vacuous t-check)
Symptom:  fresh-context review of e3_ad.py / e3_ladder.py: the "t irrelevant" bitwise check compared
          jax.jit(R.f) at two t values, but R.f is a bound method that reads self.t at trace time.
Cause:    jax.jit caches traces by function equality and bound methods of the same object compare
          equal, so the second jit could reuse the first trace: both operands from one expression (L008).
Action:   f is now built as a NEW closure per (t, dt) (f_at in e3_ad.py and e3_ladder.f_e2); the smoke
          AD run (job 24030656) gave d1u == f_E2 bitwise at every output; production uses the fixed code.
Rule:     never re-jit a bound method after mutating its object; close over the constants in a new
          function object (L008: a check must be able to fail).

## 2026-09-26 [e1-land] E3: plan.json stale against widened FD stencil offsets
Symptom:  review: after REF_OFFSETS was widened (FD spacings 1..64 reference steps, +-192 steps) the
          setup/*/plan.json still stopped the reference 24 steps past t_end, so long-spacing stencils at
          the last output would silently be missing and post would skip them.
Cause:    the plan stores n_steps_total/ref_offsets_steps; nothing tied them to e3_common.REF_OFFSETS.
Action:   e3_plan.py re-run on ORCD for all cases (before the production chain 24032976); e3_ladder
          now asserts plan offsets == REF_OFFSETS and n_steps_total >= n_out*spo + max(offset);
          combine enforces expected cell counts per gate instead of max over finite cells.
Rule:     derived run parameters are asserted against their single source at run time (L009).

## 2026-09-26 [e1-land] E3: deploy refused plan/case JSON without trailing LF
Symptom:  first E3 deploy stopped: "no trailing LF in setup/G125/plan.json".
Cause:    json.dump writes no final newline; archived case JSONs also lack one, and the heredoc deploy
          needs it.
Action:   setup/<case>/{plan,case,numerical_setup}.json are generated ON ORCD by e3_plan.py from the
          archived runs (byte copies, sha checked against the archive) and never deployed; json_atomic
          appends a newline.
Rule:     deploy code only; data/setup files are produced where they are used.

## 2026-09-26 [e1-land] runplots P3 extension: palette set drift + escape-corrupted edit (both caught before deploy)
Symptom:  (a) after the BLOBc_k<i> lanes (P3_DESIGN sec. 7) got LANE_SLOT entries,
          tools/runplots/tools/check_palette.py reported the P2 CVD minimum as
          11.3 instead of the quoted 11.9 (exit 1 with the expected numbers):
          the new P3 lanes were counted as P2 colours.  (b) a scripted edit of
          tools/runplots/conventions.py wrote a raw carriage return into two
          mathtext strings ("
ho_b", "
ho_{ijk}" became CR + "ho").
Cause:    (a) check_palette.py carried its OWN copy of the P3 lane prefixes,
          which did not list the new "BLOBc_" prefix (a second definition of
          one constant, L009).  (b) "
" inside a non-raw Python string in the
          edit helper.
Action:   (a) check_palette.py now reads P3_LANE_PREFIXES from conventions.py
          (ast, like LANE_COLORS/LANE_SLOT); P2 numbers back to 18.1/7.7/23.2/11.9
          (exit 0), P3 18 colours 22.9/11.3.  (b) the two CRs replaced; every
          runplots file scanned for control characters (none left) before the
          ORCD toy tests (job 24032306) and the deploy.
Rule:     one definition per constant (L009): tools read lane sets from
          conventions.py, never re-type them.  Edit helpers that write LaTeX use
          raw strings, and a control-character scan of the edited files runs
          before any deploy.

## 2026-09-26 [e1-land] P3 local IC check: periodic-continuity test divided by a face value that is exactly 0
Symptom:  check_p3_local.py (experiments/P3_physics_variety/shared_code) reported
          TGV and KH "periodic continuity at faces" FAIL with relative jumps
          ~1e+283.
Cause:    the check's own scale: it normalised the x=0 vs x=1 face difference by
          max|f| on the x=0 face, which is exactly 0 for u = V0 sin(2 pi x)...
          (TGV) and v = A sin(4 pi x)... (KH); diff ~1e-17 / 1e-300.  The ICs
          were fine.
Action:   normalise by the field's max over the whole grid.  Rerun: worst jumps
          2.5e-16 (TGV u), 4.9e-16 (KH v), 0 elsewhere; ALL LOCAL CHECKS PASS.
          The check was corrected (not relaxed): the 1e-6 threshold is unchanged.
Rule:     a relative check must take its denominator from a population that
          cannot vanish by symmetry (field scale, not a boundary sample).  Same
          class as CONVENTIONS section 12 (ratio with no denominator floor).

## 2026-09-26 [e1-land] P2 K1 128^3 grid-comparison script crashed on real tables
Symptom:  compare_centre.py (case blast_g1.667_kappa0.216T1_mu1e-6_T01e-3,
          runs/N128_t1.2) crashed in diagnostics job 24020961.
Cause:    three defects: (a) the explicit column allowlist DIAG_COLS
          wrongly included the boolean column max_T_at_centre of
          diagnostics.csv, so the float cast hit 'True' (the loop cast only
          the listed columns; the list itself was wrong); (b) divide by zero
          on max Mach = 0 at t = 0; (c) output-time matching tolerance 1e-9,
          while snapshot times parsed from filenames are rounded to 1e-6.
          The script had been smoke-tested only on synthetic data with
          exact times.
Action:   dtype-aware parse; NaN on zero denominators; tolerance 1e-6.
          Rerun as job 24024102 (25 rows).
Rule:     smoke-test comparison scripts on the REAL tables of an existing
          run (e.g. the 64^3 run against itself) before deploy, not only
          on synthetic data. Same class as lesson L022 (blind cast of a
          mixed-type table): second occurrence -> machine check required
          (~/.claude/lessons.yaml, second-occurrence rule).
          Second occurrence of L022 -> machine check added: rule L022 in
          tools/lesson_rules/check_lessons.py (branch exp/sgs-closure; tests
          tools/lesson_rules/test_check_lessons.py).
          The static rule covers the all-columns form only; the wrong-
          allowlist form (defect a) is data-dependent, so a runtime guard
          check_diag_columns(path, fieldnames, rows, cols) now runs right
          after reading diagnostics.csv and before any cast: every declared
          float column must be in the real header, and each non-empty value
          must parse as a finite-or-nan float and not be a boolean literal;
          else ValueError naming file, column, row and value. Added to both
          compare_centre.py copies (P2 blast_g1.667_kappa0.216T1 and
          blast_g1.25_kappa0.216T3, runs/N128_t1.2/code; the g1.25 copy in
          diag_merge). Template for reuse; not deployed (runs finished).
          Tested on the real N64/N128 tables: passes on the real columns,
          raises on a list with max_T_at_centre added; outputs unchanged.

## 2026-09-25 [e1-land] Q10_128 restart-test job could delete archived outputs
Symptom:  P2_Q10_128_rt.slurm ran `rm -rf` on its test directories. After the
          2026-09-25 restructure those directories were the archived
          preflight/*_N32 outputs (61 files): a resubmission would have
          deleted them.
Cause:    the job script cleaned its own test dirs by path; the restructure
          re-pointed those paths at archived run folders.
Action:   the job writes to a fresh ~/scratch/rt_<ts>_<job>/; restart_test.py
          refuses paths outside ~/scratch; dedupe_restart_h5.py refuses to
          overwrite (commit 3f75ce2).
Rule:     job scripts never delete; test outputs go to fresh scratch dirs;
          archived run folders are write-once.

## 2026-09-25 [e1-land] Slurm scripts cd'ed to an absolute archive path
Symptom:  all 68 P1/P2 slurm files changed into a hard-coded absolute run
          path, so a copy submitted from a scratch location would have
          written into the archive. Found by the post-restructure end-to-end
          test.
Cause:    the run directory was baked into each script as an absolute path
          instead of being resolved from the submission location.
Action:   scripts use ${SLURM_SUBMIT_DIR} with a guard that it is a code/
          folder; EXP is derived by walking up (commit 3f75ce2).
Rule:     job scripts resolve paths relative to where they are submitted,
          with a guard; end-to-end tests run from a scratch copy.

## 2026-09-25 [e1-land] JAX run on the ORCD login node by a sub-agent
Symptom:  a 40 s CPU JAX restart test ran on the ORCD login node during the
          open-items work (outputs to scratch only).
Cause:    the sub-agent brief did not repeat the standing rule; the test was
          launched directly instead of through sbatch.
Action:   archive verified unchanged (61/61 sha256 match); no outputs outside
          scratch.
Rule:     violates the standing "no JAX on the login node" rule (project
          README). Every agent brief repeats "no JAX on the login node"; any
          Python that imports jax is launched only through sbatch.

## 2026-09-25 [e1-land] Restructure placed a sidecar-less file in snapshots/
Symptom:  diagnostics' snapshots/cons_*.npy glob hard-failed in three runs
          (P1 hotspots3_..._kappa4.5e-6T3_mu2.1e-7/N64_t2.0; P2
          blast_g1.667_kappa0.0216T3_mu1.008e-2_T01e-3/N64_t1.2 and
          blast_g1.667_kappa0.0216T3_mu1e-6_T01e-3/N64_t1.2). Found when
          regenerating lane PNGs.
Cause:    cons_t0_manager_buffer.npy (the t=0 conversion-check reference,
          no .json sidecar) was mapped into snapshots/; run_pilot.py in the
          same three runs also writes it to snapshots/.
Action:   2026-09-25: moved on ORCD with mv -n inside Slurm job 23904851
          to <run>/setup/cons_t0_manager_buffer.npy in all three runs, sha256
          equal before/after (P1 ca2f27b5...; both P2 b37728a7..., same t=0
          IC). None of the three setup/ folders holds a conversion.json (these
          runs record the t=0 check in tables/run_summary.json); buffer in setup/
          anyway. ORCD-wide check: no other snapshots/ file lacks a .json
          sidecar and there are no non-cons files. run_pilot.py in the three
          runs now writes the buffer to setup/; deployed with sha256 equal on
          both sides. PATH_MAP.md lines 362/516/573 updated (laptop and ORCD,
          sha equal). Diagnostics re-run with --out-root to ~/scratch, job
          23905415, no symlink view: exit 0 for all three.
          diagnostics.csv (and P1 step_history.csv) are byte-identical to the
          archive. summary.json differs by one string line only: the P1
          conservation label "snapshots_npy" -> "snapshots/"; the P2 case_dir
          is now a relative path instead of the old absolute one.
Rule:     restructure mappings classify every file by role (snapshot vs
          reference vs table), and the verification step runs each run's
          diagnostics end to end, not only a compile check.

## 2026-09-24 [e1-land] runplots: undefined front radii plotted as numbers (L016)
Symptom:  in the P2 family history_r_shock figure the K1_30 curve jumped
          0.04 -> 0.37 at t = 0.25 and dropped to "0" at t = 1.2; K1_30 has
          no shock.
Cause:    the lanes' diagnostics.csv carries sentinel numbers that mean
          "undefined": the argmax-of(-drho/dr) radius returns dx/2 = 0.0078
          when the argmax lands on the first cell (every C3-family lane at
          t = 0, K1_30 at t = 1.2), a single column switched between two
          different fronts (inner feature, then the outer pressure wave)
          while always flagged 'ok', and edge-clipped crossings read 0.4922.
          runplots passed them through as values; JSON sidecars wrote NaN
          (invalid JSON) rather than null. Nothing converted NaN to 0 — the
          numbers were sentinels in the source.
Action:   loaders.py reads the per-ray flags in diagnostics/fronts.csv and
          sets undefined entries to NaN (crossing radii with any axis ray
          'none'/'edge'; argmax radii on the first/last cell; r_shock at
          t = 0 for every lane); figures draw gaps, sidecars write null
          (allow_nan=False) and record source column + flags; K1_30 maps
          r_shock to its reported p = 2 p0 radius; tools/check_plots.py
          re-derives the undefined set independently from the raw csv and
          fronts.csv and fails on a number where the source is undefined
          (negative-tested on injected values); commit 0b0b83b; all 21 runs
          regenerated (histories) and pass.
Rule:     a diagnostic that can be undefined must write an explicit NaN/flag,
          never a sentinel number; every plotting/loading layer propagates
          undefined as NaN/null and renders it as a gap; a check re-derives
          the undefined set from the raw source.

## 2026-09-24 [e1-land] runplots: --sedov flag drew nothing
Symptom:  the Sedov overlay requested by --sedov never appeared.
Cause:    the reference array `exact` was never assigned in make_plots.py,
          so the overlay branch always saw None and silently skipped.
Action:   r_s(t) curve added to history_r_shock and r_s markers to the rho
          profiles; spec check "overlay present only on kappa0=0 runs" now
          passes on S and S_128.
Rule:     a requested overlay/option that renders nothing is a failure, not
          a no-op — check_plots.py asserts presence when the flag is set
          (make_plots writes plots/make_plots_options.json; make_plots
          raises if --sedov hits a kappa0=0 run without E0).

## 2026-09-24 [e1-land] runplots: HDF5 axis order misread
Symptom:  the supplied runplots loader split velocity along the wrong axis
          and read scalar fields untransposed; it passed its own end-to-end
          test.
Cause:    JAX-Fluids writes buffer.T to HDF5 (velocity stored
          (nz,ny,nx,3)); the package's synthetic test data was written in
          the layout the loader assumed, so the test could not catch it (a
          self-consistent mock — L011).
Action:   loaders.py transposes on read, matching the lanes' own
          diagnostics.py (h5-vs-buffer difference <= 5.6e-17 there); fixed
          before any figure was reported.
Rule:     any reader of solver output is validated against a file written
          BY THE SOLVER (and against an independent in-memory buffer), never
          only against synthetic data written by the same author's
          assumptions.

## 2026-09-24 [e1-land] P2 K0: finite-dt guard missed a NaN blow-up
Symptom:  in the constant-kappa lane K0, the 32^3 CPU pre-flight (job
          23692321) went negative in pressure at step 1 (min p -2.65e-4),
          produced 1808 non-finite cells, yet JAX-Fluids' dt stayed finite
          for steps 2-4 and then became -0.0; the run_pilot guard (abort
          only on non-finite dt) would not have fired, so a production run
          would have spun zero-length steps until the wall budget.
Cause:    (a) physics/numerics: with constant kappa the cold background
          keeps kappa = 0.216 (vs 2e-10 under kappa ∝ T^3); at 32^3 the tanh
          edge (delta = dx/4, contrast 1e3) is under-resolved and one
          explicit heat-flux step drains more energy from the adjacent cold
          cells than they hold (triage job 23692778: E + dt*rhs_E < 0 in 48
          cells; at 64^3 it stays positive, min 7.6e-4); (b) guard: -0.0 is
          finite, and a finite dt does not imply finite fields.
Action:   K0's run_pilot.py aborts on dt <= 0 or any non-finite per-step
          reduction (commit 2cdb9dd); the lane runs at 64^3, whose
          pre-flight passes (job 23693071).
Rule:     every step guard checks dt > 0 AND finiteness of the field
          reductions, not just isfinite(dt); new lanes copy the hardened
          guard, not the baseline one. Explicit conduction with a
          state-independent kappa on an under-resolved sharp front is not
          positivity-preserving — resolve the front or treat conduction
          implicitly.

## 2026-09-24 [e1-land] P2: CRLF file failed the deploy hash
Symptom:  lane C3's first deploy reported a sha256 mismatch for
          diagnostics.py (written by a sub-agent on Windows with CRLF line
          endings) against the committed LF bytes.
Cause:    a file authored outside the repo's .gitattributes LF pinning path
          (scratchpad copy) carried CRLF; deploy hashed the working-tree
          bytes.
Action:   converted to LF, redeployed, hashes matched before the run.
Rule:     every deploy compares sha256 of every file both sides and refuses
          to submit on any mismatch (this is what caught it); files authored
          by sub-agents are normalized to LF before commit.

## 2026-09-24 [e1-land] P2: parallel lanes cross-stamped provenance
Symptom:  lane C03's PROVENANCE.txt named lane S's commit (73c0232) because
          three lane supervisors committed to the same branch within the
          same minute and the stamp used `git log -1` (branch head), not the
          lane's own last commit.
Cause:    unscoped head lookup under concurrent commits.
Action:   stamp with `git log -1 -- <lane folder>` (path-scoped); caught and
          fixed before any job ran, so no run carries a wrong sha.
Rule:     provenance stamps are path-scoped to the code they cover whenever
          more than one lane commits to a branch; the job log's per-file
          sha256 block remains the byte-level anchor.

## 2026-09-24 [e1-land] P1 pre-flight dt off the formula by 1.9% (stored dt is the NEXT step's)
Symptom:  P1 thermal-wave pre-flight dt disagreed with the step-size formula
          by 1.9% (job 23679883).
Cause:    JAX-Fluids computes dt AFTER the RK stages from the new state and
          stores it for the NEXT step (simulation_manager.py:611-628); the
          pre-flight read it as the dt of the step just taken. Same offset
          explains E1 check-0's 0.6% "dt_after_step" mismatch.
Action:   logging shifted one step so each row carries the dt actually used;
          pre-flight then matched the formula to 7e-15 (commit 8c840dc).
Rule:     when reading a solver's stored dt, state whether it is the last
          step's or the next's, verified in the solver source, before
          comparing to a formula.

## 2026-09-23/24 [e1-land] E1 OOM rows labelled "missing" (unprotected stages)
Symptom:  16 of 18 production tasks (array 23614136) died with GPU
          RESOURCE_EXHAUSTED; every planned row showed "missing" in
          results.csv instead of "OOM".
Cause:    only per-quantity timing was inside the OOM try/except; state build
          and the direction recursion (u1, N1, N2, N3) were unprotected, so
          one OOM aborted the configuration; merge_E1.py mapped absent rows
          to "missing".
Action:   state build and each direction wrapped; rows record OOM:<stage>;
          everything not needing the missing direction still timed; merge
          propagates the exact status (commit e96f9b1; reruns 23668246,
          H200 23671534).
Rule:     every resource-failable stage is caught and yields a per-row
          status; "missing" is never emitted for a run that reported a
          failure (L016).

## 2026-09-23 [e1-land] E1 residual wrapper NaN from zero-padded halos
Symptom:  residual wrapper returned NaN in all six configurations while the
          JAX-Fluids stepper's own dt stayed finite (audit job 23588361).
Cause:    wrapper zero-padded the interior state into the halo buffer; rho=0
          halo cells gave NaN primitives, and the halo fill
          buffer*(1-mask)+halo*mask keeps NaN (NaN*0). The stepper never sees
          this: its buffers carry valid halos from the previous step.
Action:   pad with mode="wrap" (exact periodic halo content); wrapper then
          equals one EULER step of the SimulationManager to 1e-15 (check 0).
Rule:     any buffer re-created outside the solver's loop is filled with
          physically valid values before the solver's fill runs; check 0
          (wrapper vs stepper) is mandatory for every wrapper.

## 2026-09-23 [e1-land] E1 jet fails on HLLC (min Taylor rule does not broadcast)
Symptom:  jax.experimental.jet failed on the JAX-Fluids WENO5-Z/HLLC residual:
          "select cases must have the same shapes, got [(), (17,16,16)]"
          (CPU audit jobs 23589073, 23590727).
Cause:    in JAX 0.11.2, jet's _lax_min_taylor_rule broadcasts neither
          primals nor series terms, while _lax_max_taylor_rule broadcasts
          both; HLLC clips a face array against scalar 0 with jnp.minimum.
          A first override in e1_ad.py broadcast only the series, with a
          docstring falsely claiming it mirrored the max rule (L014).
Action:   one helper serving min and max, broadcasting primals and series,
          registered in our module (JAX/JAX-Fluids untouched); verified to
          machine precision vs nested jvp (jobs 23591841, 23592210).
Rule:     a patch that claims to mirror another rule is diffed line by line
          against that rule before it ships.

## 2026-07-23 [sgs-closure] Energy-budget term nearly added on wrong-setting evidence
Symptom:  supervisor recommended adding an energy-transfer loss term on the
          strength of FHIT literature (Jakhar Table 6).
Cause:    priority ranking "energy transfer is THE stability-critical budget
          in 2D" is doubly-periodic forced-turbulence evidence; in obstacle
          wakes the large-scale energy budget is dominated by shedding/body/
          sponge terms. Also found: per-crop <psi Pi> is gauge-sensitive and
          crop-capped. Caught by Sanaa.
Action:   demoted to decide-on-own-data: budget-error diagnostic
          (<omega eps>, <psi' eps> per member x region) rules on it.
Rule:     a result's SETTING is part of the result; no design change on
          imported priors when our own residuals can answer.
          (BUDGET_LOSS_DOCTRINE.md §4-5, LAB_DOCTRINE.md §7.4)

## 2026-07-23 [sgs-closure] V3 bundles two changes (declared confound)
Symptom:  V3CNN turns on psi_bar input AND EnsCon loss in one run.
Cause:    fire-ready chain authored during cluster outage; schedule over
          purity, accepted knowingly.
Action:   confound declared at commit time; attribution ablation (psi on,
          --enscon-beta 0) scheduled after the main run. Debt logged here
          until paid.
Rule:     one change at a time; bundled changes must be declared + ablation
          scheduled in the same breath. (LAB_DOCTRINE.md §4)

## 2026-07-23 [governance] (E-12) Session launched with wrong identity
Symptom:  a bare `claude` launch put a direct Opus session in the
          supervisor's seat, doing branch work solo.
Cause:    launch discipline, not infrastructure — the topology exists only
          through launch parameters.
Action:   model pinned in settings per checkout; identity check at session
          open; the agent's refusal to claim it was Fable is the behavior we
          keep.
Rule:     every session opens by stating model + role, refuses tasking on
          mismatch. (LAB_DOCTRINE.md §11)

## 2026-07 [paper] (E-13) Citation and math errors in the manuscript
Symptom:  Pade remark sign error; "order-q RK costs q evaluations" (false
          for q >= 5, Butcher barriers); B-series attributed to HNW §II.2
          (it is §II.12); a name-dropped source with no bibliography entry.
Cause:    claims written from memory, not verified in-session.
Action:   systematic claims audit: symbolic verification (sympy) for math,
          source verification (ToC/abstract level) for citations; all fixed;
          CLAIMS_AUDIT.md instituted with per-claim confidence flags.
Rule:     every citation ships with its verifying passage; memory-recalled
          claims are flagged, never smoothed. (LAB_DOCTRINE.md §8)

## 2026-07 [ops] (E-14) Attachment route silently delivering empty documents
Symptom:  multiple uploads arrived with no content.
Cause:    client-side attachment failure.
Action:   receipt verified (size/hash or repo fetch) before acting; work
          proceeded via repo fetch.
Rule:     never reconstruct or guess missing content; verify receipt first.
          (LAB_DOCTRINE.md §1)

## 2026-07 [temporal] (E-06) A-priori/a-posteriori contradiction (deriv-7 triage)
Symptom:  conditioned model looked worse a posteriori despite better
          a-priori numbers.
Cause:    unfloored-evaluation artifact, not a model regression — found by
          running the full diagnostics ladder before touching the model.
Action:   evaluation floored/fixed; numbers re-issued; model untouched.
Rule:     run every diagnostic before concluding; eval code is a suspect
          like any other. (LAB_DOCTRINE.md §3)

## 2026-07 [temporal] (E-07) Rollout stabilizer idea killed by mechanism
Symptom:  dissipative spectral projection proposed to stop rollout blow-ups.
Cause:    field-level forensics showed the rollout error is within-shell
          PHASE — invisible to an energy projection; the fix could not work.
Action:   KILL verdict recorded (IDEAS.md IDEA-002); GPU-hours saved.
Rule:     mechanism forensics before implementing any fix; ideas get ledger
          verdicts. (LAB_DOCTRINE.md §3, §7.5)

## 2026-07 [temporal] (E-04) NaNs in long rollouts — exposure-bias blow-up
Symptom:  NaNs deep into closure rollouts.
Cause:    triage protocol (first-NaN location/time; dt-halving: bug persists,
          blow-up retreats; float32/float64 comparison; energy history before
          the event) showed TRUE blow-ups at the envelope edge: loop gain
          ~2x/step from ~step 12 — exposure bias, not a code bug.
Action:   effort redirected from debugging to training-scheme design.
Rule:     NaN = bug-vs-blowup determination by evidence before any action.
          (LAB_DOCTRINE.md §5)

## 2026-07 [sims] (E-09) Convergence sweeps corrupted by spin-up chaos
Symptom:  cross-dt comparisons disagreed irreproducibly.
Cause:    chaotic spin-up amplifies numerical differences.
Action:   all sweeps restart from a shared DEVELOPED-flow snapshot;
          obstacle-flow comparisons use centerline norms with sponge/Brinkman
          fixed. Clean convergence orders recovered.
Rule:     CLAUDE.md rule 5; LAB_DOCTRINE.md §5.

## 2026-07 [infra] (E-02) Spectral grid tensors on CPU despite device arg
Symptom:  GPU runs silently slowed/broken.
Cause:    CartesianGrid's kx/ky/ksq buffers stay on CPU regardless of the
          device argument; constructor does not move them.
Action:   `grid.to(grid.device)` immediately after construction, all call
          sites.
Rule:     device placement is checked, never assumed. (LAB_DOCTRINE.md §5)

## 2026-07-22 [sgs-closure] GP eval crash-in-waiting: hardcoded feature dim
Symptom:  v1-era GP trainer hardcoded 20 input dims; any v2+ eval would
          crash on state_dict shapes.
Cause:    dimension baked in instead of read from the artifact.
Action:   dims made dynamic — eval reads dim from saved inducing points
          (commit 51e4151).
Rule:     shapes/dims are read from artifacts, never hardcoded twice.

## 2026-07 [sgs-closure] cp1252 byte killed two eval jobs
Symptom:  SyntaxError on the cluster; two eval jobs dead on arrival.
Cause:    a Windows-side patch introduced a cp1252-encoded byte into a
          Python file; mseas Python choked.
Action:   file fixed; remote AST parse gate made mandatory before every
          qsub of freshly-patched code.
Rule:     no submission of patched code without a remote `python -m py_compile`
          / AST gate. (branch brief)

## 2026-07 [sgs-closure] Mis-pathed submission
Symptom:  job submitted with a wrong path.
Cause:    path not verified against the remote tree before qsub.
Action:   qdel'd pre-start; paths now verified in the submit script.
Rule:     submit scripts resolve and test paths before qsub (sge-checker).

## 2026-07 [sgs-closure] Same-minute commit sweep resolved by force-push
Symptom:  two commits collided in the same minute; history diverged.
Cause:    concurrent commit from two stations.
Action:   resolved with a one-off force-push on the experiment branch.
Rule:     force-push remains RED (never on main, hook-blocked); on experiment
          branches only with explicit acknowledgment, and logged.

## 2026-07 [sgs-closure] Hollow R^2: full-RHS target inflated by the ring
Symptom:  full-RHS closure target gave high R^2 that did not reflect closure
          skill; ring/sponge commutator dominated the variance.
Cause:    target included body-force/sponge commutator terms the closure
          should not own; R^2 against a variance-dominated component is
          hollow.
Action:   target redefined to the Jacobian-only filtered commutator
          (Sanaa 07-13); all metrics re-based.
Rule:     check WHAT dominates the target variance before trusting any
          skill metric; targets contain only what the closure must model.

## 2026-07 [sgs-closure] One SVGP cannot serve near-wall and far-field
Symptom:  arm C/D/E ladder: single SVGP mediocre everywhere; heteroscedastic
          heads absorbed the signal.
Cause:    ~40x rms gap between near and far bands; one stationary GP cannot
          straddle it.
Action:   CNN-first architecture (Sanaa order 07-22): CNN mean + frozen
          sigma_loc(sdf) weighting, GP re-added as residual head only.
Rule:     model the mean with the mean model; GPs get residuals; nothing
          learnable in the loss weighting.

## 2026-07 [sgs-closure/sims] (E-03) Inlet reflection from the left boundary
Symptom:  waves propagating upstream from the left (inlet) contaminated the
          development region in cylinder runs.
Cause:    numerics, not physics — the first check (are v and omega actually
          zero at the inlet?) had not been run; the impulsive start excites
          the domain.
Action:   canonical sequence encoded: (1) verify inlet values; (2) if
          nonzero, hypothesize the ramp — analyze whether a ramp increase
          resolves it; (3) test a few ramps to confirm/exclude even if
          analysis says no; (4) if insufficient, move to a smoother ramp
          function. Sponge/Brinkman parameters held fixed across dt for
          comparability. Sponge analysis written up
          (docs/sponge_analysis.tex/pdf).
Rule:     artifact triage before physics interpretation: boundary values
          first, then lever-by-lever escalation with analysis preceding
          runs. (LAB_DOCTRINE.md §5)

## 2026-07 [sgs-closure] Cape near-wall stripes
Symptom:  striped near-wall error pattern at the cape, suspected reflection
          artifact.
Cause:    cape-tip separated shear layer — real flow feature, not the
          reflection; not post-hoc filterable either way.
Action:   diagnosed and recorded; near-wall band reported separately.
Rule:     near-wall and far-field are never mixed in one metric.
          (memory: cape-nearwall-stripes)

## 2026-07-23 [wiener/temporal] vn-penalty outweighed its trust anchor ~300:1
Symptom:  stability fine-tune drifting away from accuracy; anchor
          ineffective.
Cause:    lambda_anchor held at 0.03 (right for vn 0.1) while vn grew to 10.
Action:   anchor recalibrated to 0.4 at vn 10; proportional-scaling law
          declared binding.
Rule:     any penalty escalation carries a proportional trust-anchor
          escalation in the same change. (CLAUDE.md tri-objective law)

## 2026-07 [wiener/temporal] Chained warm-starts ratcheted accuracy away
Symptom:  kf4 Nddot rel error 0.02 -> 0.43 over 7 fine-tune generations,
          silently.
Cause:    each generation warm-started from the previous fine-tune; soft
          anchors hold a model near its warm PARENT, so drift compounds.
Action:   warm-start policy fixed: always from the accuracy-champion
          checkpoint.
Rule:     never chain warm starts. (CLAUDE.md tri-objective law)

## 2026-07 [temporal] Von Neumann certificate blind to the actual network
Symptom:  frozen-coefficient von Neumann analysis certified stability the
          rollout contradicted.
Cause:    the certificate linearized the analytic closure, not the trained
          network; the network Jacobian J_NN is what amplifies.
Action:   stability analysis + penalty moved to J_NN by autodiff
          (--vn-mode jnn); rho unit-tested against measured growth (Test A);
          paper corrected (commit d3c79c7).
Rule:     stability claims about an NN-augmented scheme use J_NN, never the
          analytic stand-in; every rho is validated against measured growth.

## 2026-07-03 [temporal] Quiescent-window poisoning destroyed a training run
Symptom:  deriv7_equalw_R3R4: destroyed feature mix, N3dot ~ 0.99, trained
          medians WORSE than init; Re25k looked catastrophic.
Cause:    9-33% of windows were quasi-zonal spin-up (J(psi,omega) ~ 0,
          targets 1e4-1e5x smaller); per-sample relative loss exploded on
          them; optimizer's cheapest move was shrinking ALL predictions
          toward zero. Re25k was the same artifact, not a bad member.
Action:   filter_quiescent_windows.py (target-norm + stack-roughness
          thresholds, splits backed up); retrain from physics init at
          lr 5e-5 with ALL members.
Rule:     never train/report on unfiltered per-sample relative metrics;
          spin-up is beta-dependent, t-start per member; filter is a
          mandatory pipeline stage. (CLAUDE.md rules 15-16)

## 2026-07 [temporal] Emitted unused time-orders exploded the model ~1e14
Symptom:  epoch-0 val ~ 1e14 after one Adam step.
Cause:    model emitted orders 4-6 (scaled 1/dt^4..6): ~1e18 Jacobian
          features; physics-init zeroed their mix weights but one Adam step
          put lr-sized weights on them.
Action:   ORDER CLIP: emit only orders 0..out_orders; all S snapshots kept
          per emitted row. Startup check: params=3,700, epoch-0 val O(1).
Rule:     never emit unused time-orders; never let gradients flow through
          1/dt^k-scaled features no output needs. (CLAUDE.md rule 14)

## 2026-07 [temporal] (E-08) Pooled S=7 val misread as model regression
Symptom:  pooled sweep val O(0.1-1) vs the old single-(member,dt) 2.6-4%
          reference read as a collapse; separately, pooled floors and
          ensemble R^2 (0.800) looked healthy while Re25k (past its
          convergence radius) and FPCape-sine (hysteresis outlier, R^2
          0.740, kurtosis ~1400) were failing.
Cause:    not comparable: the reference was dt=1e-3 (time-FD error
          invisible); the pool contains near/past-Delta-T* cells that are
          unlearnable by ANY network (stencil span 6dt exceeds Re25k's
          Delta-T* at dt=1.5e-2). Pooling hides the dominating and the
          failing member alike.
Action:   eval_deriv_by_root.py per-(member,dt,order) made the standard
          read; per-member breakdown + field plots made mandatory;
          convergence-radius theory documented.
Rule:     pooled numbers never carry a verdict; comparability requires same
          (member, dt, filter) cell. (CLAUDE.md rule 18, LAB_DOCTRINE.md §1)

## pre-2026-07 [infra] HDF5 dataset corruption/friction
Symptom:  HDF5-based data pipeline unreliable for the closure datasets.
Cause:    (historical) concurrent-access/complexity mismatch with cluster
          usage.
Action:   abandoned for per-sample .npz (fixD) and packed contiguous memmap
          .npy (ensemble).
Rule:     do not reintroduce HDF5. (CLAUDE.md Environment)

## pre-2026-07 [sims] 512^2 under-resolved for cylinder at Re >= 600
Symptom:  cylinder-flow results unreliable at 512^2.
Cause:    under-resolution.
Action:   1024^2 mandated for cylinder Re >= 600.
Rule:     CLAUDE.md rule 12.

## pre-2026-07 [cluster] (E-11) Jobs killed by wrong SGE flags
Symptom:  members died or queued forever; six killed members at once.
Cause:    wrong queue/resource flags (`ibamd.q`, `h_vmem`).
Action:   inviolable rule: GPU jobs `-q ibgpu.q -l gpu=1` only; PreToolUse
          guard hook blocks the forbidden flags before submission; the six
          members resubmitted cleanly.
Rule:     CLAUDE.md rule 1 + guard_bash.sh hook.

## pre-2026-07 [infra] (E-10) float32 floor under the closure target
Symptom:  training targets O(1e-9) sat below float32 epsilon.
Cause:    precision mismatch — catastrophic cancellation.
Action:   float64 end-to-end for closure math; float32 permitted only at
          disk write (upcast at load).
Rule:     CLAUDE.md rule 3.

## pre-2026-07 [infra] (E-01) PyYAML parsed 5e-3 as a string
Symptom:  config float silently a string; arithmetic crashed deep in the
          pipeline.
Cause:    YAML 1.1 resolver quirk.
Action:   always 5.0e-3 form + explicit float() casts on all YAML numeric
          lookups.
Rule:     CLAUDE.md rule 4.
