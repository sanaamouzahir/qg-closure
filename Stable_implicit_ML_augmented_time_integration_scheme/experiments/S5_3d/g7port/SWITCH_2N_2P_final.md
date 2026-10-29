# SWITCH Job 2 -> Job 2N + Job 2P together (Sonnet runbook, FINAL, 29 Oct)

Supersedes SWITCH_2P.md and SWITCH_2N_2P.md (both kept, not used). Sanaa's ruling, 29 Oct:
1. Job 2 (27206406) runs on until train_oof_newton AND val_oof_newton are finished and saved.
2. The watch cancels Job 2 only once all 12 out-of-loop save checks pass (4 ok marks; per variant manifest.json,
   weights.pkl, weights sha = manifest; 2 val reports). Job 2's next stage is data_loop_picard with the OLD draw
   (g7port_stages.sh, `VARIANTS="picard newton"`: picard's loop data comes first; HOT cases first, ~1-2 min per run).
3. Then Job 2N (Newton in-loop) and Job 2P (Picard in-loop) are submitted together, from ONE new code tree.

`<C>` = the full sha of the commit the Sonnet makes from the handback file list; `<C8>` = its first 8 characters.

## What 2N does with Job 2's finished Newton stages (from g7port_stages_2N.sh; no retraining)
- train_oof_newton: `train_oof_newton.ok.json` exists AND `ml3d.g7.train check models/n2_v3_3d_newton --variant newton
  --loop 0` passes -> "re-gated, not redone". If the check failed it would rerun Job 2's `train N2` command, and
  train.py (lines 533-541) prints "complete model exists ...; nothing to do" for a complete model. So it never trains.
- val_oof_newton: ok mark AND `validate --regate --model models/n2_v3_3d_newton --splits val --also train --out
  json/val_oof_newton.json` passes -> "re-gated, not redone". Same splits/also as Job 2's run, so it matches. Job 2's
  reports carry no weights_sha256, and the regate then skips that one check by design (LOG.md section 36). If the
  regate failed, only the validation reruns (it overwrites json/val_oof_newton.json; no training).
- data_loop_newton: Job 2 never reached it (picard first, and the watch cancels before or inside data_loop_picard),
  so no data_loop_newton ok mark, no `records/n2_v3_3d_newton_loop1` and no `models/n2_v3_3d_newton_loop1*` can
  exist from Job 2. Step 2c checks it anyway. 2N writes only Newton names: records/n2_v3_3d_newton_loop1/ (its own
  chains, started from the read-only base chains), models n2_v3_3d_newton_loop1{,_warm,_fresh}, status *_newton
  marks, and job2N-tagged base re-check reports. Nothing in Job 2's picard leftovers or the quarantine is touched.
- Caveat: 2N's `haveok` does not check who wrote a mark (2P's `myok` does). Harmless tonight for the reason above;
  step 2c is the check that makes it safe.

## 2N and 2P side by side (from the code)
- 2N's guard refuses only `g7port_job2_train`, `g7port_job2n_newton` (draft), `g7port_job2N_newton` (a second 2N).
  2P's name `g7port_job2P_picard_loop` is not in it: allowed.
- 2P's guard refuses only `g7port_job2_train`, `g7port_job2p_picard` (draft), `g7port_job2P_picard_loop` (a second
  2P), then its own lock `status/picard_writer.lock`. 2N's name `g7port_job2N_newton` is allowed.
- Shared files: both read `records/n2_v3_3d_base/` and its chains (read only) and `status/data_oof.ok.json`. Both
  write `records/_setup/<case>/*.json` with the same bytes via tmp + os.replace (atomic, LOG.md section 36). Base
  re-check reports are job-tagged (`*_job2N` / `*_job2P`). Loop chains: `records/n2_v3_3d_<variant>_loop1/`, disjoint.

## Conventions
- ORCD route: `wsl.exe -e bash -c "ssh orcdw '<cmd>'"` only. Login node: ls / stat / mv / squeue / sacct / scancel /
  sbatch / dry runs / bounded du only.
- On ORCD:
  - `MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme`
  - `OUT=$MAIN/experiments/S5_3d/g7port/run_v4`, `STAT=$OUT/status`
  - `POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4`
  - `T=$HOME/s5_trees/<C8>/Stable_implicit_ML_augmented_time_integration_scheme` (the ONE new code tree, step 3)
  - Job 2's log: `$OUT/log/g7port_job2_train.27206406.log`
- STOP = change nothing more, report to the supervisor.

## ORCD call budget (for the supervisor to clear with Sanaa: this breaks the 1 call per 30 min rule)
- Step 0: 1 call.
- Step 1 (watch): 1 call per 3 min = 20 calls per hour, the save checks and the cancel included. Capped at
  MAX_POLLS = 160 (8 h). Length depends on how long train_oof_newton and val_oof_newton still take (2 h = 40 calls).
- Steps 2-7 after the cancel: about 9 calls (2: 2-3, 3: 1 deploy + 1 check, 4: 1, 5: 1, 6: 1, 7: 1).
- POLL_S=600 gives 6 calls per hour, at the price of up to 10 min of old-draw writes (quarantined in step 2b).

## Step 0. Disk check (before anything)
One call:
```
df -h /orcd/pool/005/sanaamz; timeout 900 du -sh /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models; command -v orcd-quota && orcd-quota; command -v lfs && lfs quota -h -u $USER /orcd/pool/005; quota -s
```
- Need: two slimmed in-loop data stages, ~100 GB each = ~200 GB, on top of the existing base records.
- Measured earlier today: ~350 GB free, and more is being freed now.
- Free = df "Avail" for that mount; quota left = limit - used from any quota tool that reports the pool; take the
  smaller. **STOP if under 250 GB** (200 GB need + margin) or if no number can be read.
- No ORCD quota command is recorded in memory or the lane docs; the three quota probes are harmless if absent.

## Step 1. Watch Job 2 and cancel it right after val_oof_newton (laptop)
```
cd C:/Users/mouza/AppData/Local/Temp/g7pj/experiments/S5_3d/g7port/job && bash watch_job2_cancel.sh
```
- Script: `experiments/S5_3d/g7port/job/watch_job2_cancel.sh` (laptop only). Each poll = ONE ssh call that prints the
  ok marks (train_oof_picard, val_oof_picard, train_oof_newton, val_oof_newton, data_loop_picard), a `failed.json` of
  train_oof_newton / val_oof_newton / data_loop_picard if any (older failed marks of other stages are ignored),
  `LOOPSTAGE <n>` = `grep -c "JOB 2 STAGE data_loop_picard"` on Job 2's log, and Job 2's squeue state.
- The poll that first sees `status/val_oof_newton.ok.json` first verifies, in the same call, that ALL out-of-loop
  results are saved (Sanaa's rule, 29 Oct). Each check prints a `CHK PASS` or `CHK FAIL` line:
  - ok marks `$STAT/{train_oof_picard,train_oof_newton,val_oof_picard,val_oof_newton}.ok.json` all exist;
  - for `$POOL/models/n2_v3_3d_picard` and `$POOL/models/n2_v3_3d_newton`: manifest.json and weights.pkl exist, and
    sha256sum of weights.pkl = the manifest's weights_sha256 (the same grep as step 2a);
  - the out-of-loop validation reports `$OUT/json/val_oof_picard.json` and `$OUT/json/val_oof_newton.json` exist.
- Only if every check passes, still in that call: `scancel 27206406`; squeue every 15 s (max 10 min) until gone;
  `LOOPSTAGE_AFTER`; sacct. If any check fails: no scancel, the call prints `NOCANCEL` and the watch exits 8.
- Poll log: `./watch_job2.log` (in the job folder; do not commit it).
- Exit codes:
  - 0: cancelled and gone. Check that the sacct line says CANCELLED; any other State: STOP. Go on to step 2.
  - 2: Job 2 left the queue without val_oof_newton.ok.json (failed or ended); nothing cancelled. STOP.
  - 3: a failed mark appeared; nothing cancelled. STOP.
  - 4: data_loop_picard.ok.json exists: the whole old-draw stage finished (cancelled anyway). STOP.
  - 5: not gone 10 min after scancel. STOP (do not scancel again without the supervisor).
  - 6: three ssh calls in a row failed. STOP (do not retry in a loop; fail2ban).
  - 7: MAX_POLLS reached; nothing cancelled. Report; the supervisor decides whether to re-arm.
  - 8: val_oof_newton.ok.json exists but a save check failed (marks, models or reports incomplete); NOT cancelled.
    STOP and report every `CHK` line of the last poll. Job 2 runs on into data_loop_picard and may write old-draw
    data meanwhile: the accepted cost, it is quarantined in step 2b. Do not re-arm or scancel without the supervisor.
- Job 2 on mit_preemptable may be preempted and requeued: squeue then shows PENDING; the watch goes on (only an
  empty squeue line ends it).
- Do not run the watch twice at once.

## Step 2. What Job 2 left behind (one call to read, one to move)
2a. Read:
```
ls -l $STAT/train_oof_newton.ok.json $STAT/val_oof_picard.ok.json $STAT/val_oof_newton.ok.json $STAT/data_loop_picard.ok.json; sha256sum $POOL/models/n2_v3_3d_newton/weights.pkl; grep -o '"weights_sha256": *"[0-9a-f]*"' $POOL/models/n2_v3_3d_newton/manifest.json; sha256sum $POOL/models/n2_v3_3d_picard/weights.pkl; grep -o '"weights_sha256": *"[0-9a-f]*"' $POOL/models/n2_v3_3d_picard/manifest.json; ls -ld $POOL/records/n2_v3_3d_picard_loop1 $POOL/models/n2_v3_3d_picard_loop1*; ls $POOL/records/n2_v3_3d_picard_loop1/*/ 2>/dev/null | head -50; ls $STAT/ | grep -i -E "loop|lock"; tail -n 30 $OUT/log/g7port_job2_train.27206406.log
```
- The 3 ok marks exist: train_oof_newton, val_oof_picard, val_oof_newton. Otherwise STOP.
- **`data_loop_picard.ok.json` exists: STOP** (the old-draw stage finished).
- Newton: weights.pkl sha = the manifest's weights_sha256. Picard: same. Record both shas in the report.
  A mismatch or a missing file: STOP.
- No other `*_loop_*` ok mark and no `picard_writer.lock` in status/. Otherwise STOP.

2b. Quarantine (only if 2a shows `records/n2_v3_3d_picard_loop1` or any `models/n2_v3_3d_picard_loop1*`). MOVE,
never delete. Same filesystem, so mv is a rename. One call, with `Q` fixed once:
```
Q=/orcd/pool/005/sanaamz/S5_3d/g7port/v4/quarantine/job2_oldraw_$(date +%Y%m%d_%H%M%S); mkdir -p $Q/records $Q/models && { echo "moved by SWITCH_2P.md step 2b, $(date), after scancel of Job 2 27206406 (old draw thirds)"; ls -laR /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_picard_loop1 2>/dev/null; ls -ld /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1* 2>/dev/null; } > $Q/MOVED.txt; [ -e /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_picard_loop1 ] && mv /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_picard_loop1 $Q/records/ && echo "mv records/n2_v3_3d_picard_loop1 -> $Q/records/" >> $Q/MOVED.txt; for m in /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1*; do [ -e "$m" ] && mv "$m" $Q/models/ && echo "mv $m -> $Q/models/" >> $Q/MOVED.txt; done; cat $Q/MOVED.txt | tail -5; ls -ld /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_picard_loop1 /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1* 2>&1; echo Q=$Q
```
- After the move, the last ls must print only "No such file or directory". Record `Q` and MOVED.txt's tail in the
  report.
- Not moved, by design: `records/_setup/<case>/*.json` (shared, written with the same bytes by every make_case) and
  Job 2's logs.

2c. Newton leftovers (read, in the 2a call or one more):
```
ls -ld /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_newton_loop1 /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_newton_loop1* $STAT/data_loop_newton.ok.json $STAT/train_loop_newton.ok.json $STAT/val_loop_newton.ok.json 2>&1
```
- Must print only "No such file or directory" lines. Anything present: STOP (not expected: Job 2 never reaches
  data_loop_newton; 2N would trust such a mark, see the caveat at the top).

## Step 3. Deploy ONE separate tree with both jobs (coordinator, laptop); MAIN keeps Job 2's bytes
```
subst Q: C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\dee26a7a-e962-40bd-bc46-30a09a61cb0e\scratchpad\wt
bash Q:/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/deploy.sh --wt Q:/ --ref <C> --dest s5_trees/<C8> --dry-run
bash Q:/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/deploy.sh --wt Q:/ --ref <C> --dest s5_trees/<C8>
subst Q: /d
```
- Default paths (no `--paths`): the payload is every tracked file under integrators, ml3d, experiments/S5_3d plus
  deploy_extra.txt, so it holds both jobs' slurms, stage scripts and every gated file.
- The subst drive and the explicit `--wt` are needed because deploy.sh's default `--wt` breaks through the g7pj
  junction (HANDOFF.md). Never use the junction path for deploy.sh.
- Dry run: exit 0, no REFUSE. The payload must NOT contain g7port_job2n_newton.slurm, g7port_job2p_picard.slurm or
  g7port_stages_v.sh (untracked drafts). Otherwise STOP.
- Real run: `DEPLOY OK <n> files, commit <C> into .../s5_trees/<C8>/Stable_..._scheme`.
- Then one ORCD call:
```
cd $T && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 && echo MANIFEST_OK; head -1 DEPLOY_COMMIT.txt; sha256sum ml3d/g7/data.py ml3d/g7/families.py ml3d/g7/validate.py ml3d/g7/train.py experiments/S5_3d/g7port/job/g7port_job2N_newton_loop.slurm experiments/S5_3d/g7port/job/g7port_stages_2N.sh experiments/S5_3d/g7port/job/g7port_job2P_picard_loop.slurm experiments/S5_3d/g7port/job/g7port_stages_2P.sh; ls experiments/S5_3d/g7port/job/
```
- Expect MANIFEST_OK, `commit <C>`, data.py ff12b0af..., families.py 0f1cba78..., validate.py 57ad0d2d...,
  train.py 56243601..., and the 2N / 2P slurm and stages shas of the handback list. No draft in the ls. Otherwise STOP.

## Step 4. No other lane job
```
squeue -u $USER -h -o '%i %j %T'
```
- No `g7port_job1_*`, `g7port_job2_train`, `g7port_job2n_newton`, `g7port_job2p_picard`, `g7port_job2N_newton`,
  `g7port_job2P_picard_loop`. Otherwise STOP.

## Step 5. Strict dry runs of both (login node; no jax; write only run_v4/json and run_v4/log)
One call:
```
cd $T/experiments/S5_3d/g7port/job && DRYRUN=1 G7_GUARD_STRICT=1 S5_CODE_ROOT=$T bash g7port_job2N_newton_loop.slurm > $OUT/log/dry_job2N_<C8>.txt 2>&1; echo DRY_RC_2N=$?; DRYRUN=1 P2_GUARD_STRICT=1 S5_CODE_ROOT=$T bash g7port_job2P_picard_loop.slurm > $OUT/log/dry_job2P_<C8>.txt 2>&1; echo DRY_RC_2P=$?; grep -c '== sha ok' $OUT/log/dry_job2N_<C8>.txt $OUT/log/dry_job2P_<C8>.txt; grep -E '== STOP|REFUSED|WOULD REFUSE|would refuse' $OUT/log/dry_job2N_<C8>.txt $OUT/log/dry_job2P_<C8>.txt; head -1 $OUT/log/dry_job2N_<C8>.txt $OUT/log/dry_job2P_<C8>.txt; tail -n 2 $OUT/log/dry_job2N_<C8>.txt $OUT/log/dry_job2P_<C8>.txt
```
- Expect DRY_RC_2N=0 and DRY_RC_2P=0; 37 `== sha ok` in each; the STOP/refuse grep prints nothing; both first lines
  name `code root $T (deployed: commit <C>)`.
- 2N ends with `== JOB 2N: ALL STAGES PASSED (dry)`; 2P ends with `== job2P: ALL STAGES PASSED`.
- A dry run never skips a stage (it prints every command), so the "re-gated, not redone" lines appear only in the
  real logs (step 7).
- Any other result: do NOT sbatch either; see Rollback.

## Step 6. Submit 2N, then 2P (one call; write `$T` out in full: `/home/sanaamz/s5_trees/<C8>/Stable_implicit_ML_augmented_time_integration_scheme`)
```
cd $T/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=$T g7port_job2N_newton_loop.slurm && sbatch --export=ALL,S5_CODE_ROOT=$T g7port_job2P_picard_loop.slurm; squeue -u $USER -o '%i %j %T %M %N %R'
```
- If the 2N sbatch fails, the `&&` stops the 2P sbatch: STOP and report.
- squeue: exactly two lane jobs, `g7port_job2N_newton` and `g7port_job2P_picard_loop`, PENDING or RUNNING. Record
  both ids.

## Step 7. First-log check (one call once both have started)
```
head -n 80 $OUT/log/g7port_job2N_newton.<id2N>.log; head -n 80 $OUT/log/g7port_job2P_picard_loop.<id2P>.log
```
- Each: 37 `== sha ok`, the GPU line, no `== STOP`.
- 2N: `train_oof_newton: ok mark + model check passed: re-gated, not redone` and `val_oof_newton: ok mark + report
  re-gated, not redone`, then data_loop_newton generating with `--loop-draw qquota`. If 2N shows a `ml3d.g7.train N2`
  RUN line or epoch lines for n2_v3_3d_newton: scancel 2N only and STOP.
- 2P: `oof Picard weights <sha> pinned`, val_oof_picard re-gated, data_loop_picard generating with `--loop-draw qquota`.

## Step 8. Report
Step-0 numbers; the watch's last poll (all 12 CHK lines) and the sacct line; Newton and Picard weight shas; Q and
MOVED.txt (or "nothing to move"); the step 2c result; DEPLOY OK line; both dry-run tails; both job ids and the queue
line; the step-7 lines.

## Rollback
- **Before the cancel** (the watch stopped with 2, 3, 6, 7 or 8): nothing was changed by us. Report.
- **After the cancel, a deploy or dry-run failure:** submit NEITHER job, and do NOT resubmit Job 2: its next stage
  is the old-draw data_loop_picard, which tonight's plan replaces. The out-of-loop nets and both val stages are done
  and saved, so nothing is lost by waiting. Leave the queue empty, report; the laptop side fixes, recommits and
  redeploys to a NEW `--dest s5_trees/<newC8>`; then repeat steps 3-7.
- **Only one dry run fails:** submit neither (the plan is both together) unless the supervisor says otherwise.
- **If Sanaa wants Job 2's old plan back instead:** move the quarantined folders back first (the exact reverse of
  MOVED.txt: `mv $Q/records/n2_v3_3d_picard_loop1 $POOL/records/` and each `mv $Q/models/<m> $POOL/models/`). Then from
  MAIN (untouched, still 10ace2fa), after `head -1 $MAIN/DEPLOY_COMMIT.txt` shows 10ace2fa and
  `DRYRUN=1 bash g7port_job2_train.slurm` gives rc 0, 36 `== sha ok` and no STOP:
  `cd $MAIN/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=$MAIN g7port_job2_train.slurm`.
  Check first that 27206406 was submitted with S5_CODE_ROOT=MAIN (the 29 Oct submitter's
  `scratchpad/remote_submit_job2.sh`, LOG.md section 35).
- **If 2N or 2P fails after it starts:** its stages resume and re-gate on restart (requeue). A 2N gate STOP writes
  `status/<stage>.failed.json`, a 2P one `status/<stage>.failed_job2P.json`. Report; the other job runs on. Never
  resubmit Job 2 while 2N or 2P is in the queue (Job 2 writes both variants' names).
