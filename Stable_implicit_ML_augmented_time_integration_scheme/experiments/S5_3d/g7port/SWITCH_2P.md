# SWITCH Job 2 -> Job 2P only (Sonnet runbook, 29 Oct, ready by 19:00)

Supersedes SWITCH_2N_2P.md for tonight (that file is kept, not used). Sanaa's plan, 29 Oct:
1. Job 2 (27206406) runs on until train_oof_newton AND val_oof_newton are finished and saved.
2. Only then is Job 2 cancelled. Its next stage is data_loop_picard with the OLD draw (g7port_stages.sh lines 85-95).
   HOT cases come first at ~1-2 min per run, so a picard_loop1 run and its _chain.json can appear within minutes.
3. Then ONLY Job 2P is submitted (Picard in-loop stages, warm start). Job 2N is NOT submitted tonight.

`<C>` = the full sha of the commit the Sonnet makes from the handback file list; `<C8>` = its first 8 characters.

## Conventions
- ORCD route: `wsl.exe -e bash -c "ssh orcdw '<cmd>'"` only. Login node: ls / stat / mv / squeue / sacct / scancel /
  sbatch / dry runs / bounded du only.
- On ORCD:
  - `MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme`
  - `OUT=$MAIN/experiments/S5_3d/g7port/run_v4`, `STAT=$OUT/status`
  - `POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4`
  - `T=$HOME/s5_trees/<C8>/Stable_implicit_ML_augmented_time_integration_scheme` (the new code tree, step 3)
  - Job 2's log: `$OUT/log/g7port_job2_train.27206406.log`
- STOP = change nothing more, report to the supervisor.

## ORCD call budget (for the supervisor to clear with Sanaa: this breaks the 1 call per 30 min rule)
- Step 0: 1 call.
- Step 1 (watch): 1 call per 3 min = 20 calls per hour, the cancel included (it runs inside the poll call that first
  sees val_oof_newton.ok.json). Capped at MAX_POLLS = 160 (8 h). Unknown length: it depends on how long
  train_oof_newton and val_oof_newton still take. Example: 2 h left = 40 calls.
- Steps 2-6 after the cancel: about 8 calls (2: 2-3, 3: 1 deploy + 1 check, 4: 1, 5: 1, 6: 1, +1 per log look).
- A slower watch (POLL_S=600 -> 6 calls per hour) is possible, at the price of up to 10 min of old-draw writes
  before the cancel. Those writes are quarantined in step 2 either way, so nothing is lost but GPU time.

## Step 0. Disk check (before anything)
One call:
```
df -h /orcd/pool/005/sanaamz; timeout 900 du -sh /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models; command -v orcd-quota && orcd-quota; command -v lfs && lfs quota -h -u $USER /orcd/pool/005; quota -s
```
- Measured earlier today: ~350 GB free. 2P's in-loop data stage needs about 105 GB.
- Free = df "Avail" for that mount; quota left = limit - used from any quota tool that reports the pool; take the
  smaller. **STOP if under 250 GB** (supervisor's threshold, kept) or if no number can be read.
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

## Step 3. Deploy the commit to a SEPARATE tree (coordinator, laptop); MAIN keeps Job 2's bytes
```
subst Q: C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\dee26a7a-e962-40bd-bc46-30a09a61cb0e\scratchpad\wt
bash Q:/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/deploy.sh --wt Q:/ --ref <C> --dest s5_trees/<C8> --dry-run
bash Q:/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/deploy.sh --wt Q:/ --ref <C> --dest s5_trees/<C8>
subst Q: /d
```
- The subst drive and the explicit `--wt` are needed because deploy.sh's default `--wt` breaks through the g7pj
  junction (HANDOFF.md). Never use the junction path for deploy.sh.
- Dry run: exit 0, no REFUSE. The payload must NOT contain g7port_job2n_newton.slurm, g7port_job2p_picard.slurm or
  g7port_stages_v.sh (untracked drafts). Otherwise STOP.
- Real run: `DEPLOY OK <n> files, commit <C> into .../s5_trees/<C8>/Stable_..._scheme`.
- Then one ORCD call:
```
cd $T && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 && echo MANIFEST_OK; head -1 DEPLOY_COMMIT.txt; sha256sum ml3d/g7/data.py ml3d/g7/families.py ml3d/g7/validate.py ml3d/g7/train.py experiments/S5_3d/g7port/job/g7port_job2P_picard_loop.slurm experiments/S5_3d/g7port/job/g7port_stages_2P.sh; ls experiments/S5_3d/g7port/job/
```
- Expect MANIFEST_OK, `commit <C>`, data.py ff12b0af..., families.py 0f1cba78..., validate.py 57ad0d2d...,
  train.py 56243601..., and the 2P slurm / stages shas of the handback list. No draft in the ls. Otherwise STOP.

## Step 4. No other lane job
```
squeue -u $USER -h -o '%i %j %T'
```
- No `g7port_job1_*`, `g7port_job2_train`, `g7port_job2p_picard`, `g7port_job2P_picard_loop`, `g7port_job2n_newton`,
  `g7port_job2N_newton`. Otherwise STOP.

## Step 5. 2P strict dry run (login node; no jax; writes only run_v4/json and run_v4/log)
One call:
```
cd $T/experiments/S5_3d/g7port/job && DRYRUN=1 P2_GUARD_STRICT=1 S5_CODE_ROOT=$T bash g7port_job2P_picard_loop.slurm > $OUT/log/dry_job2P_<C8>.txt 2>&1; echo DRY_RC=$?; grep -c '== sha ok' $OUT/log/dry_job2P_<C8>.txt; grep -E '== STOP|REFUSED|would refuse' $OUT/log/dry_job2P_<C8>.txt; head -2 $OUT/log/dry_job2P_<C8>.txt; tail -n 3 $OUT/log/dry_job2P_<C8>.txt
```
- Expect DRY_RC=0; 37 `== sha ok`; the STOP/refuse grep prints nothing; the first line names
  `code root $T (deployed: commit <C>)`; the last line `== job2P: ALL STAGES PASSED`.
- Any other result: do NOT sbatch; see Rollback.

## Step 6. Submit 2P only, then squeue
One call (write `$T` out in full: `/home/sanaamz/s5_trees/<C8>/Stable_implicit_ML_augmented_time_integration_scheme`):
```
cd $T/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=$T g7port_job2P_picard_loop.slurm; squeue -u $USER -o '%i %j %T %M %N %R'
```
- Exactly one lane job: `g7port_job2P_picard_loop`, PENDING or RUNNING. Record its id.
- When it starts (one later call): `head -n 60 $OUT/log/g7port_job2P_picard_loop.<id>.log` shows 37 `== sha ok`, the
  GPU line, `oof Picard weights <sha> pinned`, val_oof_picard re-gated (not redone), and data_loop_picard generating
  with `--loop-draw qquota`.

## Step 7. Report
Step-0 numbers; the watch's last poll and the sacct line; the 3 ok marks; Newton and Picard weight shas; Q and
MOVED.txt (or "nothing to move"); DEPLOY OK line; dry-run tail; the 2P job id and queue line.

## Rollback
- **Before the cancel** (the watch stopped with 2, 3, 6 or 7): nothing was changed. Report.
- **After the cancel, a deploy or dry-run failure:** do NOT resubmit Job 2. Its next stage is the old-draw
  data_loop_picard, which is exactly what tonight's plan replaces. The out-of-loop nets and their val stages are done
  and saved, so nothing is lost by waiting. Leave the queue empty, report, and the laptop side fixes, recommits and
  redeploys to a NEW `--dest s5_trees/<newC8>`; then repeat steps 3-6.
- **If Sanaa wants Job 2's old plan back instead:** move the quarantined folders back first (the exact reverse of
  MOVED.txt: `mv $Q/records/n2_v3_3d_picard_loop1 $POOL/records/` and each `mv $Q/models/<m> $POOL/models/`). Then from
  MAIN (untouched, still 10ace2fa), after `head -1 $MAIN/DEPLOY_COMMIT.txt` shows 10ace2fa and
  `DRYRUN=1 bash g7port_job2_train.slurm` gives rc 0, 36 `== sha ok` and no STOP:
  `cd $MAIN/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=$MAIN g7port_job2_train.slurm`.
  Check first that 27206406 was submitted with S5_CODE_ROOT=MAIN (the 29 Oct submitter's
  `scratchpad/remote_submit_job2.sh`, LOG.md section 35). Job 2 re-gates its finished stages from their ok marks.
- **If 2P fails after it starts:** its stages resume and re-gate on restart (requeue). A gate STOP writes
  `status/<stage>.failed_job2P.json`. Report; never resubmit Job 2 while 2P is in the queue.
