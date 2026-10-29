# SWITCH Job 2 -> Job 2N + Job 2P (Sonnet runbook)

STATUS: DRAFT. HOLD. Sanaa is reconsidering the disk layout (does in-loop training need the out-of-loop base
records at all?). Do NOT run steps 1-10 until the supervisor clears this file. Step 0 (disk pre-check) is read-only
and may be run on request.

Written 29 Oct by the Opus integrator. Laptop tree: branch g7port-3d, worktree
`C:/Users/mouza/AppData/Local/Temp/g7pj` (a junction; see 4a). `<C>` = the full sha of the commit the Sonnet makes
after this file; `<C8>` = its first 8 characters.

## Conventions
- ORCD access is the one route: `wsl.exe -e bash -c "ssh orcdw '<cmd>'"`. One command per call; no loops, no retries
  beyond what is written here. Never ssh ORCD any other way.
- Login node: only ls / stat / squeue / sacct / scancel / sbatch / dry runs / bounded du. Nothing else runs there.
- Names used below (on ORCD):
  - `MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme`
  - `POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4`
  - `OUT=$MAIN/experiments/S5_3d/g7port/run_v4`
  - `FS=$POOL/models/n2_v3_3d_newton/state/fit_state.pkl`
  - `T=$HOME/s5_trees/<C8>/Stable_implicit_ML_augmented_time_integration_scheme` (the new code tree, step 4)
- Every STOP below: stop, change nothing more, report to the supervisor.

## Step 0. Disk pre-check (FIRST; before the cancel)
Need: two in-loop data stages of about 105 GB each = 210 GB, on top of the ~100 GB base records already there.
```
df -h /orcd/pool/005/sanaamz
timeout 900 du -sh /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models
command -v orcd-quota && orcd-quota
command -v lfs && lfs quota -h -u $USER /orcd/pool/005
quota -s
```
- No ORCD quota command is recorded in the memory notes or the lane docs. Run the three quota lines as written (each
  is harmless if the tool is missing or reports nothing) and paste every output verbatim.
- free = the "Avail" column of df for that mount; quota left = (limit - used) from whichever quota tool reports
  the pool. Take the SMALLER of the two that exist.
- **STOP if free space or quota left is under 250 GB.** Also STOP if no number can be read for either.
- du runs on two named folders only (bounded, with timeout); never a wider search (memory: no front-end sweeps).

## Step 1. Pre-checks on Job 2 (27206406)
```
squeue -j 27206406 -o '%i %j %T %M %N'
stat -c '%s %y' /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_newton/state/fit_state.pkl
date
ls -l $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4/status/
tail -n 40 $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4/log/g7port_job2_train.27206406.log
```
- Job 2 must be RUNNING and in the Newton out-of-loop training (the log tail shows the
  `ml3d.g7.train N2 n2_v3_3d_newton` stage and epoch lines).
- `status/data_oof.ok.json` and `status/train_oof_picard.ok.json` must exist (Job 2P's entry gates). If
  train_oof_picard.ok.json is missing: STOP (2P cannot start; the switch makes no sense yet).
- Mid-epoch-safe: the fit_state.pkl mtime is recent, i.e. within one epoch time of `date` (the epoch period from the
  log's epoch lines). Record size and mtime: they are compared in step 3. If fit_state.pkl is missing or older than
  two epoch periods: STOP.
- Best moment to cancel: right after a new epoch line in the log (fit_state.pkl just written). Re-run the stat
  just before step 2; cancel only if the mtime is less than half an epoch old.

## Step 2. Cancel Job 2
```
scancel 27206406
squeue -j 27206406 -h -o '%i %T'          # repeat (once a minute, by hand) until it prints nothing
sacct -j 27206406 -X -n -o JobID,JobName,State,ExitCode,End
```
- Done when squeue prints nothing AND sacct State is CANCELLED (it may read `CANCELLED by <uid>`).
- Any other State (COMPLETED, FAILED, REQUEUED, PENDING): STOP.

## Step 3. fit_state.pkl intact
```
stat -c '%s %y' /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_newton/state/fit_state.pkl
ls -la /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_newton/state/
```
- Size > 0. Size and mtime equal to the step-1 values, or a LATER mtime with a size of the same order (the job wrote
  one more epoch before the signal). No `*.tmp*` leftover next to it newer than fit_state.pkl. Otherwise STOP.

## Step 4. Deploy the commit (coordinator, from the laptop) + sha check on ORCD
4a. On the laptop. deploy.sh's default `--wt` resolves wrongly through the junction (HANDOFF.md, the junction bug):
use a subst drive and pass `--wt` explicitly.
```
subst Q: C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\dee26a7a-e962-40bd-bc46-30a09a61cb0e\scratchpad\wt
bash Q:/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/deploy.sh --wt Q:/ --ref <C> --dest s5_trees/<C8> --dry-run
bash Q:/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/deploy.sh --wt Q:/ --ref <C> --dest s5_trees/<C8>
subst Q: /d
```
- Dry run: exit 0, no `REFUSE`, payload lists the files of the deploy list (handback), with the shas given there.
  The three drafts (`g7port_job2n_newton.slurm`, `g7port_job2p_picard.slurm`, `g7port_stages_v.sh`) must NOT be in
  the payload (they are untracked; deploy.sh ships committed bytes only). If any appears: STOP.
- Real run: expect `DEPLOY OK <n> files, commit <C> into .../s5_trees/<C8>/Stable_..._scheme`.
- Why `--dest` (a separate tree) and not in place: MAIN stays at the bytes Job 2 (10ace2fa) gated, so the rollback
  below needs no redeploy, and nothing a job may read is overwritten. The 2N / 2P slurms take the tree from
  `S5_CODE_ROOT`; OUT, POOL, the python env and the slurm log stay under MAIN by design.
4b. On ORCD:
```
cd $T && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 && echo MANIFEST_OK; head -1 $T/DEPLOY_COMMIT.txt
sha256sum $T/ml3d/g7/data.py $T/ml3d/g7/families.py $T/ml3d/g7/validate.py $T/ml3d/g7/train.py $T/experiments/S5_3d/g7port/job/g7port_job2N_newton_loop.slurm $T/experiments/S5_3d/g7port/job/g7port_job2P_picard_loop.slurm $T/experiments/S5_3d/g7port/job/g7port_stages_2N.sh $T/experiments/S5_3d/g7port/job/g7port_stages_2P.sh
ls $T/experiments/S5_3d/g7port/job/
```
- MANIFEST_OK; `commit <C>`; data.py b11ddada..., families.py 0f1cba78..., validate.py 57ad0d2d..., train.py
  56243601..., and the slurm / stages shas of the handback list. `ls` must not show g7port_job2n_newton.slurm,
  g7port_job2p_picard.slurm or g7port_stages_v.sh. Any mismatch: STOP.

## Step 5. No in-loop leftovers
```
ls -d /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/*_loop1* /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/*_loop1* 2>&1
ls $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4/status/
```
- The first must print only "No such file or directory" lines. **If any `*_loop1*` exists: STOP** (an old-draw
  leftover; Sanaa decides; never delete it).
- status/ must hold no `*_loop_*` ok mark and no `picard_writer.lock`. Otherwise STOP.

## Step 6. No Job 1 queued, no lane job running
```
squeue -u $USER -h -o '%i %j %T'
```
- No line with a name starting `g7port_job1_`, and no `g7port_job2_train`, `g7port_job2n_newton`,
  `g7port_job2p_picard`, `g7port_job2N_newton`, `g7port_job2P_picard_loop`. Otherwise STOP.

## Step 7. Strict dry runs (login node; no jax; writes only run_v4/json + run_v4/log)
```
cd $T/experiments/S5_3d/g7port/job && DRYRUN=1 G7_GUARD_STRICT=1 S5_CODE_ROOT=$T bash g7port_job2N_newton_loop.slurm > $OUT/log/dry_job2N_<C8>.txt 2>&1; echo DRY_RC=$?
cd $T/experiments/S5_3d/g7port/job && DRYRUN=1 P2_GUARD_STRICT=1 S5_CODE_ROOT=$T bash g7port_job2P_picard_loop.slurm > $OUT/log/dry_job2P_<C8>.txt 2>&1; echo DRY_RC=$?
grep -c '== sha ok' $OUT/log/dry_job2N_<C8>.txt $OUT/log/dry_job2P_<C8>.txt
grep -E '== STOP|REFUSED|WOULD REFUSE|would refuse' $OUT/log/dry_job2N_<C8>.txt $OUT/log/dry_job2P_<C8>.txt
tail -n 3 $OUT/log/dry_job2N_<C8>.txt $OUT/log/dry_job2P_<C8>.txt
```
- Each: DRY_RC=0; 37 `== sha ok`; the grep for STOP / refuse prints nothing; the first line shows
  `code root $T (deployed: commit <C>)`.
- 2N ends with `== JOB 2N: ALL STAGES PASSED (dry)`; 2P ends with `== job2P: ALL STAGES PASSED`.
- 2N prints `== guard ok: no ... job in the queue but this one (none)`.
- Any other result: do NOT sbatch; go to the rollback.

## Step 8. Submit both (one call each)
```
cd $T/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=$T g7port_job2N_newton_loop.slurm
cd $T/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=$T g7port_job2P_picard_loop.slurm
```
- Write `$T` out in full (`/home/sanaamz/s5_trees/<C8>/Stable_implicit_ML_augmented_time_integration_scheme`) in the
  actual command. Record both job ids. Submit 2N first; the 2P guard allows a 2N job, the 2N guard ignores 2P.

## Step 9. Queue check
```
squeue -u $USER -o '%i %j %T %M %N %R'
```
- Exactly the two new jobs `g7port_job2N_newton` and `g7port_job2P_picard_loop` (PENDING or RUNNING), no other
  g7port job. After each starts: `head -n 45` of its log
  `$OUT/log/<name>.<id>.log` shows 37 `== sha ok`, the GPU line, and (2N) the train_oof_newton stage RESUMING from
  fit_state.pkl (not epoch 0). If 2N starts at epoch 0: scancel it and STOP.

## Step 10. Report
Job ids, the step-0 numbers, the fit_state size/mtime before and after, the dry-run tails, the queue line.

## Rollback (a dry run fails, or the deploy fails, after the cancel)
- MAIN was not touched (the new commit went to `$T` via `--dest`), so MAIN still holds the 10ace2fa bytes that
  Job 2 gated. Resubmit Job 2 from MAIN exactly as it was submitted on 29 Oct:
```
cd $HOME/Stable_implicit_ML_augmented_time_integration_scheme && head -1 DEPLOY_COMMIT.txt     # must say commit 10ace2fa...
cd $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/job && DRYRUN=1 bash g7port_job2_train.slurm > ../run_v4/log/dry_job2_rollback.txt 2>&1; echo DRY_RC=$?
cd $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=$HOME/Stable_implicit_ML_augmented_time_integration_scheme g7port_job2_train.slurm
```
  - Expect DRY_RC=0, 36 `== sha ok`, 0 `== STOP` before the sbatch. Job 2 re-gates its finished Picard stage
    (ok mark) and resumes the Newton training from fit_state.pkl.
  - CHECK FIRST: the exact sbatch line of 27206406 is in `scratchpad/remote_submit_job2.sh` of the 29 Oct submitter
    session (LOG.md section 35). If its S5_CODE_ROOT was not MAIN, use that tree instead. If that file cannot be found,
    use the line above only after `head -1 DEPLOY_COMMIT.txt` shows 10ace2fa in the tree used.
- If the deploy was done IN PLACE into MAIN by mistake (no `--dest`): MAIN now has the new data.py / families.py /
  validate.py, and Job 2's sha gates STOP (exit 4). Then first redeploy the old commit in place:
  `deploy.sh --wt Q:/ --ref 10ace2fa` (coordinator, laptop; expect DEPLOY OK), then the three lines above.
- Never resubmit Job 2 while a 2N or 2P job is in the queue (both guards and Job 2 write the same Newton names).
