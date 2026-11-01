# pack_fbs_n2rt -- one Slurm job for three independent 3-D jobs (1 Nov 2026)

## 1. What it is
- `pack.slurm` (mit_preemptable, 1 L40S, 400G, 24 h, --requeue, node3006 excluded, USR1 at 15 min before the limit)
  gates its own files, then sources `code/pack_parts.sh`.
- Parts, in order, from `code/pack_parts.tsv`: fallback study (tree 6e6a7660), conduction sweep (fixed tree be4a87c1,
  manifest cross-checked vs git 265/265 files), NN2 retrain (tree 1191d67f).  Each part = its OWN job script run as sbatch would run it
  (`cd <entry dir> && S5_CODE_ROOT=<tree> bash <entry>`): its sha gates, its stages script.  Nothing copied.
- Independence check (read from the stage scripts at the pinned commits): fbs writes only run_fb; cond3d only its
  run_20261101; n2rt only its run_20261101 + the n2rt pool.  All three only READ job 27483236's run_highq and/or the
  66884ca4 net.  No part reads another part's output; none reads full-T.

## 2. Resume and failure rules
- Before any part: every row's tree verified (manifest sha pin, DEPLOY_COMMIT.txt commit, every manifest file
  re-hashed in place, entry listed).  Any mismatch or a PENDING row: STOP, exit 4, nothing runs.
- Markers in `run_20261101/status/`: rc 0 -> `<name>.end` (skipped on requeue).  rc 4 (sha-gate STOP) -> `.end`,
  not retried.  Other rc -> `<name>.fail.1`, retried ONCE on the next requeue (a second failure -> `.end`).  Delete
  `.end` to rerun a part.  A failure is logged and the next part always runs.
- A part killed by a signal (>= 128), or any part running when the wrapper gets TERM, is not marked: on requeue it
  resumes by its own markers.
- USR1: the wrapper alone calls `scontrol requeue` (B: delivers to the batch shell only; the parts' traps never fire).
- The parts' OUT overrides (FBS_OUT, FBS_OLD, COND3D_OUT, N2RT_OUT) are unset: each part writes its default run dir.
  Trims (N2RT_ARMS, COND3D_SKIP_*) pass through and are printed.
- Wall: ~1 + ~5.5 + ~20.4 h = ~27 h > 23 h 45: at least one self-requeue, expected inside the retrain's cost stage
  (per-item resume) or train stage (per-epoch resume; the ~0.6 h pool load is repeated).

## 3. Review (fresh-context Opus, 1 Nov) and fixes
1. BLOCKING: a preempted part could be marked FAILED (python dies of TERM first; the stages turn it into rc 1 / 5 / 7).
   Fix: TERM trap sets TERMING and exits 143; after a nonzero rc the wrapper waits 10 s interruptibly before marking.
2. Every nonzero rc was final.  Fix: retry once (`.fail.1`), except rc 4.
3. OUT overrides could leak from the submit shell.  Fix: unset.
4. A CRLF table broke every part; a missing final newline dropped the last row.  Fix: STOP on CR; read the last line.
5. Entry match was a regex.  Fix: exact `grep -Fqx`.
6. The pack tree's commit was not checked against its dir.  Fix: STOP if `s5_trees/<c8>` != DEPLOY_COMMIT.txt.
7. Info: train resumes per epoch (ml3d/g7/train.py RESUME); stated above.

## 4. Tests
- `code/test_pack.sh` (laptop toy, fake trees + fake two-stage entries + fake scontrol): 39 checks pass under WSL bash
  (order, env/cwd, logs, failure independence, retry-once, requeue resume, USR1, the TERM race, CRLF, no final newline,
  env leak, every tree STOP, PENDING row, dry run writes nothing).
- Pins cross-checked: the two ORCD manifests (sha = the table pins) match `git show <commit>:<file>` for all 266 / 290
  files.
