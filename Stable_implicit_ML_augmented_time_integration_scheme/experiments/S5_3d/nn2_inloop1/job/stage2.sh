#!/bin/bash
# stage2.sh -- in-loop round 1, STAGE 2: exact roots + training records (il_roots.py; helper D).  Run by il.slurm with
# il_env.sh sourced (IL_DATA_ROOT, IL_JOB, S5_CODE_ROOT, DJ_PY) after stage1/DONE.json exists.
# P worker processes on the ONE L40S (default 6, like generation), each with PREALLOCATE false and a per-process
# allocator cap XLA_PYTHON_CLIENT_MEM_FRACTION (default 0.14: 6 x 0.14 = 84 % of the card; n2d3's per-worker need
# 5.5 GB Newton Krylov basis + working set + 0.6 GB context <= 0.14 x 46 GB = 6.4 GB).  Rounds P, P/2, 1 retry any solve
# without a DONE (crash / OOM).  Writes $IL_DATA_ROOT/$IL_JOB/stage2/records/<flow>_N<NNN>/<solve>/r_XXX.npz (+ DONE.json
# per solve), stage2/drops.jsonl, stage2/DONE.json LAST.  Resumable: a requeue reruns this script from the top; solves
# with a DONE are skipped; an existing stage2/DONE.json = nothing to do.  rc 0 = success.
set -u
PY=${DJ_PY:?DJ_PY must be set}
CODE=${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/nn2_inloop1/code
JOB=${IL_DATA_ROOT:?IL_DATA_ROOT must be set}/${IL_JOB:-.}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=${IL_ROOTS_MEM_FRACTION:-0.14}
NP=${IL_ROOTS_NPROC:-6}
echo "== stage2 $(date)  job $JOB  code $CODE  nproc $NP  mem_fraction $XLA_PYTHON_CLIENT_MEM_FRACTION"
[ -f "$JOB/stage1/DONE.json" ] || { echo "== STOP: no stage1/DONE.json"; exit 3; }
[ -f "$JOB/stage2/DONE.json" ] && { echo "== stage2 DONE.json exists: nothing to do"; exit 0; }
sha256sum "$CODE/il_roots.py"
"$PY" -B "$CODE/il_roots.py" list --job "$JOB" --nproc "$NP"
"$PY" -B "$CODE/il_roots.py" run --job "$JOB" --nproc "$NP" --wait-s 0
rc=$?
echo "== stage2 rc $rc $(date)"
[ $rc -eq 0 ] && [ -f "$JOB/stage2/DONE.json" ] || exit $(( rc == 0 ? 1 : rc ))
exit 0
