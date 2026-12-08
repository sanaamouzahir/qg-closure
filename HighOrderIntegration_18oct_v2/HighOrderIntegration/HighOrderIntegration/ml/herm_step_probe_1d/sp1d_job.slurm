#!/bin/bash
#SBATCH -J sp1d
#SBATCH -p mit_normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
# sp1d_job.slurm -- ONE ORCD CPU job: the 1-D HERM step probe (TRAINING_DATA_SPEC 8 Dec 2026).  Part A = the census identity
# (2 locked rungs rerun, compared bit for bit with the rec1d census); part B = the three 1-D additions (drive_new_case, ladder_3c,
# reference at dt_min / 4, 8x leg on RD M 1024).  PART A alone = the switch that skips the unconfirmed additions.
# CODE: git only.  The launcher is taken from git at COMMIT (ml/herm_step_probe_1d/sp1d_launch.sh, which pins the whole package
# from git blobs at COMMIT and refuses to run if its own bytes differ from that blob); this script must equal its blob too.
# LAUNCH (login node; the -o folder must exist):
#   sbatch -o <log dir>/sp1d_%j.out sp1d_job.slurm REPO COMMIT RUN PART [CENSUS]
# TIME (evidence: rec1d census row.json wall_s, job 31545391, wall linear in N fitted per (case, grid)): part B worst case (8 up +
# 3 down runs per drive, reference 4 x N_max, 8x leg on RD M1024) ~0.11 CPU-h of runs (~150 runs); critical path = the longest
# sequential drive (two-front-like M2048, ~85 s) + D eigvals (dense 2048^2, < 30 s); + unit tests (~20 s) + pinning (~1 min)
# -> ~5 min; x 1.5 = 8 min; 20 min asked (start-up / filesystem margin).  Part A alone: < 2 min.  MEMORY: one worker
# < 0.5 GB (M 2048, eigvals of a 2048^2 dense L = 32 MB); 16 workers -> 32G.
# Self-requeue: USR1 (300 s before the limit) or TERM (preemption) -> the launcher forwards TERM to the job (pool terminated,
# exit 75), then `scontrol requeue`; every run resumes from its DONE marker.  No afterok chains.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 2; }
[ $# -ge 4 ] || die "usage: sbatch sp1d_job.slurm REPO COMMIT RUN PART [CENSUS]"
REPO="$1"; COMMIT="$2"; RUN="$3"; PART="$4"; CENSUS="${5:-}"
SCR=/orcd/scratch/orcd/010/sanaamz
REL=HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/ml/herm_step_probe_1d
[ -n "${SLURM_JOB_ID:-}" ] || die "a job script: sbatch it"
case "$RUN" in "$SCR"/herm_step_probe/*) ;; *) die "RUN must lie under $SCR/herm_step_probe/: $RUN";; esac
case "$RUN" in /orcd/pool*|*/../*|*/..) die "RUN refused: $RUN";; esac
git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null || die "commit $COMMIT not in $REPO (fetch the pushed branch first)"
FULL="$(git -C "$REPO" rev-parse "$COMMIT^{commit}")"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/sp1d_job.slurm" | cmp -s - "$0" || die "this script differs from $REL/sp1d_job.slurm at $FULL"
mkdir -p "$RUN/launcher" || die "mkdir $RUN"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/sp1d_launch.sh" > "$RUN/launcher/sp1d_launch.sh" || die "git show sp1d_launch.sh"
echo "sp1d job $SLURM_JOB_ID seg ${SLURM_RESTART_COUNT:-0} on $(hostname) $(date -u +%FT%TZ): RUN $RUN commit $FULL part $PART census ${CENSUS:-none}"
LP=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  [ -n "$LP" ] && kill -TERM "$LP" 2>/dev/null
  for i in $(seq 120); do kill -0 "$LP" 2>/dev/null || break; sleep 1; done
  scontrol requeue "$SLURM_JOB_ID" 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
SP1D_REPO="$REPO" bash "$RUN/launcher/sp1d_launch.sh" "$RUN" "$FULL" "${SLURM_CPUS_PER_TASK:-16}" "$PART" $CENSUS &
LP=$!
wait $LP; RC=$?
while kill -0 "$LP" 2>/dev/null; do wait $LP; RC=$?; done
echo "sp1d: launcher exit $RC ($(date -u +%FT%TZ)); rows: $RUN/job/probe_rows.csv; search: $RUN/job/search/; identity: $RUN/job/identity.json"
exit $RC
