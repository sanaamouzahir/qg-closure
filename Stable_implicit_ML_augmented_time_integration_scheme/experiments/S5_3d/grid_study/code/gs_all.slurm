#!/bin/bash
# Grid study, ALL of the first round in ONE job (Sanaa 11 Nov): 64^3, 128^3, 256^3 of high-q Taylor-Green (TGV),
# low-q Taylor-Green (TGC) and Kelvin-Helmholtz (KH), plus 64^3 / 128^3 at dt/2 (time-error size).  512^3 deferred.
# Node: 3 x H200 141 GB on ONE node of mit_preemptable (per-user cap there: 4 GPUs, 1024 CPUs; mit_normal_gpu caps a user
# at 2 GPUs / 32 CPUs and the low-q lane already holds one).  Lanes (one GPU each, processes packed by measured memory):
#   GPU 0: KH 256^3 alone                                   (the critical path: 3264 steps x ~2.4-2.9 s)
#   GPU 1: TGV 256^3 + wave 1 of the small runs             (6 x 64^3 [dt, dt/2] + 3 x 128^3 [dt]: ~26 GB) -> ~85 GB
#   GPU 2: TGC 256^3 + wave 2 of the small runs             (3 x 128^3 [dt/2]: ~20 GB)                    -> ~80 GB
# Per-process memory caps (XLA_PYTHON_CLIENT_MEM_FRACTION of 141 GB, preallocation off): 256^3 0.55 (77 GB; measured peak
# 59.4 GB), 128^3 0.07 (9.9 GB; measured 6.7), 64^3 0.02 (2.8 GB; measured 0.85).
# GS_NGPU=2 (fallback when only 2 GPUs are free): GPU 0 KH 256^3 + wave 2; GPU 1 TGV 256^3 + wave 1, then TGC 256^3.
# Resumable: finished runs (result.json complete) are skipped; unfinished ones resume bit for bit from their checkpoint
# (every 600 s of wall).  A requeue (preemption) or a manual resubmission after this job ENDS continues.  No chains.
# GS_SMOKE=1: the same launcher at tiny settings (small = 32^3 [TGC 64^3], big = 64^3, a few steps) into smoke_all_<job>.
#   cd <code dir> && sbatch --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha> gs_all.slurm
# TIMEOUT (C5): --requeue covers preemption and node failure ONLY. A job that reaches --time is NOT requeued: resubmit
#   it by hand AFTER it has ENDED (the same sbatch line; no afterok chains). Complete runs are skipped, unfinished ones
#   resume from their last checkpoint (<= 600 s of work lost), guard-stopped ones are skipped (guard_stopped.json).
# Per-run logs are APPENDED (>>) with a header line per start (job, restart count): a requeue never overwrites one.
# GS_SMOKE=1 also runs the low-q Taylor-Green 64^3 (dt) run in FULL (all 472 steps: its spin-up from t = 0 is the
#   unproven part, the 32^3 version fails at step 2).
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:h200:3
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509
#SBATCH -J gs_all
#SBATCH -o /home/%u/logs/%x.%j.log
#SBATCH --open-mode=append
set -uo pipefail
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
unset JAX_PLATFORMS XLA_PYTHON_CLIENT_MEM_FRACTION
export GS_TREE=$HOME/s5_trees/611337bb/Stable_implicit_ML_augmented_time_integration_scheme
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export INTEGRATORS_EXPERIMENTS=$MAIN/experiments S5_EXPERIMENTS=$MAIN/experiments S5_SOLVE_TOL=1e-12
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export GS_MAIN_COMMIT=$(git -C "$MAIN" rev-parse HEAD 2>/dev/null || echo unknown)
export OMP_NUM_THREADS=2
PY=${GS_PY:-$MAIN/env/bin/python}                  # GS_PY / GS_POOL: overrides for the local launcher dry test only
POOL=${GS_POOL:-/orcd/pool/005/sanaamz/S5_3d/grid_study}
[ -x "$PY" ] || { echo "STOP: no python at $PY"; exit 4; }
NG=${GS_NGPU:-3}
if [ "${GS_SMOKE:-0}" = "1" ]; then
  OUT=$POOL/smoke_all_${SLURM_JOB_ID}; NS1=32; NS2=64; NB=128; MS="--max-steps 12"; MB="--max-steps 10"
else
  OUT=$POOL/runs; NS1=64; NS2=128; NB=256; MS=""; MB=""
fi
mkdir -p "$OUT"
echo "== $(date) host $(hostname) job ${SLURM_JOB_ID} restart ${SLURM_RESTART_COUNT:-0} commit ${GS_COMMIT:-unset} main $GS_MAIN_COMMIT NG $NG smoke ${GS_SMOKE:-0}"
sha256sum "$GS_CODE"/*.py; nvidia-smi --query-gpu=index,name,memory.total --format=csv

done_run() {   # case N dtx -> 0 if the run's result.json says complete
  local r="$OUT/${1}_N${2}_dtx${3}/result.json"
  [ -f "$r" ] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('complete') else 1)" "$r"
}
guard_run() {  # case N dtx -> 0 if the run was stopped by the guard (C3: never retried by a requeue)
  [ -f "$OUT/${1}_N${2}_dtx${3}/guard_stopped.json" ]
}
launch() {     # gpu frac case N dtfactor extra
  local g=$1 fr=$2 c=$3 n=$4 f=$5 ex=$6 tag
  tag=$( [ "$f" = "1" ] && echo 1 || echo 0p5 )
  if [ -z "$ex" ] && done_run "$c" "$n" "$tag"; then echo "skip (complete) $c N$n dt x$f"; return 0; fi
  if guard_run "$c" "$n" "$tag"; then echo "skip (guard-stopped, see guard_stopped.json) $c N$n dt x$f"; return 3; fi
  local lg="$OUT/log_${c}_N${n}_dtx${tag}.${SLURM_JOB_ID}.txt"
  echo "$(date +%T) start $c N$n dt x$f on GPU $g (mem fraction $fr)"
  echo "===== $(date) start: job ${SLURM_JOB_ID} restart ${SLURM_RESTART_COUNT:-0} host $(hostname) GPU $g" >> "$lg"
  CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_MEM_FRACTION=$fr \
    "$PY" -B "$GS_CODE/grid_study.py" run --out "$OUT" --case "$c" --N "$n" --dt-factor "$f" $ex \
    >> "$lg" 2>&1
  local rc=$?; echo "$(date +%T) end   $c N$n dt x$f rc $rc"; return $rc
}
small_case_N() { [ "${GS_SMOKE:-0}" = "1" ] && [ "$1" = "TGC" ] && [ "$2" = "32" ] && echo 96 || echo "$2"; }   # smoke only: TGC 32^3 is inadmissible
ms_for() {     # case N -> the --max-steps of a wave-1 dt run; smoke: low-q Taylor-Green 64^3 in FULL (472 steps)
  [ "${GS_SMOKE:-0}" = "1" ] && [ "$1" = "TGC" ] && [ "$2" = "64" ] && echo "" || echo "$MS"; }
wave1() {      # gpu
  for c in TGV TGC KH; do
    launch $1 0.02 $c $(small_case_N $c $NS1) 1 "$MS" &
    launch $1 0.02 $c $(small_case_N $c $NS1) 0.5 "$MS" &
    launch $1 0.07 $c $NS2 1 "$(ms_for $c $NS2)" &
  done; wait
}
wave2() { for c in TGV TGC KH; do launch $1 0.07 $c $NS2 0.5 "$MS" & done; wait; }

if [ "$NG" -ge 3 ]; then
  ( launch 0 0.55 KH $NB 1 "$MB" ) &
  ( launch 1 0.55 TGV $NB 1 "$MB" & wave1 1; wait ) &
  ( launch 2 0.55 TGC $NB 1 "$MB" & wave2 2; wait ) &
  wait
else
  ( launch 0 0.55 KH $NB 1 "$MB" & wave2 0; wait ) &
  ( wave1 1 & launch 1 0.55 TGV $NB 1 "$MB"; launch 1 0.55 TGC $NB 1 "$MB"; wait ) &
  wait
fi
echo "== all lanes ended $(date)"
"$PY" -B "$GS_CODE/check_outputs.py" "$OUT"/*_N*_dtx*/; echo "rc checker $?"
for f in "$OUT"/*_N*_dtx*/result.json; do
  "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); p=r['profile']; print(sys.argv[1].split('/')[-2], r['status'], r['steps_done'], '/', r['n_total'], 'complete', r['complete'], 'wall', round(r['wall_s']), 'step_s', p['step_mean_s'], 'diag_pct', p['diag_overhead_pct'], 'peak_GB', r['peak_mem_GB'])" "$f"
done
ALL=1; for c in TGV TGC KH; do for n in $(small_case_N $c $NS1) $NS2 $NB; do done_run $c $n 1 || ALL=0; done; done
if [ "$ALL" = "1" ] && [ "${GS_SMOKE:-0}" != "1" ]; then
  for c in TGV TGC KH; do "$PY" -B "$GS_CODE/postprocess.py" --root "$OUT" --case $c --out "${OUT%/runs}/post"; echo "rc post $c $?"; done
else
  echo "postprocess not run (all complete: $ALL, smoke: ${GS_SMOKE:-0})"
  [ "${GS_SMOKE:-0}" = "1" ] && for c in TGV KH; do "$PY" -B "$GS_CODE/postprocess.py" --root "$OUT" --case $c --out "$OUT/post"; echo "rc post(smoke) $c $?"; done
fi
echo "== END $(date)"
