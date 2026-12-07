#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J lk_mode_sign
#SBATCH --open-mode=append
# ms_job.slurm -- the sign / structure of HERM's divergent mode on the 2-D Lecoanet KH slab (Sanaa go 30 Nov).  Plain
# locked HERM, exit rule ON (herm_lock6, bn_lock_run's production path), with ms_run.py's record-only recorder at every
# REJECTED full-step attempt (lam, cos_S, per-field shares / lam / cos, argmax cells; ~40 full-field npz per run).
# ONE L40S, packed processes (memory fraction per process = 1.5 x the stored run's measured peak; sum <= 0.9 card).
# Order: tree / config / pool / GPU checks -> unit tests (CPU) -> IDENTITY: the recorder run and a no-recorder control
#   of 256^2 chi 1e-2 N 640, 12 full steps, each vs the stored sweep run (sweep_256_1) over the same steps; STOP unless
#   the recorder run is identical -> 5 production runs in parallel (caps = the first half of the window) -> each
#   production run vs its stored run (recorded) -> read-only check of the stored sweep folders -> summary.
# Reads the stored sweeps READ-ONLY (cases, ref_out, ref_work, runs); writes only $RUN.  No afterok chain.
# Env (sbatch --export): RUN (new folder), S5_CODE_ROOT (deployed tree), MS_TREE (its full commit).
set -u
echo "== ms START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${MS_TREE:?}"
SEG=${SLURM_RESTART_COUNT:-0}
K=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d
M=$S5_CODE_ROOT/experiments/S5_3d/lk_mode_sign_20261130
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
LK=/orcd/scratch/orcd/010/sanaamz/lecoanet_kh2d
SW256=$LK/sweep_256_1
SW512=$LK/sweep_512_c1em2
CFG=$K/lk_config.json
case "$RUN" in /orcd/pool*) echo "== STOP: RUN on the pool"; exit 2 ;; esac
if [ "$SEG" = 0 ] && [ -e $RUN/done ]; then echo "== STOP: $RUN already has a run (never overwritten)"; exit 2; fi
mkdir -p $RUN/done $RUN/log $RUN/checks $RUN/identity
CH=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done; sleep 60
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused"; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt
[ "$(head -1 $CT)" = "commit $MS_TREE" ] || { echo "== STOP: tree != MS_TREE ($CT)"; exit 2; }
for t in $SW256 $SW512; do [ "$(cat $t/TREE_lk.txt)" = "f7081a36ebb5bc3bed50f131a7cbf4abe0a54c7c" ] || { echo "== STOP: stored sweep $t not on f7081a36"; exit 2; }; done
CSHA=$(sha256sum $CFG | cut -c1-64)
for s in $SW256/runs/herm_lock6/LKHc1em2_256/N0640/plain $SW512/runs/herm_lock6/LKHc1em2_512/N1810/plain; do
  grep -q "\"config_sha256\": \"$CSHA\"" $s/bn_lock.json || { echo "== STOP: config sha != the stored run's ($s)"; exit 2; }
done
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/lk_mode_sign_20261130/*.py integrators/scheme/rhem3.py \
    integrators/scheme/hermlocked.py experiments/S5_3d/nn2_netonoff/code/nof_core.py \
    experiments/S5_3d/nn2_inloop1/benign_v1/bn_lock_run.py experiments/S5_3d/nn2_inloop1/benign_v1/bn_herm.py \
    experiments/S5_3d/lecoanet_kh2d/lk_chain.py ) > $RUN/log/CODE_SHA256_$SEG.txt
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP
unset LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS
unset LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR IL_FAULT_LOG IL_FAULT_EVERY
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_$SEG.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
FREE=$(df -BG --output=avail /orcd/scratch/orcd/010/sanaamz | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 100 ] || { echo "== STOP: scratch free ${FREE}G < 100G"; exit 2; }
if [ "$SEG" != 0 ]; then USED=$(du -sBG $RUN | cut -f1 | tr -dc 0-9); [ "$USED" -le 30 ] || { echo "== STOP: requeued with ${USED}G already written (cap 60G)"; exit 2; }; fi
[ -f $RUN/checks/readonly_stamp ] || touch $RUN/checks/readonly_stamp
cd $S5_CODE_ROOT
if [ ! -e $RUN/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu $PY -B $M/test_ms.py ) > $RUN/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $RUN/log/unit_tests.log; exit 3; }
  tail -1 $RUN/log/unit_tests.log; date > $RUN/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
# memory fraction per process: 1.5 x the stored run's measured peak (its nof completion line) / card memory
TOT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
frac() {  # stored-log -> fraction (STOP if no peak)
  local pk; pk=$(grep -o "peak [0-9]*" $1 | tail -1 | tr -dc 0-9)
  [ -n "$pk" ] || { echo "none"; return; }
  $PY -c "print('%.3f' % max(0.05, 1.5 * $pk / ($TOT * 1048576.0)))"
}
child() {  # id sweep case N steps extra-args... (background; pid appended to CH)
  local id=$1 sw=$2 c=$3 n=$4 s=$5; shift 5
  local nn; nn=$(printf "%04d" $n)
  local f; f=$(frac $sw/log/herm__${c}__N$nn.log)
  case "$f" in 0.*) ;; *) echo "== STOP: no memory fraction for $id ($f)"; kill $MONP; exit 3 ;; esac
  echo "$id $c N $n steps $s mem_fraction $f" >> $RUN/log/children.txt
  env LTJ_CASE_ROOT=$sw/cases G10P_SRC_OUT=$sw/ref_out G10P_SRC_WORK=$sw/ref_work IL_REC_OFF=1 \
      LK_IDENTITY_DIR=$RUN/identity LK_TASK=$id XLA_PYTHON_CLIENT_MEM_FRACTION=$f \
      $PY -B $K/lk_chain.py entry $M/ms_run.py run --config $CFG --case $c --N $n --max-steps $s "$@" \
      >> $RUN/log/$id.seg$SEG.log 2>&1 &
  CH="$CH $!"
}
stored() { echo $1/runs/herm_lock6/$2/N$(printf "%04d" $3)/plain; }
newdir() { echo $1/herm_lock6/$2/N$(printf "%04d" $3)/plain_smoke; }
# ---------------------------------------------------------------------------------------- identity (STOP on failure)
IS=12
if [ ! -e $RUN/done/identity.ok ]; then
  O=$RUN/seg$SEG/ident
  CH=""
  child ident_rec $SW256 LKHc1em2_256 640 $IS --out-root $O/rec --rec $O/rec/ms --sample-every 1 --max-samples 2
  child ident_ctl $SW256 LKHc1em2_256 640 $IS --out-root $O/ctl --no-rec
  wait $CH; CH=""
  S=$(stored $SW256 LKHc1em2_256 640)
  $PY -B $M/ms_ident.py --new $(newdir $O/rec LKHc1em2_256 640) --stored $S --steps $IS --out $RUN/checks/identity_rec_vs_stored.json
  RC1=$?
  $PY -B $M/ms_ident.py --new $(newdir $O/ctl LKHc1em2_256 640) --stored $S --steps $IS --out $RUN/checks/identity_ctl_vs_stored.json
  $PY -B $M/ms_ident.py --new $(newdir $O/rec LKHc1em2_256 640) --stored $(newdir $O/ctl LKHc1em2_256 640) --steps $IS \
      --out $RUN/checks/identity_rec_vs_ctl.json
  if [ $RC1 != 0 ]; then echo "== STOP: the recorder run is NOT identical to the stored run ($RUN/checks/identity_*.json)"; kill $MONP; exit 5; fi
  date > $RUN/done/identity.ok
fi
# ---------------------------------------------------------------------------------------- production (first half window)
RUNS="A:$SW256:LKHc2em5_256:640:320:8 B:$SW256:LKHc2em5_256:1280:640:16 C:$SW256:LKHc1em2_256:640:320:8 D:$SW256:LKHc1em2_256:1280:640:16 E:$SW512:LKHc1em2_512:1810:905:22"
SUM=0
for r in $RUNS; do
  IFS=: read id sw c n s ev <<< "$r"
  [ -e $RUN/done/run_$id.ok ] && continue
  f=$(frac $sw/log/herm__${c}__N$(printf "%04d" $n).log)
  case "$f" in 0.*) ;; *) echo "== STOP: no measured peak for run $id"; kill $MONP; exit 3 ;; esac
  SUM=$($PY -c "print('%.3f' % ($SUM + $f))")
done
echo "production memory fractions sum $SUM (<= 0.9 required)" >> $RUN/log/children.txt
$PY -c "import sys; sys.exit(0 if $SUM <= 0.9 else 1)" || { echo "== STOP: packed fractions $SUM > 0.9"; kill $MONP; exit 3; }
CH=""
for r in $RUNS; do
  IFS=: read id sw c n s ev <<< "$r"
  [ -e $RUN/done/run_$id.ok ] && continue
  O=$RUN/seg$SEG/runs/$id
  child run_$id $sw $c $n $s --out-root $O --rec $O/ms --sample-every $ev --max-samples 40
done
[ -n "$CH" ] && wait $CH; CH=""
for r in $RUNS; do
  IFS=: read id sw c n s ev <<< "$r"
  [ -e $RUN/done/run_$id.ok ] && continue
  O=$RUN/seg$SEG/runs/$id
  if [ -f $O/ms/ms_meta.json ] && [ -f $(newdir $O $c $n)/summary.json ]; then
    $PY -B $M/ms_ident.py --new $(newdir $O $c $n) --stored $(stored $sw $c $n) --steps $s --out $RUN/checks/identity_run_$id.json
    echo "$O" > $RUN/done/run_$id.ok
  else echo "== run $id did not complete (log $RUN/log/run_$id.seg$SEG.log)"; fi
done
# ---------------------------------------------------------------------------------------- read-only + summary
N_NEW=$(find $SW256/cases $SW256/ref_out $SW256/ref_work $SW256/runs $SW512/cases $SW512/ref_out $SW512/ref_work $SW512/runs \
        -newer $RUN/checks/readonly_stamp 2>/dev/null | wc -l)
echo "{\"stored_sweeps_files_newer_than_job_start\": $N_NEW, \"ok\": $([ $N_NEW = 0 ] && echo true || echo false)}" > $RUN/checks/readonly.json
du -sh $RUN > $RUN/checks/size.txt
ls $RUN/done
kill $MONP 2>/dev/null
echo "== ms END $(date): identity $(cat $RUN/done/identity.ok 2>/dev/null) runs $(ls $RUN/done | grep -c run_) / 5, read-only files touched $N_NEW, size $(cut -f1 $RUN/checks/size.txt)"
