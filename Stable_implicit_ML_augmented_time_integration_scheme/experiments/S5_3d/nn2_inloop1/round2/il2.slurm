#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=300G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J il2_train
#SBATCH --open-mode=append
# IN-LOOP ROUND 2 (Sanaa 13 Nov night): warm start from the 60-epoch in-loop net (unmarked e74cd261, _zm 6791ddf5).
# ONE job, resumable stages (done markers under $RUN/done; USR1 600 s before the limit -> requeue; a fit resumes from
# its state file).  Stages:
#   G  (only when IL2_GEN=1) on-policy generation: il_gen_nocap.py arm IL2 with the 60-epoch net (scheme / dt / gate /
#      caps / tolerances UNCHANGED = the no-cap run of 13 Nov), recording ON, into $RUN/gen; then il_roots.py (exact
#      roots, n2d3 numerics unchanged) -> $RUN/gen/stage2/records = IL2_RECORDS_NEW
#   W  page-cache warm-up of the memmaps (parallel sequential reads; --mem 300G holds fit + stop, ~205 GB)
#   P  il_train2.py prep (memmaps: round 1's REUSED read only; new group built once)
#   T  the variants of $RUN/variants.txt IN PARALLEL on the one L40S (allocator cap IL2_MF each); a variant that fails
#      (e.g. OOM) is rerun ALONE at cap 0.9 after the others
#   E  per variant (+ the warm parent, same job): il_gen_nocap.py IL2 solver runs KHr_64 N 80 + TGVL_64 N 65, recording
#      OFF (IL_REC_OFF=1), all at once -> $RUN/eval/<name>/...; il2_report.py -> $RUN/report/
# variants.txt: one line per variant  "<name> <IL2_WRULE> <IL2_SELECT> <IL_LR> <IL_EPOCHS> <IL2_SEED>"
# Submit (from scratch):  sbatch -D $RUN -o $RUN/log/%x.%j.log --export=ALL,IL2_ROOT=...,RUN=...,S5_CODE_ROOT=... il2.slurm
set -u
echo "== il2 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${IL2_ROOT:?}" "${RUN:?}" "${S5_CODE_ROOT:?}"
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
C1=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/code
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
MF=${IL2_MF:-0.30}
mkdir -p $RUN/done $RUN/log $RUN/train $RUN/eval $RUN/report
ok() { [ -f $RUN/done/$1 ]; }
mark() { date > $RUN/done/$1; }
CH=""
trap 'echo "== USR1 $(date): requeue"; for p in $CH; do kill -TERM $p 2>/dev/null; done; wait; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
# ---- 0. integrity: tree commit, job files, staged inputs (sha); env; pool trace; GPU
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE.txt)" ] || { echo "== STOP: tree != TREE.txt"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
export IL_FAULT_LOG=$RUN/log/faulthandler
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 \
    --allow $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nk_pilot \
    --allow $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nk_guess \
    || { echo "== STOP: a path resolves into /orcd/pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
cd $S5_CODE_ROOT
# ---- G. on-policy generation (optional)
if [ "${IL2_GEN:-0}" = 1 ]; then
  GEN=$RUN/gen
  if ! ok gen_runs; then
    mkdir -p $GEN/runs $GEN/log
    PIDS=""
    for cn in ${IL2_GEN_RUNS:-KHr_64:80 TGVL_64:65}; do
      c=${cn%%:*}; N=${cn##*:}
      ( env IL_DATA_ROOT=$GEN IL_JOB=. XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 NOF_OUT=$GEN/runs \
          $PY -B $C1/il_gen_nocap.py run --case $c --N $N --arm IL2 --out $GEN/runs > $GEN/log/gen_${c}_N$N.log 2>&1
        echo $? > $GEN/log/gen_${c}_N$N.rc ) & PIDS="$PIDS $!"
    done
    CH=$PIDS; wait $PIDS; CH=""
    grep -qv '^0$' $GEN/log/gen_*.rc && { echo "== STOP: generation rc $(cat $GEN/log/gen_*.rc | tr '\n' ' ')"; exit 1; }
    $PY -B -c "import sys; sys.path[:0]=['$C1', '$S5_CODE_ROOT/experiments/S5_3d/nn2_netonoff/code']; import il_rec; il_rec.write_stage_done('$GEN')" \
      || { echo "== STOP: gen stage1 DONE"; exit 1; }
    mark gen_runs
  fi
  if ! ok gen_roots; then
    IL_DATA_ROOT=$GEN XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.14 \
      $PY -B $C1/il_roots.py run --job $GEN --nproc ${IL2_ROOTS_NPROC:-6} --wait-s 0 > $GEN/log/roots.log 2>&1 &
    CH=$!; wait $CH; rc=$?; CH=""
    [ $rc = 0 ] && [ -f $GEN/stage2/DONE.json ] || { echo "== STOP: roots rc $rc"; tail -20 $GEN/log/roots.log; exit 1; }
    mark gen_roots
  fi
  export IL2_RECORDS_NEW=$GEN/stage2/records
fi
# ---- W. page-cache warm-up (reads only)
FILES=$(ls $IL2_MEMMAP_REUSE/*.npy $IL2_MEMMAP/*/*.npy 2>/dev/null)
echo "== warm $(date): $(du -chL $FILES 2>/dev/null | tail -1)"
for f in $FILES; do cat $f > /dev/null & done; wait
echo "== warm done $(date)"
# ---- P. memmaps
if ! ok prep; then
  $PY -B $R2/il_train2.py prep > $RUN/log/prep.log 2>&1 || { echo "== STOP: prep"; tail -30 $RUN/log/prep.log; exit 1; }
  mark prep
  for f in $(ls $IL2_MEMMAP/*/*.npy 2>/dev/null); do cat $f > /dev/null & done; wait
fi
# ---- T. variants in parallel
run_variant() {   # name rule select lr epochs seed mf
  env IL_OUT=$RUN/train IL_NAME=$1 IL2_WRULE=$2 IL2_SELECT=$3 IL_LR=$4 IL_EPOCHS=$5 IL2_SEED=$6 IL_VCHUNK=${IL2_VCHUNK:-32} \
      IL_DONE=$RUN/train/$1/DONE.json XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=$7 \
      $PY -B $R2/il_train2.py train >> $RUN/log/train_$1.log 2>&1
}
PIDS=""; NAMES=""
while read -r name rule sel lr ep seed; do
  [ -z "${name:-}" ] || [ "${name:0:1}" = "#" ] && continue
  [ -f $RUN/train/$name/DONE.json ] && continue
  run_variant $name $rule $sel $lr $ep $seed $MF & PIDS="$PIDS $!"; NAMES="$NAMES $name"
  sleep 20
done < $RUN/variants.txt
CH=$PIDS; [ -n "$PIDS" ] && wait $PIDS; CH=""
while read -r name rule sel lr ep seed; do                        # failed ones: alone, cap 0.9
  [ -z "${name:-}" ] || [ "${name:0:1}" = "#" ] && continue
  [ -f $RUN/train/$name/DONE.json ] && continue
  echo "== variant $name failed in parallel: rerun alone (cap 0.9) $(date)"; tail -5 $RUN/log/train_$name.log
  run_variant $name $rule $sel $lr $ep $seed 0.9 & CH=$!; wait $CH; CH=""
  [ -f $RUN/train/$name/DONE.json ] || echo "== variant $name FAILED (see log)"
done < $RUN/variants.txt
# ---- E. solver runs (recording off) of each trained variant and of the warm parent
if ! ok eval; then
  PIDS=""
  for name in parent $(awk '!/^#/ && NF {print $1}' $RUN/variants.txt); do
    if [ $name = parent ]; then Z=$N2D3_NET; else
      [ -f $RUN/train/$name/DONE.json ] || continue; Z=$RUN/train/models/${name}_zm; fi
    S=$($PY -c "import json; print(json.load(open('$Z/manifest.json'))['weights_sha256'])")
    for cn in KHr_64:80 TGVL_64:65; do
      c=${cn%%:*}; N=${cn##*:}; o=$RUN/eval/$name
      [ -f $o/${c}_N$N.rc ] && [ "$(cat $o/${c}_N$N.rc)" = 0 ] && continue
      mkdir -p $o
      ( env IL_REC_OFF=1 IL_DATA_ROOT=$o/scratch_rec XLA_PYTHON_CLIENT_MEM_FRACTION=${IL2_EVAL_MF:-0.11} NOF_OUT=$o/runs \
          N2D3_NET=$Z N2D3_NET_SHA256=$S N2D3_V3_NET_STOP_READS=D \
          $PY -B $C1/il_gen_nocap.py run --case $c --N $N --arm IL2 --out $o/runs > $o/${c}_N$N.log 2>&1; echo $? > $o/${c}_N$N.rc ) &
      PIDS="$PIDS $!"
    done
  done
  CH=$PIDS; [ -n "$PIDS" ] && wait $PIDS; CH=""
  mark eval
fi
$PY -B $R2/il2_report.py --run $RUN --out $RUN/report > $RUN/log/report.log 2>&1; echo "== report rc $?"
echo "== il2 END $(date)"
