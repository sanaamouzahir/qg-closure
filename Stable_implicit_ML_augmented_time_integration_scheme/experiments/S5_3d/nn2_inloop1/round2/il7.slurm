#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=300G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J il7_train
#SBATCH --open-mode=append
# IN-LOOP ROUND 7 (17 Nov) = il6.slurm with: (a) the periodic faulthandler watchdog OFF (IL_FAULT_LOG / IL_FAULT_EVERY unset
# after il2_env.sh; PYTHONFAULTHANDLER=1 kept: 17 Nov segfault rule), (b) mit_preemptable (PreemptMode REQUEUE; fit state per
# epoch, done markers per stage / run), (c) a PRICING stage first, ALONE on the card: each net of IL2_PRICE_NETS ("label=zmdir ...")
# timed per call with the zero-mean projection (wp16 wp_table.py dry, tree IL2_WP_TREE), both flows; recorded, never fatal.
# Round 6+ = il5.slurm with the fit entry il_train3.py (wrapper: GPU smoke of the band-term log path before the fit). Round 5+ (15 Nov; Sanaa's scorecard: cost vs HERM and comparators, eps_T both norms, rejections, RESCUES,
# passes, STALL).  One job, resumable stages (done markers; USR1 -> requeue):
#   T  the variants of $RUN/variants.txt (2 at a time, cap 0.45; failed -> alone at 0.9), checkpoints every
#      IL2_CKPT_EVERY epochs (+ the last), band term logged on its own (il_train2)
#   S  TARGET-METRIC selection: every checkpoint + HERM at the selection rungs IL2_SEL_RUNS (x1/3: not an eval rung) ->
#      il2_select.py -> $RUN/eval_nets.txt (parent, <v>_sel, <v>_last)
#   E  eval: every net of eval_nets.txt AND HERM (nof.py arm plain), same job and tree, at IL2_EVAL_RUNS (x4, x2, x1,
#      x1/2, x1/4 per flow; TGV x4 ~ N 20, x2 ~ N 33; recording off, --no-save --no-eps = lad.py's commands); a run that fails / diverges is
#      recorded (rc + summary if any), never retried
#   R  il2_report2.py -> $RUN/report/scorecard.csv (+ il2_report.py train / groups)
# variants.txt: "<name> <IL2_WRULE> <IL2_SELECT> <IL_LR> <IL_EPOCHS> <IL2_SEED> [<IL2_FIT_LOSS> [<IL2_BAND K0:LAM>]]"
set -u
echo "== il7 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
echo "== variants.txt (sha $(sha256sum ${RUN:-.}/variants.txt 2>/dev/null | cut -c1-16)):"; grep -v '^#' ${RUN:-.}/variants.txt 2>/dev/null
: "${IL2_ROOT:?}" "${RUN:?}" "${S5_CODE_ROOT:?}" "${IL2_PARENT:?}"
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
C1=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/code
NOF=$S5_CODE_ROOT/experiments/S5_3d/nn2_netonoff/code/nof.py
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
MF=${IL2_MF:-0.45}
mkdir -p $RUN/done $RUN/log $RUN/train $RUN/sel $RUN/eval $RUN/report
ok() { [ -f $RUN/done/$1 ]; }
mark() { date > $RUN/done/$1; }
CH=""
trap 'echo "== USR1 $(date): requeue"; for p in $CH; do kill -TERM $p 2>/dev/null; done; wait; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE.txt)" ] || { echo "== STOP: tree != TREE.txt"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset IL_FAULT_LOG IL_FAULT_EVERY                    # 17 Nov rule: no periodic all-thread dump
export PYTHONFAULTHANDLER=1
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
cd $S5_CODE_ROOT
# ---- PRICE: per-net forward price (measured, projection included) + arithmetic, ALONE on the card, both flows; never fatal
if ! ok price && [ -n "${IL2_PRICE_NETS:-}" ] && [ -n "${IL2_WP_TREE:-}" ]; then
  mkdir -p $RUN/price
  for item in $IL2_PRICE_NETS; do
    lab=${item%%=*}; Z=${item#*=}; S=$(sha256sum $Z/weights.pkl | cut -c1-64)
    for cn in KHr_64:80 TGVL_64:65; do
      c=${cn%%:*}; n=${cn##*:}; o=$RUN/price/${lab}_$c
      [ -f $o.rc ] && continue
      ( cd $IL2_WP_TREE && env WP_NET_ZM=$Z WP_NET_ZM_SHA256=$S RCS_NO_POOL=1 XLA_PYTHON_CLIENT_PREALLOCATE=false           XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY -B $IL2_WP_TREE/experiments/S5_3d/nn2_inloop1/wp16/wp_table.py dry           --case $c --out $o --work $RUN/price/work --dts hermes:$n > $o.log 2>&1; echo $? > $o.rc ) &
      CH=$!; wait $CH; CH=""
      echo "== price $lab $c rc $(cat $o.rc): $(grep -h -o "nn measured [^,]*([^)]*)" $o.log | head -1)"
    done
  done
  mark price
fi
# ---- W / P
if ! ok train; then
  FILES=$(ls $IL2_MEMMAP_REUSE/*.npy 2>/dev/null)
  echo "== warm $(date): $(du -chL $FILES 2>/dev/null | tail -1)"
  for f in $FILES; do cat $f > /dev/null & done; wait
  echo "== warm done $(date)"
  if ! ok prep; then
    $PY -B $R2/il_train2.py prep > $RUN/log/prep.log 2>&1 || { echo "== STOP: prep"; tail -30 $RUN/log/prep.log; exit 1; }
    mark prep
  fi
fi
# ---- T
TRAIN_XLA=$(echo "${XLA_FLAGS:-}" | sed 's/--xla_gpu_deterministic_ops=true//g' | xargs)
run_variant() {   # name rule select lr epochs seed mf fitloss band
  local X=(XLA_FLAGS="$TRAIN_XLA"); [ -z "$TRAIN_XLA" ] && X=(-u XLA_FLAGS)
  env "${X[@]}" N2V2_DETERMINISTIC=0 IL_OUT=$RUN/train IL_NAME=$1 IL2_WRULE=$2 IL2_SELECT=$3 IL_LR=$4 IL_EPOCHS=$5 \
      IL2_SEED=$6 IL2_FIT_LOSS=${8:-plain} IL2_BAND=${9:-} IL2_CKPT_EVERY=${IL2_CKPT_EVERY:-5} IL_VCHUNK=${IL2_VCHUNK:-32} \
      IL_DONE=$RUN/train/$1/DONE.json XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=$7 \
      $PY -B $R2/il_train3.py train >> $RUN/log/train_$1.log 2>&1
}
if ! ok train; then
  PIDS=""
  while read -r name rule sel lr ep seed fit band; do
    [ -z "${name:-}" ] || [ "${name:0:1}" = "#" ] && continue
    [ -f $RUN/train/$name/DONE.json ] && continue
    run_variant $name $rule $sel $lr $ep $seed $MF ${fit:-plain} ${band:-} & PIDS="$PIDS $!"
    sleep 20
    if [ $(echo $PIDS | wc -w) -ge ${IL2_PAR:-2} ]; then CH=$PIDS; wait $PIDS; CH=""; PIDS=""; fi
  done < <(cat $RUN/variants.txt)
  CH=$PIDS; [ -n "$PIDS" ] && wait $PIDS; CH=""
  while read -r name rule sel lr ep seed fit band; do
    [ -z "${name:-}" ] || [ "${name:0:1}" = "#" ] && continue
    [ -f $RUN/train/$name/DONE.json ] && continue
    echo "== variant $name failed in parallel: rerun alone (cap 0.9) $(date)"; tail -3 $RUN/log/train_$name.log
    run_variant $name $rule $sel $lr $ep $seed 0.9 ${fit:-plain} ${band:-} & CH=$!; wait $CH; CH=""
  done < <(cat $RUN/variants.txt)
  NF=0; for n in $(awk '!/^#/ && NF {print $1}' $RUN/variants.txt); do [ -f $RUN/train/$n/DONE.json ] || NF=$((NF+1)); done
  [ $NF = 0 ] || { echo "== STOP: $NF variant(s) without DONE.json"; exit 1; }
  mark train
fi
# ---- generic solver run: label zm sha case N outroot   (label HERM = nof.py arm plain, no net)
one_run() {
  o=$6/$1; mkdir -p $o
  [ -f $o/${4}_N$5.rc ] && return 0
  if [ $1 = HERM ]; then
    env IL_REC_OFF=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=${IL2_EVAL_MF:-0.085} NOF_OUT=$o/runs \
        $PY -B $NOF run --case $4 --N $5 --arm plain --out $o/runs --no-save --no-eps > $o/${4}_N$5.log 2>&1
  else
    env IL_REC_OFF=1 IL_DATA_ROOT=$o/no_rec XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=${IL2_EVAL_MF:-0.085} \
        NOF_OUT=$o/runs N2D3_NET=$2 N2D3_NET_SHA256=$3 N2D3_V3_NET_STOP_READS=D \
        $PY -B $C1/il_gen_nocap.py run --case $4 --N $5 --arm IL2 --out $o/runs --no-save --no-eps > $o/${4}_N$5.log 2>&1
  fi
  echo $? > $o/${4}_N$5.rc
}
export -f one_run; export PY NOF C1
zsha() { $PY -c "import json; print(json.load(open('$1/manifest.json'))['weights_sha256'])"; }
# ---- S: target-metric selection
if ! ok select; then
  : > $RUN/sel/tasks.txt
  for cn in ${IL2_SEL_RUNS:-KHr_64:240 TGVL_64:195}; do echo "HERM - - ${cn%%:*} ${cn##*:} $RUN/sel" >> $RUN/sel/tasks.txt; done
  for d in $RUN/train/*_ep[0-9][0-9]; do
    [ -f $d/DONE.json ] || continue
    lab=$(basename $d); Z=$RUN/train/models/${lab}_zm; S=$(zsha $Z)
    for cn in ${IL2_SEL_RUNS:-KHr_64:240 TGVL_64:195}; do echo "$lab $Z $S ${cn%%:*} ${cn##*:} $RUN/sel" >> $RUN/sel/tasks.txt; done
  done
  echo "== select runs: $(wc -l < $RUN/sel/tasks.txt) $(date)"
  xargs -P ${IL2_EVAL_NPROC:-10} -L 1 bash -c 'one_run "$@"' _ < $RUN/sel/tasks.txt &
  CH=$!; wait $CH; CH=""
  $PY -B $R2/il2_select.py --run $RUN --sel-runs "${IL2_SEL_RUNS:-KHr_64:240 TGVL_64:195}" --parent-zm ${IL2_PARENT}_zm \
      > $RUN/log/select.log 2>&1 || { echo "== STOP: select"; tail -20 $RUN/log/select.log; exit 1; }
  cat $RUN/log/select.log
  mark select
fi
# ---- E: eval (nets of eval_nets.txt + HERM)
if ! ok eval; then
  : > $RUN/eval/tasks.txt
  for cn in ${IL2_EVAL_RUNS:-KHr_64:20 KHr_64:40 KHr_64:80 KHr_64:160 KHr_64:320 TGVL_64:20 TGVL_64:33 TGVL_64:65 TGVL_64:130 TGVL_64:260}; do
    echo "HERM - - ${cn%%:*} ${cn##*:} $RUN/eval" >> $RUN/eval/tasks.txt
  done
  while read -r lab Z; do
    [ -z "${lab:-}" ] && continue
    S=$(zsha $Z)
    for cn in ${IL2_EVAL_RUNS:-KHr_64:20 KHr_64:40 KHr_64:80 KHr_64:160 KHr_64:320 TGVL_64:20 TGVL_64:33 TGVL_64:65 TGVL_64:130 TGVL_64:260}; do
      echo "$lab $Z $S ${cn%%:*} ${cn##*:} $RUN/eval" >> $RUN/eval/tasks.txt
    done
  done < $RUN/eval_nets.txt
  echo "== eval runs: $(wc -l < $RUN/eval/tasks.txt) $(date)"
  xargs -P ${IL2_EVAL_NPROC:-10} -L 1 bash -c 'one_run "$@"' _ < $RUN/eval/tasks.txt &
  CH=$!; wait $CH; CH=""
  echo "== eval rc: $(cat $RUN/eval/*/*.rc 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
  mark eval
fi
$PY -B $R2/il2_report2.py --run $RUN --out $RUN/report > $RUN/log/report2.log 2>&1; echo "== report2 rc $?"
$PY -B $R2/il2_report.py --run $RUN --out $RUN/report > $RUN/log/report.log 2>&1; echo "== report rc $?"
echo "== il7 END $(date)"
