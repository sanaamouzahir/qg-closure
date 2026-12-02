#!/bin/bash
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_sn
#SBATCH --open-mode=append
# j4_snet.slurm -- S-net (Sanaa's direct order, 2 Dec 2026): HERMES in the solver with NN-OOL's network (LS seed 2:
# R-1 frozen + the network, L_log) as the corrector = j4_snet.py all.  A copy of j4_sf.slurm (S-fit), adapted; same run
# path (hn_inloop.run_one through S-cheap's / S-stop's children, unchanged, via j4_snet_entry.py).
# Order: guards (tree, the weights' sha256 (source and copy), the references, the output folder, pool, L40S); the copy
# of the weights to $NIGHT/snet/W/; unit tests; then j4_snet.py: memory gate (exit 6), smoke (identity NETR1 == R1P;
# NET and NETT3 three steps on KHr_64 N 203 with --check; exit 5), timing of the fire and N2, price of a fire, the 56
# runs (NET, NETT3 x 28 rungs; ALT, gate 0.4, exit rule ON), tables.
# Preemption-safe (both partitions): every step resumes from its done marker (memory gate, smoke, timing), every run
# from cs.run_dag's done test (a run killed mid-way is rerun from its start in a new attempt folder); USR1 600 s before
# the limit or TERM (preemption) -> stop the child + requeue.  No dependency on any other job.
# Reads in place (never written): $NIGHT/nn_ool_4/train/LS_s2/params_final.pkl, $NIGHT/j2r2, $NIGHT/sc, $NIGHT/sstop,
# $NIGHT/lin, $NIGHT/j4a/cf/W/A-L1.npz (timing reference only), the staged inputs.  Writes only $NIGHT/$SNET_SUB.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (memory gate, smoke, timing, price check; exit); optional
# SNET_SUB (2 Dec 2026, j4_nn.slurm's NN_SUB pattern): the output sub-folder, default snet, one plain folder name, so the
# resubmission after job 31350896 (FROM_LANE_092) writes $NIGHT/snet_2 and leaves the failed $NIGHT/snet untouched.
set -u
echo "== j4_sn START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} partition ${SLURM_JOB_PARTITION:-none}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
SNET_SUB=${SNET_SUB:-snet}
echo "$SNET_SUB" | grep -Eq '^[A-Za-z0-9_][A-Za-z0-9_.-]*$' || { echo "== STOP: SNET_SUB=$SNET_SUB is not one plain folder name"; exit 2; }
export SNET_SUB
H=$NIGHT/$SNET_SUB
export HN_SUB=$SNET_SUB
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
for f in "$NIGHT" "$NIGHT/j2r2" "$NIGHT/sc" "$NIGHT/sstop" "$NIGHT/lin" "$NIGHT/j4a" "$NIGHT/nn_ool_4" "$NIGHT/sfit" "$NIGHT/af"; do
  [ "$(readlink -m "$H")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $H is a folder this job reads ($f)"; exit 2; }
done
# >>> fresh-output guard (j4_nn.slurm's)
if [ -e "$H" ] && [ -n "$(ls -A "$H" 2>/dev/null)" ]; then
  [ -f "$H/done/JOB_ID" ] && [ "$(cat "$H/done/JOB_ID")" = "${SLURM_JOB_ID:-x}" ] \
    || { echo "== STOP: the output folder $H exists, is not empty and is not this job's (done/JOB_ID); not reused"; exit 2; }
fi
mkdir -p $H/log $H/done $H/W
[ -f "$H/done/JOB_ID" ] || echo "${SLURM_JOB_ID:-x}" > "$H/done/JOB_ID"
# <<< fresh-output guard
[ -e $H/done/DONE ] && { echo "== DONE already"; exit 0; }
CH=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM; [ -n "$CH" ] && kill -TERM $CH 2>/dev/null
  sleep 60; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
PSHA=$(sed -n 's/^PARAMS_SHA = "\([0-9a-f]\{64\}\)".*/\1/p' $T/j4_snet_entry.py)
PSRC=$NIGHT/$(sed -n 's/^PARAMS_SRC = "\([^"]*\)".*/\1/p' $T/j4_snet_entry.py)
PDST=$H/W/$(sed -n 's/^PARAMS_NAME = "\([^"]*\)".*/\1/p' $T/j4_snet_entry.py)
[ -n "$PSHA" ] || { echo "== STOP: PARAMS_SHA not pinned in j4_snet_entry.py"; exit 2; }
echo "$PSHA  $PSRC" | sha256sum -c --quiet || { echo "== STOP: $PSRC is not the pinned LS weights ($PSHA)"; exit 2; }
[ -f "$PDST" ] || cp "$PSRC" "$PDST"
echo "$PSHA  $PDST" | sha256sum -c --quiet || { echo "== STOP: the copy $PDST is not the pinned LS weights ($PSHA)"; exit 2; }
[ -e $NIGHT/lin/DONE ] || { echo "== STOP: LIN missing ($NIGHT/lin/DONE)"; exit 2; }
[ -f $NIGHT/lin/lin_W.npz ] || { echo "== STOP: the ladder's lin_W.npz missing ($NIGHT/lin/lin_W.npz)"; exit 2; }
for f in $NIGHT/sc/done/DONE $NIGHT/sc/report/sc_table_A.csv $NIGHT/sstop/done/DONE $NIGHT/sstop/report/ss_table.csv; do
  [ -f $f ] || { echo "== STOP: $f missing"; exit 2; }; done
for f in $NIGHT/j2r2/runs $NIGHT/sc/runs/C2_AL1_ALT_g0p4_exiton $NIGHT/sstop/runs/A3_AL1_ALT_g0p4_exiton_T3; do
  [ -d $f ] || { echo "== STOP: $f missing"; exit 2; }; done
sha256sum $PSRC $PDST $NIGHT/lin/lin_W.npz $NIGHT/sc/report/sc_table_A.csv $NIGHT/sstop/report/ss_table.csv \
    | tee $H/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$H/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $H/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_j4_20261130/*.py experiments/S5_3d/hermes_j4_20261130/*.slurm \
    experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/eqerr_20261122/eq_passes.py \
    integrators/scheme/hermlocked.py integrators/scheme/rhem3.py experiments/S5_3d/hermlocked/hl_job10.py \
    experiments/S5_3d/hermlocked/hl_driver.py > $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_sc.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_ss.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 SNET_W=$PDST $PY -B $T/test_j4_snet.py ) \
      > $H/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_snet.py all --night $NIGHT --cpus ${SLURM_CPUS_PER_TASK:-16} ${SMOKE:+--smoke-only} >> $H/log/j4_snet.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_snet.log
echo "== j4_sn rc $rc $(date)"
exit $rc
