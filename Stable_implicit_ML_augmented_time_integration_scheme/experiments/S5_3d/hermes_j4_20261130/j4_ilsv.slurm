#!/bin/bash
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=03:15:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_ilsv
#SBATCH --open-mode=append
# j4_ilsv.slurm -- IL-SV, the solver retest of in-loop training round 1 (job 31433287; FROM_LANE_097 section (d);
# Sanaa's go on the two recommended maps, 3 Dec 2026) = j4_ilsv.py all.  A copy of j4_snet.slurm (S-net), adapted; same
# run path (hn_inloop.run_one through S-cheap's / S-stop's children, unchanged, via j4_ilsv_entry.py).
# Maps: NPO-LS = N-PO seed 0 ($NIGHT/il_r1_b/train/LS_s0/params_final.pkl), F-PO ($NIGHT/il_r1_b/W/F-PO.npz); both
# sha256 pinned in j4_ilsv_entry.py (read here by sed), copied to $H/W/ and checked again (source and copy).
# Order: guards (tree, the two maps, S-net's table (sha256 pinned in j4_ilsv.py), the output folder, pool, L40S); unit
# tests (with ONE real input per source: the two real map files and one real in-loop record, ILSV_REAL_REQUIRED=1); then
# j4_ilsv.py: memory gate (exit 6), smoke (6 runs on KHr_64 N 203, 3 steps, identity NPOX == FXP, --check, T3; exit 5),
# timing of the fires and N2, price of a fire, the 112 runs (NPO, NPOT3, FPO, FPOT3 x 28 rungs; ALT, gate 0.4, exit rule
# ON), tables.
# TIME 3:15: S-net (job 31354338, 56 runs of the same rungs, same packing, same smoke / timing / tests) took 62.5 min
# elapsed (sacct).  This job: 112 runs ~ 2 x 62.5 = 125 min (the F-PO fire is cheaper than S-net's; the solver dominates),
# + 2 more smoke runs and the real-input test ~ 5 min -> ~130 min x 1.5 = 195 min = 3:15.  Requeue resumes (runs by
# cs.run_dag's done test, steps by their done markers).
# Preemption-safe (both partitions): USR1 600 s before the limit or TERM (preemption) -> stop the child + requeue.  No
# dependency on any other job.
# Reads in place (never written): $NIGHT/il_r1_b (the two maps; its offline/rec for the real-input test), $NIGHT/snet_2
# (S-net's table and timing), $NIGHT/cap_t3 (one real record for the test), $NIGHT/lin, $NIGHT/j4a/cf/W/A-L1.npz (timing
# reference only), the staged inputs.  Writes only $NIGHT/$ILSV_SUB.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE; optional SMOKE_ONLY=1 (memory gate, smoke, timing, price check; exit); optional
# ILSV_SUB: the output sub-folder, default ilsv, one plain folder name.
set -u
echo "== j4_ilsv START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} partition ${SLURM_JOB_PARTITION:-none}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
ILSV_SUB=${ILSV_SUB:-ilsv}
echo "$ILSV_SUB" | grep -Eq '^[A-Za-z0-9_][A-Za-z0-9_.-]*$' || { echo "== STOP: ILSV_SUB=$ILSV_SUB is not one plain folder name"; exit 2; }
export ILSV_SUB
H=$NIGHT/$ILSV_SUB
export HN_SUB=$ILSV_SUB
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
for f in "$NIGHT" "$NIGHT/j2r2" "$NIGHT/sc" "$NIGHT/sstop" "$NIGHT/lin" "$NIGHT/j4a" "$NIGHT/nn_ool_4" "$NIGHT/sfit" "$NIGHT/af" \
         "$NIGHT/snet" "$NIGHT/snet_2" "$NIGHT/il_r1" "$NIGHT/il_r1_b" "$NIGHT/cap_t3" "$NIGHT/cap_net_2"; do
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
# >>> map copies
NSHA=$(sed -n 's/^NPO_SHA = "\([0-9a-f]\{64\}\)".*/\1/p' $T/j4_ilsv_entry.py)
NSRC=$NIGHT/$(sed -n 's/^NPO_SRC = "\([^"]*\)".*/\1/p' $T/j4_ilsv_entry.py)
NDST=$H/W/$(sed -n 's/^NPO_NAME = "\([^"]*\)".*/\1/p' $T/j4_ilsv_entry.py)
FSHA=$(sed -n 's/^FPO_SHA = "\([0-9a-f]\{64\}\)".*/\1/p' $T/j4_ilsv_entry.py)
FSRC=$NIGHT/$(sed -n 's/^FPO_SRC = "\([^"]*\)".*/\1/p' $T/j4_ilsv_entry.py)
FDST=$H/W/$(sed -n 's/^FPO_NAME = "\([^"]*\)".*/\1/p' $T/j4_ilsv_entry.py)
[ -n "$NSHA" ] || { echo "== STOP: NPO_SHA not pinned in j4_ilsv_entry.py"; exit 2; }
[ -n "$FSHA" ] || { echo "== STOP: FPO_SHA not pinned in j4_ilsv_entry.py"; exit 2; }
echo "$NSHA  $NSRC" | sha256sum -c --quiet || { echo "== STOP: $NSRC is not the pinned N-PO s0 ($NSHA)"; exit 2; }
echo "$FSHA  $FSRC" | sha256sum -c --quiet || { echo "== STOP: $FSRC is not the pinned F-PO ($FSHA)"; exit 2; }
[ -f "$NDST" ] || cp "$NSRC" "$NDST"
[ -f "$FDST" ] || cp "$FSRC" "$FDST"
echo "$NSHA  $NDST" | sha256sum -c --quiet || { echo "== STOP: the copy $NDST is not the pinned N-PO s0 ($NSHA)"; exit 2; }
echo "$FSHA  $FDST" | sha256sum -c --quiet || { echo "== STOP: the copy $FDST is not the pinned F-PO ($FSHA)"; exit 2; }
# <<< map copies
STSHA=$(sed -n 's/^SNET_TABLE_SHA = "\([0-9a-f]\{64\}\)".*/\1/p' $T/j4_ilsv.py)
STAB=$NIGHT/$(sed -n 's/^SNET_TABLE = "\([^"]*\)".*/\1/p' $T/j4_ilsv.py)
echo "$STSHA  $STAB" | sha256sum -c --quiet || { echo "== STOP: $STAB is not S-net's pinned table ($STSHA)"; exit 2; }
[ -e $NIGHT/lin/DONE ] || { echo "== STOP: LIN missing ($NIGHT/lin/DONE)"; exit 2; }
[ -f $NIGHT/lin/lin_W.npz ] || { echo "== STOP: the ladder's lin_W.npz missing ($NIGHT/lin/lin_W.npz)"; exit 2; }
for f in $NIGHT/snet_2/done/DONE $NIGHT/il_r1_b/done/DONE; do
  [ -f $f ] || { echo "== STOP: $f missing"; exit 2; }; done
sha256sum $NSRC $NDST $FSRC $FDST $STAB $NIGHT/lin/lin_W.npz \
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
# >>> unit tests
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_sc.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_ss.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 SNET_W=$NIGHT/nn_ool_4/train/LS_s2/params_final.pkl $PY -B $T/test_j4_snet.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 ILSV_NPO=$NDST ILSV_FPO=$FDST ILSV_REAL_REQUIRED=1 $PY -B $T/test_j4_ilsv.py ) \
      > $H/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
# <<< unit tests
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_ilsv.py all --night $NIGHT --cpus ${SLURM_CPUS_PER_TASK:-16} ${SMOKE:+--smoke-only} >> $H/log/j4_ilsv.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_ilsv.log
echo "== j4_ilsv rc $rc $(date)"
exit $rc
