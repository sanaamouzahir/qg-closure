#!/bin/bash
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=240G
#SBATCH --time=04:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_capnet2
#SBATCH --open-mode=append
# j4_capnet2.slurm -- CapNet2: the NETWORK arm of CapBoth ALONE (2 Dec 2026 ~20:00 ruling, after job 31400399's network
# smoke stopped on check 2: offline c vs stored c 6.3e-5 - 2.7e-4 against 1e-6).  New file; no existing file edited.
#   j4_capnet.py all --which net with CAPNET_SUB=cap_net_2: NET-LS (R-1 + MLP 70-32-32-5, L_log, seed 2, sha256
#   2b0038c8...) under T3, ALT, gate 0.4, exit rule ON; every fire of every step's first full attempt (+ the plain pass
#   after the first fire on n % 3 == 0); labels with u* (rule a kept); 90 GB cap; check 1 vs S-net's NETT3 runs.
#   Check 2 is RECORD ONLY for this arm; the precision probe (default / highest matmul precision, CPU, numpy float64
#   against the stored c) is recorded on every fire and STOPS (exit 5) if the default path differs from the stored c by
#   max |diff| / max |c| >= 1e-3 on a fire (j4_capnet.PROBE_STOP: TF32 differences are ~1e-4, a wiring bug O(1e-2)):
#   then the stored c is not what we think.
#   Writes only $NIGHT/cap_net_2 (fresh: must not exist, or be this job's own); $NIGHT/cap_net (job 31400399) is never
#   touched.  The A-L1 arm keeps running in 31400399.
# Order: guards (weights source + copy, S-net done, its table, the NETT3 runs, the unit test's record, output folder);
# disk rule F - 90 - (arm 1's unspent budget, ARM1_LEFT_GB) >= 20; unit tests (the CapBoth line); memory gate + smoke
# (with the probe); the fire timed alone (S-net's time step); the 7 runs (4 at once); tables.
# Time 4:30 h: arm 2 alone about 3.0 h (not measured): 1,249 labelled steps x 21 s (median label wall, S-record job
# 31100163) + marches (S-stop A3 walls x 1.5) = 8.5 run-hours on 4 slots, tail and the 7-run waves about 2.5 h, tests,
# smoke and timing about 0.5 h; x 1.5.  USR1 600 s before the limit -> stop + requeue; runs resume (j4_capnet's markers;
# an interrupted run's byte claim is removed before its rerun).
# Env: NIGHT, S5_CODE_ROOT, HN_TREE, CAPT3_DISK_F (free GB, read right before submission), ARM1_LEFT_GB (90 minus the
# bytes arm 1's ledger holds at submission); optional SMOKE_ONLY=1, J2_SUB.
set -u
echo "== j4_capnet2 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} partition ${SLURM_JOB_PARTITION:-none}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}" "${CAPT3_DISK_F:?}" "${ARM1_LEFT_GB:?}"
NETRULE=$(awk -v f="$CAPT3_DISK_F" -v l="$ARM1_LEFT_GB" 'BEGIN { x = f - 90 - l; printf "%.1f", x; exit !(x >= 20) }') \
  || { echo "== STOP: disk rule: F $CAPT3_DISK_F - 90 - $ARM1_LEFT_GB = $NETRULE < 20 GB"; exit 2; }
echo "== disk rule at submission: F $CAPT3_DISK_F GB - 90 GB (this arm) - $ARM1_LEFT_GB GB (arm 1 left) = $NETRULE GB >= 20"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
export CAPNET_SUB=cap_net_2
H2=$NIGHT/$CAPNET_SUB
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
for f in "$NIGHT" "$NIGHT/cap_net" "$NIGHT/cap_t3" "$NIGHT/snet_2" "$NIGHT/snet" "$NIGHT/j2r2" "$NIGHT/sc" "$NIGHT/sstop" "$NIGHT/lin" "$NIGHT/j4a" "$NIGHT/nn_ool_4" "$NIGHT/af" "$NIGHT/d1" "$NIGHT/cap"; do
  [ "$(readlink -m "$H2")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $H2 is a folder this job reads ($f)"; exit 2; }
done
if [ -e "$H2" ] && [ -n "$(ls -A "$H2" 2>/dev/null)" ]; then
  [ -f "$H2/done/JOB_ID" ] && [ "$(cat "$H2/done/JOB_ID")" = "${SLURM_JOB_ID:-x}" ] \
    || { echo "== STOP: the output folder $H2 exists, is not empty and is not this job's (done/JOB_ID); not reused"; exit 2; }
fi
mkdir -p $H2/log $H2/done $H2/W
[ -f "$H2/done/JOB_ID" ] || echo "${SLURM_JOB_ID:-x}" > "$H2/done/JOB_ID"
[ -e $H2/done/DONE ] && { echo "== DONE already"; exit 0; }
CH2=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH2; do kill -TERM $p 2>/dev/null; done
  sleep 60; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
[ -e $NIGHT/lin/DONE ] || { echo "== STOP: LIN missing ($NIGHT/lin/DONE)"; exit 2; }
[ -f $NIGHT/lin/lin_W.npz ] || { echo "== STOP: the ladder's lin_W.npz missing ($NIGHT/lin/lin_W.npz)"; exit 2; }
PSHA=$(sed -n 's/^PARAMS_SHA = "\([0-9a-f]\{64\}\)".*/\1/p' $T/j4_snet_entry.py)
PSRC=$NIGHT/$(sed -n 's/^PARAMS_SRC = "\([^"]*\)".*/\1/p' $T/j4_snet_entry.py)
PDST=$H2/W/$(sed -n 's/^PARAMS_NAME = "\([^"]*\)".*/\1/p' $T/j4_snet_entry.py)
[ "$PSHA" = 2b0038c8e8af8f6f7983e0f50b987a1a3caa3571dab1328bff3e52f37a16fbdc ] || { echo "== STOP: PARAMS_SHA in j4_snet_entry.py is not 2b0038c8..."; exit 2; }
echo "$PSHA  $PSRC" | sha256sum -c --quiet || { echo "== STOP: $PSRC is not the pinned LS weights ($PSHA)"; exit 2; }
[ -f "$PDST" ] || cp "$PSRC" "$PDST"
echo "$PSHA  $PDST" | sha256sum -c --quiet || { echo "== STOP: the copy $PDST is not the pinned LS weights ($PSHA)"; exit 2; }
[ -e $NIGHT/snet_2/done/DONE ] || { echo "== STOP: S-net not done ($NIGHT/snet_2/done/DONE): the NETT3 references of check 1"; exit 2; }
echo "0e2eda5f9460b28cf062587f9dbb1b5258f982d0b598bc400ef4496966c1d6d6  $NIGHT/snet_2/report/sn_table.csv" | sha256sum -c --quiet \
    || { echo "== STOP: $NIGHT/snet_2/report/sn_table.csv is not the table read (sha256 0e2eda5f...)"; exit 2; }
[ -d $NIGHT/snet_2/runs/NETT3_NETLS_ALT_g0p4_exiton ] || { echo "== STOP: S-net's NETT3 runs missing"; exit 2; }
REC=$NIGHT/d1/prep/first/KHk0p048_64
[ -f $REC/x19_held.npy ] && [ -f $REC/prep/KHk0p048_64.csv ] || { echo "== STOP: the unit test's real record missing ($REC)"; exit 2; }
sha256sum $PSRC $PDST $NIGHT/snet_2/report/sn_table.csv $REC/prep/KHk0p048_64.csv \
    | tee $H2/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $H2/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/hermes_j4_20261130/*.py experiments/S5_3d/hermes_j4_20261130/*.slurm \
    experiments/S5_3d/hermes_night_20261129/*.py experiments/S5_3d/eqerr_20261122/eq_passes.py \
    experiments/S5_3d/v2_trainer_20261122/v2_rec.py experiments/S5_3d/v2_trainer_20261122/v2_stageb.py \
    experiments/S5_3d/v2_trainer_20261122/v2_ops3d.py experiments/S5_3d/v2_trainer_20261122/v2_unroll.py \
    integrators/scheme/hermlocked.py integrators/scheme/rhem3.py experiments/S5_3d/hermlocked/hl_job10.py \
    experiments/S5_3d/hermlocked/hl_driver.py > $H2/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
# >>> arm 2 unit tests (CapBoth's line; CAPNET_SUB is not passed to the tests: they check the default and the override)
if [ ! -e $H2/done/unit_tests.ok ]; then
  ( cd /tmp && env -u CAPNET_SUB JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 SNET_W=$PDST $PY -B $T/test_j4_snet.py \
      && env -u CAPNET_SUB JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 CAPNET_W=$PDST CAPNET_REC=$REC CAPNET_SNET=$NIGHT/snet_2 CAPNET_NIGHT=$NIGHT $PY -B $T/test_j4_capnet.py ) \
      > $H2/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests (arm 2)"; tail -8 $H2/log/unit_tests.log; exit 3; }
  tail -1 $H2/log/unit_tests.log; date > $H2/done/unit_tests.ok
fi
# <<< arm 2 unit tests
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H2/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H2/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
ENV2="HN_SUB=$CAPNET_SUB IL_DATA_ROOT=$H2/il_data JAX_COMPILATION_CACHE_DIR=$H2/jax_cache"
# 1) memory gate + smoke (with the probe)
env $ENV2 $PY -B $T/j4_capnet.py all --which net --night $NIGHT --j2 ${J2_SUB:-j2r2} --smoke-only >> $H2/log/j4_capnet.log 2>&1 &
CH2=$!
wait $CH2; rs2=$?; CH2=""
echo "== smoke (NET-LS, $CAPNET_SUB) rc $rs2 $(date); probe: $(grep -o '"tf32_confirmed": [a-z]*' $H2/done/smoke*.json 2>/dev/null | head -2 | tr '\n' ' ')"
[ $rs2 = 0 ] || { kill $MONP 2>/dev/null; tail -12 $H2/log/j4_capnet.log; exit $rs2; }
# 2) the network fire timed ALONE on the card
grep -q '"NET-LS"' $H2/done/sc_timing.json 2>/dev/null || env $ENV2 $PY -B $T/j4_capnet.py time --night $NIGHT >> $H2/log/j4_capnet.log 2>&1
echo "== timing (solo): $(grep -o '"NET-LS": [0-9.e-]*' $H2/done/sc_timing.json | head -1)"
if [ -n "$SMOKE" ]; then kill $MONP 2>/dev/null; echo "== SMOKE ONLY: done"; exit 0; fi
# 2) the 7 runs, 4 at once
env $ENV2 $PY -B $T/j4_capnet.py all --which net --night $NIGHT --j2 ${J2_SUB:-j2r2} --cpus 4 >> $H2/log/j4_capnet.log 2>&1 &
CH2=$!
wait $CH2; r2=$?; CH2=""
[ -e $H2/done/DONE ] && r2=0
kill $MONP 2>/dev/null
tail -12 $H2/log/j4_capnet.log
echo "== j4_capnet2: NET-LS T3 ($CAPNET_SUB) rc $r2 DONE $([ -e $H2/done/DONE ] && echo yes || echo no) $(date)"
exit $r2
