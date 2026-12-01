#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_capt3
#SBATCH --open-mode=append
# j4_capt3.slurm -- S-cap-T3 (Sanaa's direct order, 1 Dec 2026: in-loop data generation with the best linear map and the
# T3 stop) = j4_capt3.py all: A-L1 under ALT, gate 0.4, exit rule ON, stop variant T3 (S-stop's arm A3: its wrappers
# around S-cheap's child, unchanged), with S-cap's capture of every third step, and two plain HERM runs (scalars only).
# A copy of j4_cap.slurm (S-cap) and j4_ss.slurm (S-stop), adapted.
# Rungs: KHr_64 N 192, 203, 215; TGVk0p2_64 N 147, 156, 165; KHk0p0336_64 N 192 (H: diagnosis only); HERM on
# KHk0p0336_64 N 192 and KHr_64 N 192.  9 runs, <= 5 at once (host memory).
# Order: guards; the disk rule (CAPT3_DISK_F - 32 >= 20); S-stop done, its table (sha256 bd1006fe...) with A3 ok on the
# seven rungs; the reference runs of check 1 and the byte estimate from A3's passes.csv (refuse above 32 GB, exit 2);
# smoke (capture on KHr_64 N 215, 31 steps, captured 21, 24, 27, 30: >= 3 of 4 labelled, checks 2 / 3, >= 1 fire, T3
# counters, the tight Newton probe logged; the T3 check with --check on KHk0p0336_64 N 192, 3 steps; HERM on KHr_64 N 192,
# 7 steps; exit 5 on failure, before the runs); the 9 runs; the gating checks (1: each run == S-stop's A3 run / the
# ladder's HERM; 2: offline c == stored c to 1e-6; 3: finite; T3: theta_added 0, 0 violations, cross-check; exit 5).
# Time limit 3 h from the estimate (about 2 h, not measured); USR1 600 s before the limit -> requeue, resumable.
# No solver file is edited.  No dependency on any other job.
# Reads in place (never written): $NIGHT/sstop (A3 runs, report/ss_table.csv, done/DONE), $NIGHT/${J2_SUB:-j2r2} (the
# ladder's HERM), $NIGHT/j4a/cf/W/A-L1.npz, $NIGHT/af/cf2 (S-cap's unit test only), $NIGHT/lin, the staged inputs.  Writes only $NIGHT/cap_t3.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE, CAPT3_DISK_F (free GB of the quota file, read right before submission); optional
# SMOKE_ONLY=1 (guards, estimate, smoke, exit), J2_SUB.
set -u
echo "== j4_capt3 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}" "${CAPT3_DISK_F:?}"
CAPRULE=$(awk -v f="$CAPT3_DISK_F" 'BEGIN { x = f - 32; printf "%.1f", x; exit !(x >= 20) }') \
  || { echo "== STOP: disk rule: F $CAPT3_DISK_F - 32 = $CAPRULE < 20 GB"; exit 2; }
echo "== disk rule at submission: F $CAPT3_DISK_F GB - 32 GB = $CAPRULE GB >= 20 (quota file now: $(grep -i scratch /home/sanaamz/orcd/.quota 2>/dev/null | head -1))"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
H=$NIGHT/cap_t3
export HN_SUB=cap_t3
SSTOP=$NIGHT/sstop
CF=$NIGHT/j4a/cf
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
for f in "$SSTOP" "$CF" "$NIGHT/${J2_SUB:-j2r2}" "$NIGHT/lin" "$NIGHT/af" "$NIGHT/j4a" "$NIGHT/sc" "$NIGHT" "$NIGHT/cap"; do
  [ "$(readlink -m "$H")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $H is a folder this job reads ($f)"; exit 2; }
done
mkdir -p $H/log $H/done
[ -e $H/done/DONE ] && { echo "== DONE already"; exit 0; }
CH=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM; [ -n "$CH" ] && kill -TERM $CH 2>/dev/null
  sleep 60; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
[ -e $NIGHT/lin/DONE ] || { echo "== STOP: LIN missing ($NIGHT/lin/DONE)"; exit 2; }
[ -f $NIGHT/lin/lin_W.npz ] || { echo "== STOP: the ladder's lin_W.npz missing ($NIGHT/lin/lin_W.npz)"; exit 2; }
[ -f $CF/W/A-L1.npz ] || { echo "== STOP: J4a's A-L1 missing ($CF/W/A-L1.npz)"; exit 2; }
sha256sum $CF/W/A-L1.npz | grep -q ^084780b8 || { echo "== STOP: $CF/W/A-L1.npz is not J4a's A-L1 (sha256 084780b8...)"; exit 2; }
[ -e $SSTOP/done/DONE ] || { echo "== STOP: S-stop not done ($SSTOP/done/DONE): the A3 references of check 1"; exit 2; }
[ -f $SSTOP/report/ss_table.csv ] || { echo "== STOP: S-stop's table missing ($SSTOP/report/ss_table.csv)"; exit 2; }
sha256sum $SSTOP/report/ss_table.csv | grep -q ^bd1006fe || { echo "== STOP: $SSTOP/report/ss_table.csv is not the table read (sha256 bd1006fe...)"; exit 2; }
[ -d $SSTOP/runs/A3_AL1_ALT_g0p4_exiton_T3 ] || { echo "== STOP: S-stop's A3 runs missing ($SSTOP/runs/A3_AL1_ALT_g0p4_exiton_T3)"; exit 2; }
[ -d $NIGHT/${J2_SUB:-j2r2}/runs ] || { echo "== STOP: the ladder's runs missing ($NIGHT/${J2_SUB:-j2r2}/runs)"; exit 2; }
sha256sum $CF/W/A-L1.npz $NIGHT/lin/lin_W.npz $SSTOP/report/ss_table.csv \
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
    experiments/S5_3d/v2_trainer_20261122/v2_rec.py experiments/S5_3d/v2_trainer_20261122/v2_stageb.py \
    experiments/S5_3d/v2_trainer_20261122/v2_ops3d.py experiments/S5_3d/v2_trainer_20261122/v2_unroll.py \
    integrators/scheme/hermlocked.py integrators/scheme/rhem3.py experiments/S5_3d/hermlocked/hl_job10.py \
    experiments/S5_3d/hermlocked/hl_driver.py > $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $TN/test_hn_inloop.py && $PY -B $T/test_j4_sx.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_sc.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_ss.py       && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SC5_CF2=$NIGHT/af/cf2 $PY -B $T/test_j4_cap.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_capt3.py ) > $H/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_capt3.py all --night $NIGHT --sstop sstop --j2 ${J2_SUB:-j2r2} --cf $CF \
    --cpus ${SLURM_CPUS_PER_TASK:-16} ${SMOKE:+--smoke-only} >> $H/log/j4_capt3.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_capt3.log
echo "== j4_capt3 rc $rc $(date)"
exit $rc
