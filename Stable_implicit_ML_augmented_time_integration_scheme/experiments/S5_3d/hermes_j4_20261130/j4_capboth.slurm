#!/bin/bash
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=05:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_capboth
#SBATCH --open-mode=append
# j4_capboth.slurm -- in-loop data generation, BOTH arms in one job, side by side on one L40S (Sanaa's direct orders,
# 2 Dec 2026 17:45 / 17:50 / 18:05: "add the network arm", "both arms as one job", "when we are running herm, we keep two
# arms, one with the linear map update, and the other one with the network update").  New file; no existing file edited.
#   arm 1  A-L1 under T3 = S-cap-T3 exactly: j4_capt3.py all (unchanged, the same arguments as j4_capt3.slurm), its
#          guards and unit-test line copied verbatim from j4_capt3.slurm; writes only $NIGHT/cap_t3.
#   arm 2  NET-LS (S-net's network: R-1 + MLP 70-32-32-5, L_log, seed 2, sha256 2b0038c8...) under T3 = j4_capnet.py all,
#          the same capture / labels / checks; check 1 against S-net's NETT3 runs ($NIGHT/snet_2); writes only $NIGHT/cap_net.
# Order: guards (both arms); disk rule F - 64 >= 20 (two 32 GB caps); unit tests (each arm's marker); the two smokes AT
# ONCE (arm 1: j4_capt3 --smoke-only; arm 2: memory gate + smoke); the network fire timed ALONE on the card (S-net's
# time step); the packing (j4_capnet.py pack: per-arm caps from each smoke's peak, 3 + 2 processes, <= 0.9 card, exit 6);
# the runs of both arms AT ONCE (two drivers, each its own cs.run_dag, resumable on its own); walls (shared-GPU flag).
# Each arm keeps its own DONE: one arm failing never stops or removes the other's runs or data; the job's rc is the
# larger of the two.  USR1 600 s before the limit or TERM (preemption) -> both drivers stopped + requeue.
# Time limit 5:30 h: parallel estimate about 3.4 h (smokes about 0.5 h; arm 2's 7 runs on 2 slots about 3 h, arm 1's 9
# on 3 slots about 2.2 h: KHr 9.5 + 40 min labels, TGV 11 + 10, KHk 14 + 45, per S-stop's A3 walls 357-557 s x 1.5
# for sharing) x 1.5.
# Reads in place (never written): $NIGHT/sstop, $NIGHT/${J2_SUB:-j2r2}, $NIGHT/j4a/cf/W/A-L1.npz, $NIGHT/af, $NIGHT/lin,
# $NIGHT/snet_2, $NIGHT/nn_ool_4/train/LS_s2/params_final.pkl, $NIGHT/d1 (one record, unit test), the staged inputs.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE, CAPT3_DISK_F (free GB of the quota file, read right before submission); optional
# SMOKE_ONLY=1 (guards, smokes, timing, exit), J2_SUB.
set -u
echo "== j4_capboth START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} partition ${SLURM_JOB_PARTITION:-none}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}" "${CAPT3_DISK_F:?}"
BOTHRULE=$(awk -v f="$CAPT3_DISK_F" 'BEGIN { x = f - 64; printf "%.1f", x; exit !(x >= 20) }') \
  || { echo "== STOP: disk rule (both arms): F $CAPT3_DISK_F - 64 = $BOTHRULE < 20 GB"; exit 2; }
echo "== disk rule at submission (both arms): F $CAPT3_DISK_F GB - 64 GB = $BOTHRULE GB >= 20"
CAPRULE=$(awk -v f="$CAPT3_DISK_F" 'BEGIN { x = f - 32; printf "%.1f", x; exit !(x >= 20) }') \
  || { echo "== STOP: disk rule: F $CAPT3_DISK_F - 32 = $CAPRULE < 20 GB"; exit 2; }
echo "== disk rule at submission: F $CAPT3_DISK_F GB - 32 GB = $CAPRULE GB >= 20 (quota file now: $(grep -i scratch /home/sanaamz/orcd/.quota 2>/dev/null | head -1))"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
H=$NIGHT/cap_t3
H2=$NIGHT/cap_net
SSTOP=$NIGHT/sstop
CF=$NIGHT/j4a/cf
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
# >>> arm 1 guards (j4_capt3.slurm, verbatim)
for f in "$SSTOP" "$CF" "$NIGHT/${J2_SUB:-j2r2}" "$NIGHT/lin" "$NIGHT/af" "$NIGHT/j4a" "$NIGHT/sc" "$NIGHT" "$NIGHT/cap"; do
  [ "$(readlink -m "$H")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $H is a folder this job reads ($f)"; exit 2; }
done
mkdir -p $H/log $H/done
# <<< arm 1 guards
# >>> arm 2 guards (j4_snet.slurm's, adapted: output $NIGHT/cap_net, fresh unless this job's)
for f in "$H" "$NIGHT" "$NIGHT/snet_2" "$NIGHT/snet" "$NIGHT/j2r2" "$NIGHT/sc" "$NIGHT/sstop" "$NIGHT/lin" "$NIGHT/j4a" "$NIGHT/nn_ool_4" "$NIGHT/af" "$NIGHT/d1" "$NIGHT/cap"; do
  [ "$(readlink -m "$H2")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $H2 is a folder this job reads ($f)"; exit 2; }
done
if [ -e "$H2" ] && [ -n "$(ls -A "$H2" 2>/dev/null)" ]; then
  [ -f "$H2/done/JOB_ID" ] && [ "$(cat "$H2/done/JOB_ID")" = "${SLURM_JOB_ID:-x}" ] \
    || { echo "== STOP: the output folder $H2 exists, is not empty and is not this job's (done/JOB_ID); not reused"; exit 2; }
fi
mkdir -p $H2/log $H2/done $H2/W
[ -f "$H2/done/JOB_ID" ] || echo "${SLURM_JOB_ID:-x}" > "$H2/done/JOB_ID"
# <<< arm 2 guards
if [ -e $H/done/DONE ] && [ -e $H2/done/DONE ]; then echo "== DONE already (both arms)"; exit 0; fi
CH1=""; CH2=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH1 $CH2; do kill -TERM $p 2>/dev/null; done
  sleep 60; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt
[ "$(head -1 $CT)" = "commit $HN_TREE" ] || { echo "== STOP: tree != HN_TREE ($CT)"; exit 2; }
# >>> arm 1 guards (j4_capt3.slurm, verbatim)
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
# <<< arm 1 guards
# >>> arm 2 guards: the pinned weights (source and copy), S-net done, its table, the NETT3 runs, the unit test's record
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
# <<< arm 2 guards
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export RCS_NO_POOL=1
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
    experiments/S5_3d/hermlocked/hl_driver.py | tee $H/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt \
    > $H2/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
# >>> arm 1 unit tests (j4_capt3.slurm's line, verbatim)
if [ ! -e $H/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $TN/test_hn_inloop.py && $PY -B $T/test_j4_sx.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_sc.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_ss.py       && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SC5_CF2=$NIGHT/af/cf2 $PY -B $T/test_j4_cap.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_capt3.py ) > $H/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
# <<< arm 1 unit tests
# >>> arm 2 unit tests
if [ ! -e $H2/done/unit_tests.ok ]; then
  ( cd /tmp && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 SNET_W=$PDST $PY -B $T/test_j4_snet.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 CAPNET_W=$PDST CAPNET_REC=$REC CAPNET_SNET=$NIGHT/snet_2 $PY -B $T/test_j4_capnet.py ) \
      > $H2/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests (arm 2)"; tail -8 $H2/log/unit_tests.log; exit 3; }
  tail -1 $H2/log/unit_tests.log; date > $H2/done/unit_tests.ok
fi
# <<< arm 2 unit tests
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H2/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $H2/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H2/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
# each driver is started directly in the background (env execs python: $! is the driver's own PID, the PID the trap stops)
ENV1="HN_SUB=cap_t3 IL_DATA_ROOT=$H/il_data JAX_COMPILATION_CACHE_DIR=$H/jax_cache"
ENV2="HN_SUB=cap_net IL_DATA_ROOT=$H2/il_data JAX_COMPILATION_CACHE_DIR=$H2/jax_cache"
# 1) the two smokes at once (each arm: guards, estimate, smoke; arm 2 also the memory gate)
env $ENV1 $PY -B $T/j4_capt3.py all --night $NIGHT --sstop sstop --j2 ${J2_SUB:-j2r2} --cf $CF --cpus ${SLURM_CPUS_PER_TASK:-16} --smoke-only >> $H/log/j4_capt3.log 2>&1 &
CH1=$!
env $ENV2 $PY -B $T/j4_capnet.py all --night $NIGHT --smoke-only >> $H2/log/j4_capnet.log 2>&1 &
CH2=$!
wait $CH1; rs1=$?; wait $CH2; rs2=$?; CH1=""; CH2=""
echo "== smokes: arm 1 (A-L1, cap_t3) rc $rs1; arm 2 (NET-LS, cap_net) rc $rs2 $(date)"
# 2) the network fire timed ALONE on the card (nothing else running)
if [ $rs2 = 0 ] && [ ! -e $H2/done/DONE ]; then
  grep -q '"NET-LS"' $H2/done/sc_timing.json 2>/dev/null || env $ENV2 $PY -B $T/j4_capnet.py time --night $NIGHT >> $H2/log/j4_capnet.log 2>&1
  echo "== timing (solo): $(grep -o '"NET-LS": [0-9.e-]*' $H2/done/sc_timing.json | head -1)"
fi
if [ -n "$SMOKE" ]; then kill $MONP 2>/dev/null; echo "== SMOKE ONLY: done"; exit $(( rs1 > rs2 ? rs1 : rs2 )); fi
# 3) the packing of the two arms on the card
NN=$($PY -B $T/j4_capnet.py pack --night $NIGHT --cpus ${SLURM_CPUS_PER_TASK:-16} 2>>$H2/log/j4_capnet.log); prc=$?
NN=$(echo "$NN" | tail -1); N1=${NN% *}; N2=${NN#* }
echo "== pack: rc $prc; arm 1 $N1 processes, arm 2 $N2 processes ($H2/done/pack_*.json)"
# 4) the runs of both arms at once (each its own driver, its own done markers, its own DONE)
r1=$rs1; r2=$rs2
if [ $prc != 0 ]; then echo "== STOP: the packing refused (rc $prc): no run started"; N1=0; N2=0
  [ -e $H/done/DONE ] || r1=6; [ -e $H2/done/DONE ] || r2=6; fi
if [ $rs1 = 0 ] && [ "${N1:-0}" -gt 0 ]; then
  env $ENV1 $PY -B $T/j4_capt3.py all --night $NIGHT --sstop sstop --j2 ${J2_SUB:-j2r2} --cf $CF --cpus $N1 >> $H/log/j4_capt3.log 2>&1 &
  CH1=$!
fi
if [ $rs2 = 0 ] && [ "${N2:-0}" -gt 0 ]; then
  env $ENV2 $PY -B $T/j4_capnet.py all --night $NIGHT --cpus $N2 >> $H2/log/j4_capnet.log 2>&1 &
  CH2=$!
fi
[ -n "$CH1" ] && { wait $CH1; r1=$?; }
[ -n "$CH2" ] && { wait $CH2; r2=$?; }
CH1=""; CH2=""
[ -e $H/done/DONE ] && r1=0
[ -e $H2/done/DONE ] && r2=0
$PY -B $T/j4_capnet.py walls --night $NIGHT >> $H2/log/j4_capnet.log 2>&1
kill $MONP 2>/dev/null
tail -12 $H/log/j4_capt3.log; tail -12 $H2/log/j4_capnet.log
echo "== j4_capboth: arm 1 (A-L1 T3, cap_t3) rc $r1 DONE $([ -e $H/done/DONE ] && echo yes || echo no); arm 2 (NET-LS T3, cap_net) rc $r2 DONE $([ -e $H2/done/DONE ] && echo yes || echo no) $(date)"
exit $(( r1 > r2 ? r1 : r2 ))
