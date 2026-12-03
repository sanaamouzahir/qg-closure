#!/bin/bash
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=240G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_capkhr
#SBATCH --open-mode=append
# j4_capkhr.slurm -- CapKHr: the rerun of KHr_64 N 192 and N 203, BOTH arms, in one job (standing orders: mechanical fail
# = fix + resubmit, both arms in one job; 2 Dec 2026 ~22:30).  New file; no existing file edited.
# Why: in jobs 31400399 / 31407103 every label of KHr N 192 / 203 hit RESOURCE_EXHAUSTED inside the share 0.057, sized
# from the march peak only; the runs ended "ok" with 0 labels (NOTE_capt3_KHr_zero_labels_20261202.md).
#   j4_capkhr.py = j4_capnet's code path (T3, every fire on every step, relaxed label rule, check 2 record-only + probe
#   for the network arm) on the two rungs, both arms (al1 -> $NIGHT/cap_t3_khr, net -> $NIGHT/cap_net_khr; both fresh);
#   the smoke runs the label phase on KHr N 192 (10 labels) and records each process's memory peak (march AND labels);
#   the share = 1.5 x that peak; 2 processes per arm if 0.9 card holds them, else 1 per arm; preallocate false.
#   Run integrity gates: RESOURCE_EXHAUSTED in a run's logs, or 0 labelled steps with steps > 0 -> the run is not ok
#   (child exit 5, no DONE for its arm, the job exits 5).
#   $NIGHT/cap_t3, cap_net, cap_net_2 (the running jobs 31400399 / 31407103) are never written.
# Order: guards; disk rule F - OTHERS_LEFT_GB - 60 >= 20 (two arms x about 27 GB x 1.1); unit tests (both arms' lines +
# test_j4_capkhr.py); both smokes at once; the network fire timed alone; pack (exit 6 if nothing fits); both drivers at
# once; USR1 600 s before the limit -> both drivers stopped + requeue (finished runs kept; claims of interrupted ones
# removed before their rerun).
# Time 4:00 h: 2 runs per arm x (march about 150 s + 189 / 200 labels x 21 s, the median measured label wall of S-record
# job 31100163) = about 72 min a run; with 1 per arm 2.5 h, with 2 per arm about 1.3 h; tests, smokes, timing about 0.4 h;
# the slower packing x 1.5 = about 4 h.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE, CAPT3_DISK_F (free GB read right before submission), OTHERS_LEFT_GB (the unspent
# budgets of the two running jobs at submission); optional SMOKE_ONLY=1, J2_SUB.
set -u
echo "== j4_capkhr START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} partition ${SLURM_JOB_PARTITION:-none}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}" "${CAPT3_DISK_F:?}" "${OTHERS_LEFT_GB:?}"
KHRRULE=$(awk -v f="$CAPT3_DISK_F" -v l="$OTHERS_LEFT_GB" 'BEGIN { x = f - l - 60; printf "%.1f", x; exit !(x >= 20) }') \
  || { echo "== STOP: disk rule: F $CAPT3_DISK_F - $OTHERS_LEFT_GB - 60 = $KHRRULE < 20 GB"; exit 2; }
echo "== disk rule at submission: F $CAPT3_DISK_F GB - $OTHERS_LEFT_GB GB (running jobs' unspent budgets) - 60 GB (2 x 27 x 1.1) = $KHRRULE GB >= 20"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
export CAPNET_SUB=cap_net_khr
H=$NIGHT/cap_t3_khr
H2=$NIGHT/$CAPNET_SUB
SSTOP=$NIGHT/sstop
CF=$NIGHT/j4a/cf
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
# >>> output guards: both folders fresh (absent, empty, or this job's own done/JOB_ID); never a folder this job reads
for O in "$H" "$H2"; do
  for f in "$NIGHT" "$NIGHT/cap_t3" "$NIGHT/cap_net" "$NIGHT/cap_net_2" "$NIGHT/snet_2" "$NIGHT/snet" "$NIGHT/j2r2" "$NIGHT/sc" "$NIGHT/sstop" "$NIGHT/lin" "$NIGHT/j4a" "$NIGHT/nn_ool_4" "$NIGHT/af" "$NIGHT/d1" "$NIGHT/cap"; do
    [ "$(readlink -m "$O")" != "$(readlink -m "$f")" ] || { echo "== STOP: the output folder $O is a folder this job reads ($f)"; exit 2; }
  done
  if [ -e "$O" ] && [ -n "$(ls -A "$O" 2>/dev/null)" ]; then
    [ -f "$O/done/JOB_ID" ] && [ "$(cat "$O/done/JOB_ID")" = "${SLURM_JOB_ID:-x}" ] \
      || { echo "== STOP: the output folder $O exists, is not empty and is not this job's (done/JOB_ID); not reused"; exit 2; }
  fi
  mkdir -p $O/log $O/done
  [ -f "$O/done/JOB_ID" ] || echo "${SLURM_JOB_ID:-x}" > "$O/done/JOB_ID"
done
mkdir -p $H2/W
# <<< output guards
if [ -e $H/done/DONE ] && [ -e $H2/done/DONE ]; then echo "== DONE already (both arms)"; exit 0; fi
CH1=""; CH2=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH1 $CH2; do kill -TERM $p 2>/dev/null; done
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
sha256sum $SSTOP/report/ss_table.csv | grep -q ^bd1006fe || { echo "== STOP: $SSTOP/report/ss_table.csv is not the table read (sha256 bd1006fe...)"; exit 2; }
[ -d $SSTOP/runs/A3_AL1_ALT_g0p4_exiton_T3 ] || { echo "== STOP: S-stop's A3 runs missing ($SSTOP/runs/A3_AL1_ALT_g0p4_exiton_T3)"; exit 2; }
PSHA=$(sed -n 's/^PARAMS_SHA = "\([0-9a-f]\{64\}\)".*/\1/p' $T/j4_snet_entry.py)
PSRC=$NIGHT/$(sed -n 's/^PARAMS_SRC = "\([^"]*\)".*/\1/p' $T/j4_snet_entry.py)
PDST=$H2/W/$(sed -n 's/^PARAMS_NAME = "\([^"]*\)".*/\1/p' $T/j4_snet_entry.py)
[ "$PSHA" = 2b0038c8e8af8f6f7983e0f50b987a1a3caa3571dab1328bff3e52f37a16fbdc ] || { echo "== STOP: PARAMS_SHA in j4_snet_entry.py is not 2b0038c8..."; exit 2; }
echo "$PSHA  $PSRC" | sha256sum -c --quiet || { echo "== STOP: $PSRC is not the pinned LS weights ($PSHA)"; exit 2; }
[ -f "$PDST" ] || cp "$PSRC" "$PDST"
echo "$PSHA  $PDST" | sha256sum -c --quiet || { echo "== STOP: the copy $PDST is not the pinned LS weights ($PSHA)"; exit 2; }
[ -e $NIGHT/snet_2/done/DONE ] || { echo "== STOP: S-net not done ($NIGHT/snet_2/done/DONE)"; exit 2; }
echo "0e2eda5f9460b28cf062587f9dbb1b5258f982d0b598bc400ef4496966c1d6d6  $NIGHT/snet_2/report/sn_table.csv" | sha256sum -c --quiet \
    || { echo "== STOP: $NIGHT/snet_2/report/sn_table.csv is not the table read (sha256 0e2eda5f...)"; exit 2; }
REC=$NIGHT/d1/prep/first/KHk0p048_64
[ -f $REC/x19_held.npy ] && [ -f $REC/prep/KHk0p048_64.csv ] || { echo "== STOP: the unit test's real record missing ($REC)"; exit 2; }
sha256sum $CF/W/A-L1.npz $SSTOP/report/ss_table.csv $PSRC $PDST $NIGHT/snet_2/report/sn_table.csv \
    | tee $H2/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt > $H/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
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
    integrators/scheme/hermlocked.py integrators/scheme/rhem3.py experiments/S5_3d/hermlocked/hl_driver.py \
    > $H2/log/CODE_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
# >>> unit tests (both arms' lines; CAPNET_SUB kept out of the tests)
if [ ! -e $H2/done/unit_tests.ok ]; then
  ( cd /tmp && env -u CAPNET_SUB JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $PY -B $T/test_j4_capt3.py \
      && env -u CAPNET_SUB JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 SNET_W=$PDST $PY -B $T/test_j4_snet.py \
      && env -u CAPNET_SUB JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 CAPNET_W=$PDST CAPNET_REC=$REC CAPNET_SNET=$NIGHT/snet_2 CAPNET_NIGHT=$NIGHT $PY -B $T/test_j4_capnet.py \
      && env -u CAPNET_SUB JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 CAPNET_NIGHT=$NIGHT $PY -B $T/test_j4_capkhr.py ) \
      > $H2/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests"; tail -8 $H2/log/unit_tests.log; exit 3; }
  tail -1 $H2/log/unit_tests.log; date > $H2/done/unit_tests.ok
fi
# <<< unit tests
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H2/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $H2/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H2/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
ENV1="HN_SUB=cap_t3_khr IL_DATA_ROOT=$H/il_data JAX_COMPILATION_CACHE_DIR=$H/jax_cache"
ENV2="HN_SUB=$CAPNET_SUB IL_DATA_ROOT=$H2/il_data JAX_COMPILATION_CACHE_DIR=$H2/jax_cache"
# 1) both smokes at once (each: guards, estimate, smoke with the label phase on KHr N 192 + integrity + memory peaks)
env $ENV1 $PY -B $T/j4_capkhr.py all --which al1 --night $NIGHT --sstop sstop --j2 ${J2_SUB:-j2r2} --cf $CF --smoke-only >> $H/log/j4_capkhr.log 2>&1 &
CH1=$!
env $ENV2 $PY -B $T/j4_capkhr.py all --which net --night $NIGHT --j2 ${J2_SUB:-j2r2} --smoke-only >> $H2/log/j4_capkhr.log 2>&1 &
CH2=$!
wait $CH1; rs1=$?; wait $CH2; rs2=$?; CH1=""; CH2=""
echo "== smokes: al1 (cap_t3_khr) rc $rs1; net ($CAPNET_SUB) rc $rs2 $(date)"
# 2) the network fire timed alone on the card
if [ $rs2 = 0 ] && [ ! -e $H2/done/DONE ]; then
  grep -q '"NET-LS"' $H2/done/sc_timing.json 2>/dev/null || env $ENV2 $PY -B $T/j4_capkhr.py time --night $NIGHT >> $H2/log/j4_capkhr.log 2>&1
fi
if [ -n "$SMOKE" ]; then kill $MONP 2>/dev/null; echo "== SMOKE ONLY: done"; exit $(( rs1 > rs2 ? rs1 : rs2 )); fi
# 3) pack: the share from the measured all-phase peak x 1.5
NN=$($PY -B $T/j4_capkhr.py pack --night $NIGHT --cpus ${SLURM_CPUS_PER_TASK:-16} 2>>$H2/log/j4_capkhr.log); prc=$?
NN=$(echo "$NN" | tail -1); N1=$(echo "$NN" | awk '{print $1}'); N2=$(echo "$NN" | awk '{print $2}'); MF=$(echo "$NN" | awk '{print $3}')
echo "== pack: rc $prc; al1 $N1, net $N2 processes; share $MF ($H2/done/pack_khr_*.json)"
r1=$rs1; r2=$rs2
if [ $prc != 0 ]; then echo "== STOP: the packing refused (rc $prc): no run started"; N1=0; N2=0
  [ -e $H/done/DONE ] || r1=6; [ -e $H2/done/DONE ] || r2=6; fi
# 4) both drivers at once
if [ $rs1 = 0 ] && [ "${N1:-0}" -gt 0 ]; then
  env $ENV1 CAPKHR_MF=$MF $PY -B $T/j4_capkhr.py all --which al1 --night $NIGHT --sstop sstop --j2 ${J2_SUB:-j2r2} --cf $CF --cpus $N1 >> $H/log/j4_capkhr.log 2>&1 &
  CH1=$!
fi
if [ $rs2 = 0 ] && [ "${N2:-0}" -gt 0 ]; then
  env $ENV2 CAPKHR_MF=$MF $PY -B $T/j4_capkhr.py all --which net --night $NIGHT --j2 ${J2_SUB:-j2r2} --cpus $N2 >> $H2/log/j4_capkhr.log 2>&1 &
  CH2=$!
fi
[ -n "$CH1" ] && { wait $CH1; r1=$?; }
[ -n "$CH2" ] && { wait $CH2; r2=$?; }
CH1=""; CH2=""
[ -e $H/done/DONE ] && r1=0
[ -e $H2/done/DONE ] && r2=0
kill $MONP 2>/dev/null
tail -8 $H/log/j4_capkhr.log; tail -8 $H2/log/j4_capkhr.log
echo "== j4_capkhr: al1 rc $r1 DONE $([ -e $H/done/DONE ] && echo yes || echo no); net rc $r2 DONE $([ -e $H2/done/DONE ] && echo yes || echo no) $(date)"
exit $(( r1 > r2 ? r1 : r2 ))
