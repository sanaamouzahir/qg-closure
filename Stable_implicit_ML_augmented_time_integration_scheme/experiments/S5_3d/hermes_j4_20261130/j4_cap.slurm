#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J j4_cap
#SBATCH --open-mode=append
# j4_cap.slurm -- S-cap (TO_LANE_051 section 2) = j4_cap.py all: the corrector under ALT, gate 0.4, exit rule ON, through
# its existing child, with a capture of every third step (first fire, the plain pass after it, every later fire: the
# stencil's inputs, D_(k-1), c, the iterate, u*, d_tight) and two plain HERM runs with the step scalars only.  A copy of
# j4_sl.slurm (S-large), adapted; same run path (hn_inloop.run_one; S-cheap's and S-c5's children, unchanged).
#   CAP_STENCIL=A-L1   S-cheap's child (J4a's A-L1.npz, sha256 084780b8...), the arm of C2
#   CAP_STENCIL=C-5    S-c5's child   (CF2's C-5.npz, sha256 70fe1fe3...), the arm of K1
# Rungs: KHr_64 N 192, 203, 215; TGVk0p2_64 N 147, 156, 165; KHk0p0336_64 N 192 (H: diagnosis only); HERM (scalars
# only) on KHk0p0336_64 N 192 and KHr_64 N 192.  9 runs, <= 5 at once (host memory).
# Order: guards; the disk rule of the submission (CAP_DISK_F, CAP_DISK_D1); the reference runs of check 1 and the byte
# estimate (refuse above 32 GB, exit 2); smoke (the capture child on KHr_64 N 215, 31 steps, capturing steps 21, 24, 27,
# 30: >= 3 of 4 labelled, checks 2 and 3, >= 1 captured fire; HERM on KHr_64 N 192, 7 steps; exit 5 on failure, before
# the runs; TO_LANE_052 ruling 5); the 9 runs; the three gating checks
# (1: each run == its reference run; 2: offline c == stored c to 1e-6; 3: every stored field finite; exit 5 on failure).
# No solver file is edited.  Resumable (cs.run_dag done markers); USR1 600 s before the limit -> requeue.  No dependency
# on any other job.
# Reads in place (never written): $NIGHT/${SC_REF:-sc} (A-L1: S-cheap's C2 runs) or $NIGHT/${SC5_REF:-sc5} (C-5: S-c5's K1
# runs), $NIGHT/${J2_SUB:-j2r2} (the ladder's HERM runs), $NIGHT/j4a/cf/W/A-L1.npz or $NIGHT/${CF2_SUB:-af/cf2}
# (W/C-5.npz, fit_info.json), $NIGHT/lin, the staged inputs.  Writes only $NIGHT/cap/<AL1|C5>.
# Env: NIGHT, S5_CODE_ROOT, HN_TREE, CAP_STENCIL (A-L1 | C-5), CAP_DISK_F (free GB of the quota file, read right before
# submission), CAP_DISK_D1 (GB that D1 may still write of its 195 GB); optional SMOKE_ONLY=1 (guards, estimate, smoke,
# exit), SC_REF, SC5_REF, J2_SUB, CF2_SUB.
set -u
echo "== j4_cap START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${NIGHT:?}" "${S5_CODE_ROOT:?}" "${HN_TREE:?}" "${CAP_STENCIL:?}" "${CAP_DISK_F:?}" "${CAP_DISK_D1:?}"
case "$CAP_STENCIL" in
  A-L1) CAPT=AL1 ;;
  C-5) CAPT=C5 ;;
  *) echo "== STOP: CAP_STENCIL is A-L1 or C-5 (got $CAP_STENCIL)"; exit 2 ;;
esac
CAPRULE=$(awk -v f="$CAP_DISK_F" -v d="$CAP_DISK_D1" 'BEGIN { x = f - d - 32; printf "%.1f", x; exit !(x >= 20) }') \
  || { echo "== STOP: disk rule: F $CAP_DISK_F - D1 $CAP_DISK_D1 - 32 = $CAPRULE < 20 GB"; exit 2; }
echo "== disk rule at submission: F $CAP_DISK_F GB - D1 $CAP_DISK_D1 GB - 32 GB = $CAPRULE GB >= 20 (quota file now: $(grep -i scratch /home/sanaamz/orcd/.quota 2>/dev/null | head -1))"
SMOKE=${SMOKE_ONLY:-}; [ "$SMOKE" = 0 ] && SMOKE=""
H=$NIGHT/cap/$CAPT
export HN_SUB=cap/$CAPT
SCHEAP=$NIGHT/${SC_REF:-sc}
SC5DIR=$NIGHT/${SC5_REF:-sc5}
CF2=$NIGHT/${CF2_SUB:-af/cf2}
CF=$NIGHT/j4a/cf
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
T=$S5_CODE_ROOT/experiments/S5_3d/hermes_j4_20261130
TN=$S5_CODE_ROOT/experiments/S5_3d/hermes_night_20261129
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$H/il_data
for f in "$SCHEAP" "$SC5DIR" "$CF2" "$CF" "$NIGHT/${J2_SUB:-j2r2}" "$NIGHT/lin" "$NIGHT/af" "$NIGHT/j4a" "$NIGHT" "$NIGHT/cap"; do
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
if [ "$CAP_STENCIL" = A-L1 ]; then
  [ -f $CF/W/A-L1.npz ] || { echo "== STOP: J4a's A-L1 missing ($CF/W/A-L1.npz)"; exit 2; }
  sha256sum $CF/W/A-L1.npz | grep -q ^084780b8 || { echo "== STOP: $CF/W/A-L1.npz is not J4a's A-L1 (sha256 084780b8...)"; exit 2; }
  [ -d $SCHEAP/runs ] || { echo "== STOP: S-cheap's runs (the references of check 1) missing ($SCHEAP/runs)"; exit 2; }
  CAPREAD="$CF/W/A-L1.npz"
else
  [ -f $CF2/W/C-5.npz ] || { echo "== STOP: CF2's stencil $CF2/W/C-5.npz missing"; exit 2; }
  [ -f $CF2/fit_info.json ] || { echo "== STOP: CF2's fit_info.json missing ($CF2/fit_info.json)"; exit 2; }
  sha256sum $CF2/W/C-5.npz | grep -q ^70fe1fe3 || { echo "== STOP: $CF2/W/C-5.npz is not CF2's C-5 (sha256 70fe1fe3...)"; exit 2; }
  [ -d $SC5DIR/runs ] || { echo "== STOP: S-c5's runs (the references of check 1) missing ($SC5DIR/runs)"; exit 2; }
  CAPREAD="$CF2/W/C-5.npz $CF2/fit_info.json"
fi
sha256sum $CAPREAD $NIGHT/lin/lin_W.npz | tee $H/log/READ_SHA256_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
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
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SC5_CF2=$CF2 $PY -B $T/test_j4_sc5.py \
      && env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SC5_CF2=$CF2 $PY -B $T/test_j4_cap.py ) > $H/log/unit_tests.log 2>&1 \
      || { echo "== STOP: unit tests"; tail -8 $H/log/unit_tests.log; exit 3; }
  tail -1 $H/log/unit_tests.log; date > $H/done/unit_tests.ok
fi
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $H/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
  free -g | awk 'NR==2 {print "host_used_GB", $3}' >> $H/log/host_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 30; done ) &
MONP=$!
$PY -B $T/j4_cap.py all --night $NIGHT --stencil $CAP_STENCIL --sc ${SC_REF:-sc} --sc5 ${SC5_REF:-sc5} --j2 ${J2_SUB:-j2r2} \
    --cf $CF --cf2 $CF2 --cpus ${SLURM_CPUS_PER_TASK:-16} ${SMOKE:+--smoke-only} >> $H/log/j4_cap.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
tail -20 $H/log/j4_cap.log
echo "== j4_cap rc $rc $(date)"
exit $rc
