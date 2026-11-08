#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --requeue                   # every test resumes (a finished json is skipped)
#SBATCH -J spv_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/smooth_positivity/run_spv/log/%x.%j.log
#SBATCH --open-mode=append
# SMOOTH POSITIVITY validation (spec SMOOTH_POSITIVITY_HEATERS v1; PLAN.md sections 4-5, rules fixed before the run):
# strong + weak heater, one L40S, three waves of parallel processes (A: 4 aux + 10 positivity runs; B: 10 order marches +
# 2 ladder runs; C: 2 ladder runs), then the report (OUT/md/SMOOTH_POSITIVITY.md).  Record only.  Writes ONLY under $OUT.
#   cd <code tree>/experiments/S5_3d/smooth_positivity && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=<code tree> spv.slurm
# Dry run (login node, no jax, no compute): DRYRUN=1 bash spv.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${SPV_OUT:-$MAIN/experiments/S5_3d/smooth_positivity/run_spv}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at 1e-12 (the order-arm numerics, as job 28030008)
export S5_ENFORCE_ACFL=0
export OL_LEAD=24 OL_WIN=48 OL_M=2,4,8 OL_M_RK3=0.5,1,2 OL_ERR_MIN=2e-11 OL_LOCAL_AT_LEAD=1 OL_REPORT_V=2   # = ol3.slurm
unset JAX_PLATFORMS
echo "== smooth positivity validation (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$OUT" in /orcd/pool/005/sanaamz/*) echo "== STOP: OUT $OUT lies inside a read-only input"; exit 4;; esac
MAXRESTART=${SPV_MAX_RESTARTS:-2}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$OUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN
chk $D/experiments/S5_3d/smooth_positivity/code/spos.py 0ef1c0a6c371b2e69d819d8368f0915d765bfe5aa9d79cfefc1a043f1c12c7cd
chk $D/experiments/S5_3d/smooth_positivity/code/spv.py bfa553b6b7fc8c59a99f3d6941df73741f05bddf662e8a3b35d02319e203acf3
chk $D/experiments/S5_3d/smooth_positivity/code/spv_report.py 2796a516cf28402cc52723a76a57c38d79cdcb96f5e4290f70953f599603ed18
chk $D/experiments/S5_3d/smooth_positivity/code/test_spos.py 98be12adcf16caa44ea4516433e7b5c69711f33778548820fcc131424bbda2c3
chk $D/experiments/S5_3d/order_loss/code/ol.py 8b51a5fbf3a2f656f9982b9ebdba18dcebd59f3e5afc541b95d5bac7aca75b62
chk $D/experiments/S5_3d/order_loss/code/ol3.py 1be7101c9021d66041b14ebe017eae5846d0de2a05337bc751771f9fcd284f41
chk $D/experiments/S5_3d/faster_scheme/code/fs.py 567ce0ada8df79d3c7a4c67632027a747347b5bc82d751f3e2f48cd1e5f0c66f
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py de1c0d7d21d66383c6152b138981c4645d8b92ab8929c47268f0475341d65b9f
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256 54d6cc1e43ec09f4daff1a9f650e453640e31192632bc99d9577a232f724693b
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256 0b62649ba8a5a763b7af4ac44075075611c9c474587acf449582a50f6a0c9fd3
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/integrators/scheme/rhem3.py 4fbcebd976d350fca3ba15f1fb9dc54a4080a08896ae3691cb41a7fee03b814c
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/scheme/march3.py 3aee132d5ffa156c572f7de1e16f3fbf7f281afbb4f9d4b916c5b7cb45db1a97
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/integrators/rhs/jaxfluids_heat.py 39506d105a4c66e455fd592634b3bc699737a0f508a223af33e22bd0a7232209
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
chk $D/integrators/tools/ledger3d.py 697545d261730c4fca56f8d83b0279ddf34b4f40e560429047cc7d834d8d0c50
#SHA-END
[ "$NG" -ge 22 ] || { echo "== STOP only $NG file gates"; exit 4; }
grep -q 'commit [0-9a-f]\{40\}' "$CODE_ROOT/DEPLOY_COMMIT.txt" 2>/dev/null || { echo "== STOP: $CODE_ROOT/DEPLOY_COMMIT.txt carries no 40-hex commit"; exit 4; }
nmc=$(grep -c . "$HFA_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$HFA_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $HFA_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain: $nmc modules sha ok"
for c in H1_64:3393 Q1a_64:1010; do
  n=${c%%:*}; w=${c##*:}
  for k in 0 100 $w; do
    f=/orcd/pool/005/sanaamz/E31/ref/$n/h4_$(printf %06d $k).npy; [ -f "$f" ] || { echo "== STOP reference $f missing"; exit 4; }
  done
  echo "== stored reference $n: c 0, 100, $w present"
done
JF=$MAIN/JAXFLUIDS/src/jaxfluids
chk_jf() { local f=$1 want=$2 got; got=$(sha256sum "$JF/$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP installed jaxfluids $f is $got, not $want (the hook was written against it)"; exit 4; }; echo "== jaxfluids sha ok $f"; }
chk_jf solvers/positivity/limiter_interpolation.py 9d1b08623262c09c96fdc04370405aa0bb20fa84cc14cb0e9ef1809d7699e7ad
chk_jf solvers/positivity/positivity_handler.py 395a3fb82e14c57969032a60cc247be3f587da8868c8681c32444a89e57ab9fe
chk_jf solvers/convective_fluxes/high_order_godunov.py 80797213c999547f10f35fa28eb3ec3bfd6fb167910e413ae53b488928980408
CD=$D/experiments/S5_3d/smooth_positivity/code
if [ -n "$DRY" ]; then
  ( cd "$D" && $PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_importwalk.py ); wrc=$?
  case $wrc in
    0) echo "== import walk PASS (no unlisted / changed outside-tree module)";;
    *) echo "== import walk rc $wrc: STOP"; exit 4;;
  esac
  ( cd "$D" && $PY -B -c "import sys; sys.path.insert(0, '$CD'); import spv, spv_report, spos; assert 'jax' not in sys.modules, 'spv import pulled in jax'; print('== spv imports (no jax):', spv.ARMS, spv.WINDOW, spos.SIGMA, round(spos.floor_ratio(0.5), 4))" ) || { echo "== STOP: spv.py does not import"; exit 4; }
  ( cd "$D" && $PY -B $CD/spv_report.py --out "${TMPDIR:-/tmp}/spv_dry_$$" > /dev/null; grep -q "Verdict: INCOMPLETE" "${TMPDIR:-/tmp}/spv_dry_$$/md/SMOOTH_POSITIVITY.md" && echo "== report on an empty OUT: INCOMPLETE (ok)"; rm -rf "${TMPDIR:-/tmp}/spv_dry_$$" ) || { echo "== STOP: spv_report.py fails on an empty OUT"; exit 4; }
  echo "== DRY RUN: would launch wave A (aux H1/Q1a x soft/lf0; pos H1/Q1a x soft_prod/lf0_prod/soft_sp/lf0_sp/soft_sp100), wave B (march H1/Q1a x soft_prod/soft_sp/lf0_sp/soft_sp25/soft_sp100; ladder H1 x soft_sp/lf0_sp), wave C (ladder Q1a x soft_sp/lf0_sp), then the report"
  exit 0
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$OUT/log"
cd $D
launch() { local name=$1; shift; echo "== launch $name: $*  $(date)"; timeout $TO $PY -B $CD/spv.py "$@" --out "$OUT" >> "$OUT/log/$name.log" 2>&1 & PIDS+=("$!:$name"); }
waitall() { for x in "${PIDS[@]}"; do p=${x%%:*}; n=${x##*:}; wait "$p"; r=$?; echo "== $n finished rc $r  $(date)"; [ "$r" = 0 ] || rc=1; done; }
rc=0
# wave A: 4 aux (0.08 of the GPU each) + 10 positivity runs (0.06 each)
TO=1500
PIDS=()
for c in H1_64 Q1a_64; do
  for fl in soft lf0; do XLA_PYTHON_CLIENT_MEM_FRACTION=0.08 launch aux_${c}_$fl aux --case $c --flux $fl; done
  for arm in soft_sp lf0_sp soft_prod lf0_prod soft_sp100; do XLA_PYTHON_CLIENT_MEM_FRACTION=0.06 launch pos_${c}_$arm pos --case $c --arm $arm; done
done
waitall
$PY -B $CD/spv_report.py --out "$OUT" > "$OUT/log/report_waveA.log" 2>&1 || true
# wave B: 10 order marches + the 2 strong-heater ladder runs (0.075 each, as job 28030008's marches)
TO=2100
PIDS=()
for c in H1_64 Q1a_64; do
  for arm in soft_sp lf0_sp soft_prod soft_sp25 soft_sp100; do XLA_PYTHON_CLIENT_MEM_FRACTION=0.075 launch m_${c}_$arm march --case $c --arm $arm; done
done
for arm in soft_sp lf0_sp; do XLA_PYTHON_CLIENT_MEM_FRACTION=0.075 launch l_H1_64_$arm ladder --case H1_64 --arm $arm; done
waitall
# wave C: the 2 weak-heater ladder runs
TO=900
PIDS=()
for arm in soft_sp lf0_sp; do XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 launch l_Q1a_64_$arm ladder --case Q1a_64 --arm $arm; done
waitall
$PY -B $CD/spv_report.py --out "$OUT" > "$OUT/log/report.log" 2>&1; rr=$?
head -30 "$OUT/md/SMOOTH_POSITIVITY.md" 2>/dev/null
echo "== smooth positivity validation: processes rc=$rc, report rc=$rr (0 = PASS)  $(date)"
exit $rc
