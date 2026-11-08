#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --requeue                   # every (case, flux) resumes (a finished json is skipped)
#SBATCH -J lq_screen
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lowq_new_cases/run_lq1/log/%x.%j.log
#SBATCH --open-mode=append
# NEW low-q 3-D cases, screening (PLAN.md, rules fixed before the run): 9 processes on one L40S = 3 candidates (LQ1
# multi-mode relaxation, LQ2 gentle hot bump at p 0.6, LQ3 low-Mach conductive Taylor-Green) x 3 fluxes (stock, lf,
# lfsoft), then the report OUT/md/LOWQ_SCREEN.md.  Record only.  Writes ONLY under $OUT (run_lq1).
#   cd <code tree>/experiments/S5_3d/lowq_new_cases && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=<code tree> lq.slurm
# Dry run (login node, no jax, no compute): DRYRUN=1 bash lq.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${LQ_OUT:-$MAIN/experiments/S5_3d/lowq_new_cases/run_lq1}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at 1e-12 (the probe / order-arm numerics)
export S5_ENFORCE_ACFL=0
unset JAX_PLATFORMS
echo "== low-q screening job (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$OUT" in /orcd/pool/005/sanaamz/*) echo "== STOP: OUT $OUT lies inside a read-only input"; exit 4;; esac
MAXRESTART=${LQ_MAX_RESTARTS:-2}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$OUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN
chk $D/experiments/S5_3d/lowq_new_cases/code/lq.py 2e87947ed5b6cc1ec079d51f316f1fd89c25c714656172bd36ae5e1f0095dbd3
chk $D/experiments/S5_3d/lowq_new_cases/code/lq_cases.py 1fddc5cc895ab9e5dac896f7d14566f2a96008a7cb85f4dea53e040cf465101f
chk $D/experiments/S5_3d/lowq_new_cases/code/test_lq.py 73d2d03d8e577660aaade820f38d9149db236a53abd404c58196ccc22057dcae
chk $D/experiments/S5_3d/order_loss/code/ol.py 8b51a5fbf3a2f656f9982b9ebdba18dcebd59f3e5afc541b95d5bac7aca75b62
chk $D/experiments/S5_3d/order_loss/code/ol3.py 1be7101c9021d66041b14ebe017eae5846d0de2a05337bc751771f9fcd284f41
chk $D/experiments/S5_3d/faster_scheme/code/fs.py 567ce0ada8df79d3c7a4c67632027a747347b5bc82d751f3e2f48cd1e5f0c66f
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py de1c0d7d21d66383c6152b138981c4645d8b92ab8929c47268f0475341d65b9f
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256 54d6cc1e43ec09f4daff1a9f650e453640e31192632bc99d9577a232f724693b
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256 0b62649ba8a5a763b7af4ac44075075611c9c474587acf449582a50f6a0c9fd3
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/experiments/S5_3d/code/ctx16.py ef102749106e36d62e8697deb2a224ab3dc9323ca22cb9a9f5461568607fbd71
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/integrators/scheme/rhem3.py 4fbcebd976d350fca3ba15f1fb9dc54a4080a08896ae3691cb41a7fee03b814c
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/scheme/march3.py 3aee132d5ffa156c572f7de1e16f3fbf7f281afbb4f9d4b916c5b7cb45db1a97
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/integrators/rhs/jaxfluids_heat.py 39506d105a4c66e455fd592634b3bc699737a0f508a223af33e22bd0a7232209
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
chk $D/integrators/tools/ledger3d.py 697545d261730c4fca56f8d83b0279ddf34b4f40e560429047cc7d834d8d0c50
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
#SHA-END
[ "$NG" -ge 22 ] || { echo "== STOP only $NG file gates"; exit 4; }
grep -q 'commit [0-9a-f]\{40\}' "$CODE_ROOT/DEPLOY_COMMIT.txt" 2>/dev/null || { echo "== STOP: $CODE_ROOT/DEPLOY_COMMIT.txt carries no 40-hex commit"; exit 4; }
nmc=$(grep -c . "$HFA_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$HFA_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $HFA_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain: $nmc modules sha ok"
for f in experiments/E6_scheme_ml_free/code/e6_core.py experiments/E17_tgv_linear_weights/code/e17_gpu.py experiments/cost_step_count_run_stats/code/e2_wrapper.py experiments/E6_scheme_ml_free/code/e6_scheme.py; do
  want=$(grep "  $f\$" "$HFA_MAINALL" | cut -d' ' -f1); got=$(sha256sum "$MAIN/$f" | cut -d' ' -f1)
  [ -n "$want" ] && [ "$got" = "$want" ] || { echo "== STOP main-tree $f is $got, manifest $want"; exit 4; }; echo "== main-tree sha ok $f"
done
CD=$D/experiments/S5_3d/lowq_new_cases/code
if [ -n "$DRY" ]; then
  ( cd "$D" && $PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_importwalk.py ); wrc=$?
  case $wrc in
    0) echo "== import walk PASS (no unlisted / changed outside-tree module)";;
    *) echo "== import walk rc $wrc: STOP"; exit 4;;
  esac
  ( cd "$D" && $PY -B -c "
import sys; sys.path.insert(0, '$CD'); import lq, lq_cases as LC
sys.path.insert(0, '$D/experiments/S5_3d/order_loss/code'); import ol, ol3
import fs, nnj, ctx16
assert 'jax' not in sys.modules, 'an import pulled in jax'
b, m = fs.probe_opts(); bb, mm, src = ol.probe_opts_checked(); assert (b, m) == (bb, mm), src
print('== lq imports (no jax): NU0', lq.NU0, 'ladder', lq.LADDER, 'ref sub', lq.REF_SUB, lq.CHK_SUB, 'ctx16 EXP', ctx16.EXP)
for nm in LC.CASES: e = LC.estimates(nm, 64); print('==', nm, 'h_RK3 est %.3g, CFL-1 dt / h_RK3 %.0f, T %.3f-%.3f, p min %.3f' % (e['h_rk3_est'], e['stiff_ratio_est'], e['T_min'], e['T_max'], e['p_min']))
" ) || { echo "== STOP: the lq imports fail"; exit 4; }
  ( cd "$D" && PYTHONIOENCODING=utf-8 $PY -B $CD/test_lq.py > /dev/null && echo "== laptop tests pass here (test_lq.py)" ) || { echo "== STOP: test_lq.py fails"; exit 4; }
  echo "== DRY RUN: would launch 9 processes (LQ1 / LQ2 / LQ3 x stock / lf / lfsoft) then the report into $OUT"
  exit 0
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.1
mkdir -p "$OUT/log" "$OUT/json"
cd $D
TO=${LQ_TIMEOUT:-4500}
PIDS=()
for c in LQ1 LQ2 LQ3; do
  for fl in stock lf lfsoft; do
    echo "== launch ${c}_$fl  $(date)"
    timeout $TO $PY -B $CD/lq.py run --case $c --flux $fl --out "$OUT" > "$OUT/log/${c}_$fl.log" 2>&1 &
    PIDS+=("$!:${c}_$fl")
  done
done
rc=0
for x in "${PIDS[@]}"; do
  p=${x%%:*}; n=${x##*:}; wait "$p"; r=$?; echo "== $n finished rc $r  $(date)"; [ "$r" = 0 ] || rc=1
done
PYTHONIOENCODING=utf-8 $PY -B $CD/lq.py report --out "$OUT" > "$OUT/log/report.log" 2>&1 || rc=1
head -12 "$OUT/md/LOWQ_SCREEN.md" 2>/dev/null
echo "== low-q screening job rc=$rc  $(date)"
exit $rc
