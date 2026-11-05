#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --requeue                   # every test resumes (a finished json is skipped)
#SBATCH -J ol1_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/order_loss/run_ol1/log/%x.%j.log
#SBATCH --open-mode=append
# ORDER_LOSS_3D_INVESTIGATION v1 (5 Nov): ONE short diagnostic job for H1-H4 (PLAN.md; verdict rules there, written
# before the run).  8 independent processes in parallel on the one L40S, then the report.  Record only, nothing priced.
# Writes ONLY under $OUT (run_ol1).  READS: the E31 states / stored reference files (via the S5 case wiring), the
# main-tree E31 chain (sha-gated by hfa_mainchain.sha256).
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/order_loss/run_ol1/log
#   cd <code tree>/experiments/S5_3d/order_loss && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=<code tree> ol.slurm
# Dry run (login node, no jax, no compute): DRYRUN=1 bash ol.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${OL_OUT:-$MAIN/experiments/S5_3d/order_loss/run_ol1}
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
echo "== order-loss job (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$OUT" in /orcd/pool/005/sanaamz/*) echo "== STOP: OUT $OUT lies inside a read-only input"; exit 4;; esac
MAXRESTART=${OL_MAX_RESTARTS:-3}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$OUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN
#SHA-END
[ "$NG" -ge 14 ] || { echo "== STOP only $NG file gates"; exit 4; }
grep -q 'commit [0-9a-f]\{40\}' "$CODE_ROOT/DEPLOY_COMMIT.txt" 2>/dev/null || { echo "== STOP: $CODE_ROOT/DEPLOY_COMMIT.txt carries no 40-hex commit"; exit 4; }
nmc=$(grep -c . "$HFA_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$HFA_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $HFA_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain: $nmc modules sha ok"
for c in KHr_64 TGV64; do
  n=$(ls /orcd/pool/005/sanaamz/E31/DS/ref/$c 2>/dev/null | grep -c '^h4_[0-9]*\.npy$'); echo "== stored reference $c: $n h4 files"
  [ "$n" -ge 400 ] || { echo "== STOP reference $c has $n files"; exit 4; }
done
CD=$D/experiments/S5_3d/order_loss/code
if [ -n "$DRY" ]; then
  ( cd "$D" && $PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_importwalk.py ); wrc=$?
  case $wrc in
    0) echo "== import walk PASS (no unlisted / changed outside-tree module)";;
    *) echo "== import walk rc $wrc: STOP"; exit 4;;
  esac
  ( cd "$D" && $PY -B -c "import sys; sys.path.insert(0, '$CD'); import ol, ol_report; assert 'jax' not in sys.modules, 'ol import pulled in jax'; print('== ol imports (no jax):', ol.C0, ol.WIN, ol.M_FORMULA, ol.M_RK3)" ) || { echo "== STOP: ol.py does not import"; exit 4; }
  ( cd "$D" && $PY -B -c "import sys; sys.path.insert(0, '$CD'); import ol; b, m, src = ol.probe_opts_checked(); assert 'jax' not in sys.modules; print('== probe options source:', src)" ) || { echo "== STOP: probe options differ from fs.probe_opts"; exit 4; }
  echo "== DRY RUN: would launch 8 processes (h1 numpy, h1 jax, h24 KHr_64 / TGVL_64, h3 KHr_64 / TGVL_64 x stock / smooth) then the report"
  exit 0
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.11   # 7 GPU processes x 0.11 (h1 numpy runs on the CPU)
mkdir -p "$OUT/log" "$OUT/json"
cd $D
PIDS=()
launch() { local name=$1 plat=$2; shift 2; echo "== launch $name ($plat): $*  $(date)"; if [ "$plat" = cpu ]; then set -- env JAX_PLATFORMS=cpu timeout 9600 $PY -B $CD/ol.py "$@"; else set -- timeout 9600 $PY -B $CD/ol.py "$@"; fi; "$@" --out "$OUT" > "$OUT/log/$name.log" 2>&1 & PIDS+=("$!:$name"); }
launch h1_numpy cpu h1 --xp numpy
launch h1_jax gpu h1 --xp jax
launch h24_KH gpu h24 --case KHr_64
launch h24_TGV gpu h24 --case TGVL_64
launch h3_KH_stock gpu h3 --case KHr_64 --flux stock
launch h3_KH_smooth gpu h3 --case KHr_64 --flux smooth
launch h3_TGV_stock gpu h3 --case TGVL_64 --flux stock
launch h3_TGV_smooth gpu h3 --case TGVL_64 --flux smooth
rc=0
for x in "${PIDS[@]}"; do
  p=${x%%:*}; n=${x##*:}; wait "$p"; r=$?; echo "== $n finished rc $r  $(date)"; [ "$r" = 0 ] || rc=1
done
$PY -B $CD/ol_report.py --out "$OUT" > "$OUT/log/report.log" 2>&1 || rc=1
head -20 "$OUT/md/ORDER_LOSS.md" 2>/dev/null
echo "== order-loss job rc=$rc  $(date)"
exit $rc
