#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue                   # every test resumes (a finished json is skipped)
#SBATCH -J ol2_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/order_loss/run_ol2/log/%x.%j.log
#SBATCH --open-mode=append
# ORDER_LOSS job 2 (5 Nov, PLAN.md section 5): the H3 rerun only (4 processes), clean windows; job 1 = ol.slurm.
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
OUT=${OL_OUT:-$MAIN/experiments/S5_3d/order_loss/run_ol2}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at 1e-12 (the probe / order-arm numerics)
export S5_ENFORCE_ACFL=0
export OL_LEAD=48 OL_WIN=96 OL_M=2,3,4,6,8,12 OL_M_RK3=1,1.5,2 OL_ERR_MIN=2e-11 OL_LOCAL_AT_LEAD=1 OL_REPORT_V=2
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
chk $D/experiments/S5_3d/order_loss/code/ol.py 8b51a5fbf3a2f656f9982b9ebdba18dcebd59f3e5afc541b95d5bac7aca75b62
chk $D/experiments/S5_3d/order_loss/code/ol_report.py 852864f14747358a12cc81c835ce5f691405f5ea2eca57bf010919251f8f2592
chk $D/experiments/S5_3d/order_loss/code/test_ol.py 27d7026e865ccbd18ea08999406320d12f0963c82e59e5a6956a88e10a8100f2
chk $D/experiments/S5_3d/order_loss/code/ol_toy1d.py 639d360096806f229a19b7032b85dfdbe6b93ca9edb19231ea3f8a139de072d3
chk $D/experiments/S5_3d/faster_scheme/code/fs.py 567ce0ada8df79d3c7a4c67632027a747347b5bc82d751f3e2f48cd1e5f0c66f
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py c3c81516b981072a9e7840406ab44217c421ad9313b69326b371412e68e5f155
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
[ "$NG" -ge 20 ] || { echo "== STOP only $NG file gates"; exit 4; }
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
  echo "== DRY RUN: would launch 4 processes (h3 KHr_64 / TGVL_64 x stock / smooth; lead 48, window 96, dt/h 2,3,4,6,8,12) then the report"
  exit 0
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.22   # 4 GPU processes x 0.22 (145 reference states of 10 MB each)
mkdir -p "$OUT/log" "$OUT/json"
cd $D
PIDS=()
launch() { local name=$1 plat=$2; shift 2; echo "== launch $name ($plat): $*  $(date)"; if [ "$plat" = cpu ]; then set -- env JAX_PLATFORMS=cpu timeout 6600 $PY -B $CD/ol.py "$@"; else set -- timeout 6600 $PY -B $CD/ol.py "$@"; fi; "$@" --out "$OUT" > "$OUT/log/$name.log" 2>&1 & PIDS+=("$!:$name"); }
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
