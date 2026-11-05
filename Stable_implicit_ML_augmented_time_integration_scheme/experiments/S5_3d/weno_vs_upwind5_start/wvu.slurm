#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -J wvu_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/weno_vs_upwind5_start/run_wvu1/log/%x.%j.log
#SBATCH --open-mode=append
# Start region, WENO5-Z f vs upwind-5 f from the same u0 (code/wvu.py docstring).  4 cases x 2 reconstructions = 8
# processes in parallel on the one L40S (RK3 at h_RK3, c = 0..100, states + f saved to scratch), then 8 cross
# processes (each f on the other trajectory), then the report (CPU).  Record only, nothing priced.
# Writes ONLY under $OUT (run_wvu1) and $SCR (scratch).  READS the E31 states / stored references, the main-tree E31 chain.
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/weno_vs_upwind5_start/run_wvu1/log
#   cd <code tree>/experiments/S5_3d/weno_vs_upwind5_start && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=<code tree> wvu.slurm
# Dry run (login node, no jax, no compute): DRYRUN=1 bash wvu.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${WVU_OUT:-$MAIN/experiments/S5_3d/weno_vs_upwind5_start/run_wvu1}
SCR=${WVU_SCR:-$HOME/orcd/scratch/wvu_run_wvu1}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$CODE_ROOT
unset JAX_PLATFORMS
echo "== WENO5-Z vs upwind-5 start job (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  scratch $SCR"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}${DRY:+  DRY RUN}"
case "$OUT$SCR" in */orcd/pool/*) echo "== STOP: OUT / SCR inside a read-only input"; exit 4;; esac
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN
chk $D/experiments/S5_3d/weno_vs_upwind5_start/code/wvu.py 21daeb001d0b4c6003ffbeaa77758b983e9a83f2f6d9eb133451496a7fa53828
chk $D/experiments/S5_3d/weno_vs_upwind5_start/code/test_wvu.py 6277712f49cce1bb7f929baddc63bf10bd06a7a5e4dd14753bd9031abae32169
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256 54d6cc1e43ec09f4daff1a9f650e453640e31192632bc99d9577a232f724693b
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256 0b62649ba8a5a763b7af4ac44075075611c9c474587acf449582a50f6a0c9fd3
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_importwalk.py b5eff4b57a96255d35434fd18f5804015c0afac0f668751b908542f7c70779a6
#SHA-END
[ "$NG" -ge 6 ] || { echo "== STOP only $NG file gates"; exit 4; }
grep -q 'commit [0-9a-f]\{40\}' "$CODE_ROOT/DEPLOY_COMMIT.txt" 2>/dev/null || { echo "== STOP: $CODE_ROOT/DEPLOY_COMMIT.txt carries no 40-hex commit"; exit 4; }
nmc=$(grep -c . "$HFA_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$HFA_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $HFA_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain: $nmc modules sha ok"
( cd "$MAIN" && grep -E 'E31_lock_scheme/code/K/k_comp.py|E6_scheme_ml_free/code/e6_(core|state|worker).py' "$HFA_MAINALL" | sha256sum -c --quiet ) || { echo "== STOP k_comp / e6 main-tree modules differ from $HFA_MAINALL"; exit 4; }
echo "== main-tree k_comp.py + e6_core / e6_state / e6_worker sha ok"
for c in KHr_64 TGV64; do
  n=$(ls /orcd/pool/005/sanaamz/E31/DS/ref/$c 2>/dev/null | grep -c '^h4_[0-9]*\.npy$'); echo "== stored reference $c: $n h4 files"
  [ "$n" -ge 400 ] || { echo "== STOP reference $c has $n files"; exit 4; }
done
for c in H1_64 Q1a_64; do
  [ -f /orcd/pool/005/sanaamz/E31/ref/$c/h4_000100.npy ] || { echo "== STOP reference $c has no c 100 file"; exit 4; }; echo "== stored reference $c: c 100 file present"
done
n=$(ls /orcd/pool/005/sanaamz/E31/DS/ref/KHr_64_wz 2>/dev/null | grep -c '^h4_[0-9]*\.npy$'); echo "== stored WENO5-Z reference KHr_64_wz: $n h4 files (consistency only)"
CD=$D/experiments/S5_3d/weno_vs_upwind5_start/code
mkdir -p "$SCR" 2>/dev/null; echo "== scratch: $(df -h "$SCR" 2>/dev/null | tail -1)  (needs ~17 GB: 4 cases x 2 x 101 x (u + f) x 10.5 MB)"
if [ -n "$DRY" ]; then
  ( cd "$D" && $PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_importwalk.py ); wrc=$?
  case $wrc in
    0) echo "== import walk PASS (no unlisted / changed outside-tree module)";;
    *) echo "== import walk rc $wrc: STOP"; exit 4;;
  esac
  ( cd "$D" && $PY -B -c "import sys; sys.path.insert(0, '$CD'); import wvu; assert 'jax' not in sys.modules, 'wvu import pulled in jax'; print('== wvu imports (no jax):', wvu.CASES, wvu.RECONS, wvu.NC, wvu.SUB)" ) || { echo "== STOP: wvu.py does not import"; exit 4; }
  ( cd "$D" && $PY -B $CD/test_wvu.py ) || { echo "== STOP: test_wvu failed"; exit 4; }
  echo "== DRY RUN: would launch 8 run processes (KHr_64 TGVL_64 H1_64 Q1a_64 x UPWIND5 WENO5Z), 8 cross processes, the report"
  exit 0
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.11   # 8 GPU processes x 0.11
mkdir -p "$OUT/log" "$OUT/json" "$SCR"
cd $D
stage() {
  local cmd=$1 PIDS=() r rc=0
  for c in KHr_64 TGVL_64 H1_64 Q1a_64; do for r in UPWIND5 WENO5Z; do
    echo "== launch $cmd $c $r  $(date)"
    timeout 1500 $PY -B $CD/wvu.py $cmd --case $c --recon $r --out "$OUT" --scratch "$SCR" > "$OUT/log/${cmd}_${c}_${r}.log" 2>&1 & PIDS+=("$!:${cmd}_${c}_${r}")
  done; done
  for x in "${PIDS[@]}"; do p=${x%%:*}; n=${x##*:}; wait "$p"; r=$?; echo "== $n finished rc $r  $(date)"; [ "$r" = 0 ] || rc=1; done
  return $rc
}
rc=0
stage run || rc=1
stage cross || rc=1
JAX_PLATFORMS=cpu $PY -B $CD/wvu.py report --out "$OUT" > "$OUT/log/report.log" 2>&1 || rc=1
tail -30 "$OUT/md/WVU.md" 2>/dev/null
rm -f "$SCR"/*/*/f_*.npy && echo "== scratch f arrays removed (states kept in $SCR: $(du -sh "$SCR" 2>/dev/null | cut -f1))"
echo "== WENO5-Z vs upwind-5 start job rc=$rc  $(date)"
exit $rc
