#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue                   # preempted / requeued: runs resume from their last saved state, frames never redrawn
#SBATCH --signal=B:USR1@600         # 10 min before the limit the job requeues itself (trap below)
#SBATCH -J lrf_videos
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/long_rk3_flow/run_lrf/log/%x.%j.log
#SBATCH --open-mode=append
# LONG_RK3_FLOW videos (FLOW_PLOTS_VIDEOS spec v3, 5 Nov; Sanaa approved stage 2 for all 5 cases).  ONE job:
#   GPU:  long fine-step RK3 runs (lrf.py, dt = h_RK3/4, float64, deterministic XLA) of the weak heater (Q1a_64), the
#         strong heater (H1_64) and the hot conduction bump (HOT_64), each to its last stored E31 h/4 reference
#         (1011 / 1132 / 1241 saved states); KH and TGV already ran (job 27934483: DONE, not rerun).
#   CPU (in parallel, from the start): lrf_plots2.py --mode full renders, for every saved state of all 5 cases, the video
#         frames (omega_z on the z / x / y mid-planes; + T on the three mid-planes for the heat cases; the combined
#         3-D isosurface + mid-planes frame), fixed colour scale per sequence, sequential numbering; then the summary
#         figures.  A heat case is rendered as soon as its run has DONE.json (--wait; the stop file ends the wait).
# Writes: states under $OUT/<case>/ (pool), PNG under $VOUT/<plain case>/ (pool), log under $HOUT/log (home).
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/long_rk3_flow/run_lrf/log
#   cd <code tree>/experiments/S5_3d/long_rk3_flow && sbatch --export=ALL,S5_CODE_ROOT=<code tree> lrf_videos.slurm
# Dry run (login node: no jax, no compute): DRYRUN=1 S5_CODE_ROOT=<code tree> bash lrf_videos.slurm
# Pins: python -B code/lrf_stamp.py (restamps both .slurm) / --check.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${LRF_OUT:-/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf}
VOUT=${LRF_VOUT:-/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/videos}
HOUT=$MAIN/experiments/S5_3d/long_rk3_flow/run_lrf
PY=$MAIN/env/bin/python                    # jax env (the runs)
PPY=$MAIN/env_plots/bin/python             # plotting env (numpy, matplotlib, skimage)
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
unset JAX_PLATFORMS
echo "== long RK3 flow videos  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))"
echo "== out $OUT  videos $VOUT  home out $HOUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$OUT$VOUT" in *E31*|*halves_fullT_vs_ark3*) echo "== STOP: an output lies inside a read-only input"; exit 4;; esac
MAXRESTART=${LRF_MAX_RESTARTS:-8}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$VOUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$VOUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (long_rk3_flow/code/lrf_stamp.py)
chk $D/experiments/S5_3d/long_rk3_flow/code/lrf.py 9349cee1d6be39a2bbb3c265d668aa8dfdfcbe8a653564568e946e347628c445
chk $D/experiments/S5_3d/long_rk3_flow/code/lrf_ops.py 5dd31dd147c2d694432e3af5a2838f1f4742250e2fff933f47686712bb1687df
chk $D/experiments/S5_3d/long_rk3_flow/code/lrf_plots.py 2405630398e83a78ab21cb810dd49aba68714b0cda965dcd4fd9ca47b5161f88
chk $D/experiments/S5_3d/long_rk3_flow/code/lrf_plots2.py 2480a6f96aeba6aa64ee73fd575872876f6f3eab294e8059175ff683d1def846
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/integrators/rhs/jaxfluids_heat.py 39506d105a4c66e455fd592634b3bc699737a0f508a223af33e22bd0a7232209
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/ml3d/__init__.py 2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256 54d6cc1e43ec09f4daff1a9f650e453640e31192632bc99d9577a232f724693b
#SHA-END
[ "$NG" -ge 14 ] || { echo "== STOP only $NG file gates (restamp: python -B code/lrf_stamp.py)"; exit 4; }
grep -q 'commit [0-9a-f]\{40\}' "$CODE_ROOT/DEPLOY_COMMIT.txt" 2>/dev/null || { echo "== STOP: $CODE_ROOT/DEPLOY_COMMIT.txt carries no 40-hex commit"; exit 4; }
nmc=$(grep -c . "$HFA_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$HFA_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $HFA_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain (E31 runner, case setup): $nmc modules sha ok"
for c in KHr_64 TGVL_64; do
  [ -f "$OUT/$c/DONE.json" ] || { echo "== STOP: $OUT/$c/DONE.json missing (the KH / TGV runs of job 27934483)"; exit 4; }
  echo "== $c: DONE, $(ls $OUT/$c/frames | grep -c '^u_.*\.npy$') saved states"
done
for c in H1_64 Q1a_64 HOT_64; do
  d=/orcd/pool/005/sanaamz/E31/ref/$c
  n=$(ls "$d" 2>/dev/null | grep -c '^h4_[0-9]*\.npy$'); echo "== identity reference $d: $n h4 files (read only; recorded, not fatal)"
done
echo "== pool free: $(df -h /orcd/pool/005/sanaamz | tail -1 | awk '{print $4}')"
$PPY -c "import numpy, matplotlib, skimage; from skimage.measure import marching_cubes; print('== plot env ok: numpy', numpy.__version__, 'matplotlib', matplotlib.__version__, 'skimage', skimage.__version__)" || { echo "== STOP: plot env $PPY"; exit 4; }
if [ -n "$DRY" ]; then
  ( cd "$D" && $PY -B experiments/S5_3d/long_rk3_flow/code/lrf.py plan ) || { echo "== STOP: plan failed"; exit 4; }
  ( cd "$D" && $PPY -B -m py_compile experiments/S5_3d/long_rk3_flow/code/lrf.py experiments/S5_3d/long_rk3_flow/code/lrf_ops.py experiments/S5_3d/long_rk3_flow/code/lrf_plots2.py ) && echo "== py_compile ok" || { echo "== STOP: py_compile"; exit 4; }
  ( cd "$D" && $PPY -B -c "import sys; sys.path[:0] = ['experiments/S5_3d/long_rk3_flow/code', '.']; import lrf_plots2 as P; print('== lrf_plots2 imports; cases', sorted(P.CASES))" ) || { echo "== STOP: lrf_plots2 import"; exit 4; }
  echo "== DRY RUN done (no jax, no compute)"; exit 0
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export MPLBACKEND=Agg
mkdir -p "$OUT" "$VOUT" "$HOUT/log"
rm -f "$OUT/RUNS_FINISHED"
cd $D
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:?}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
echo "== STAGE render (background, CPU)  $(date)"
$PPY -B $D/experiments/S5_3d/long_rk3_flow/code/lrf_plots2.py --mode full --run "$OUT" --out "$VOUT" \
  --cases KHr_64 TGVL_64 Q1a_64 H1_64 HOT_64 --wait --stop-file "$OUT/RUNS_FINISHED" --workers 13 &
RPID=$!
LRF="$PY -B $D/experiments/S5_3d/long_rk3_flow/code/lrf.py"
rc=0
for c in Q1a_64 H1_64 HOT_64; do
  echo "== STAGE run $c  $(date)"
  $LRF run --case "$c" --out "$OUT" & p=$!; wait $p; r=$?
  echo "== $c: rc $r (0 done, 2 refused, 3 guard fired, 4 identity beyond roundoff)  $(date)"
  [ "$r" = 0 ] || rc=1
done
date > "$OUT/RUNS_FINISHED"
echo "== runs finished; waiting for the renderer  $(date)"
wait $RPID; r=$?
echo "== render: rc $r  $(date)"
[ "$r" = 0 ] || rc=1
for c in $(ls "$VOUT"); do [ -d "$VOUT/$c" ] && echo "== PNG $c: $(find "$VOUT/$c" -name '*.png' | wc -l)"; done
du -sh "$VOUT"
echo "== END rc $rc  $(date)"
exit $rc
