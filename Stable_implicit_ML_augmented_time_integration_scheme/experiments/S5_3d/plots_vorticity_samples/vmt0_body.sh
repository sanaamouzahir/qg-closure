#!/bin/bash
# vmt0_body.sh -- the vorticity movies from t = 0 (one job; called by vmt0.slurm (GPU) or vmt0_dry.slurm (CPU, DRYRUN=1)).
#   1. per case (Kelvin-Helmholtz KHr_64, Taylor-Green TGVL_64, weak heater Q1a_64): code/vortpre.py, SSP-RK3 with the long
#      run's solver on the outer grid dt = h_RK3/4 (each outer step in stability-limited sub-steps, 10 Nov) from the rebuilt analytic u(0) to the long run's window start t0; frames as the
#      long run (KH / TGV every 200 steps; heater every 12 steps); CFL logged at every frame; continuity record at t0.
#      Resumable (frames = checkpoints); DONE.json per case = done marker.
#   2. code/vortfull_movies.py (plot venv, no jax): one movie per case, pre-run frames then every long-run frame, the
#      approved layout / colour rule / fps, 4 stills.  markers/<case>.done = done marker.
# Exit: the worst task rc (0 all done; 2 refused; 3 guard fired; 4 gate / environment stop).
# Dry run (DRYRUN=1): gates, inputs, plan, the laptop tests on the real inputs, plot venv + ffmpeg, then STOP before
# the GPU check.
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
set -u
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:?S5_CODE_ROOT must name the deployed tree}
D=$CODE_ROOT
LRF=${VMT0_LRF:-/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf}
W=${VMT0_OUT:-/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109}
PRE=$W/pre_runs
CASES="${VMT0_CASES:-KHr_64 TGVL_64 Q1a_64}"   # VMT0_CASES (10 Nov): rerun a subset, e.g. "KHr_64"
echo "== code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))"
echo "== long runs $LRF (read only)  out $W"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$W" in *E31*|*long_rk3_flow*|*vorticity_movies_20261108*) echo "== STOP: the output lies inside a read-only input"; exit 4;; esac
MAXRESTART=${VMT0_MAX_RESTARTS:-8}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 4
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (vmt0_stamp.py)
chk $D/experiments/S5_3d/plots_vorticity_samples/code/ic_t0.py 4fb176db21e528af3a486452c2fd3e5a7f20d36735b0b5c1e885c4c4b1193d55
chk $D/experiments/S5_3d/plots_vorticity_samples/code/vortpre.py 5bc193a2d34cd577cb8059880006ee3405150166aa016e0600d8ae8f37814884
chk $D/experiments/S5_3d/plots_vorticity_samples/code/vortfull_movies.py cd3ed6272a565146712c8cf4667a860d7fb4ab4aee829f09389c140cc581b8b7
chk $D/experiments/S5_3d/plots_vorticity_samples/code/vorticity_movies.py 1465145911728faf437cf8639213ec40e80fed8fc2fca6761d4d6fe71c3d5bee
chk $D/experiments/S5_3d/plots_vorticity_samples/code/vorticity_samples.py eed418ff2a4a040de1d68c8b7f33c6512569f8f482c64331820478483965edf9
chk $D/experiments/S5_3d/plots_vorticity_samples/code/test_vortfull.py 396fd40737eaf152792f073db41e914fdb3e79631904f42bbe0750f7a5577dd5
chk $D/experiments/S5_3d/long_rk3_flow/code/lrf.py 9349cee1d6be39a2bbb3c265d668aa8dfdfcbe8a653564568e946e347628c445
chk $D/experiments/S5_3d/long_rk3_flow/code/lrf_ops.py 5dd31dd147c2d694432e3af5a2838f1f4742250e2fff933f47686712bb1687df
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
chk $D/experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/case_KH_k2_64.json 073a0f0e96330ea7aa33eafd9a7199e714a431c116f3ab35a8f73183a9593c8d
chk $D/experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/case_TGV_k2_64.json 2d8cb3ffeeeb9686365078033cdd8e695967f425bfa3e24260986deb15746932
chk $D/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3/runs/N64_t1.2/setup/case_Q1_64.json 8805cf83b0be91200873422eb8344e654b6e39ea78e254b65ef8e90ab5f57175
#SHA-END
[ "$NG" -ge 21 ] || { echo "== STOP only $NG file gates (restamp: python -B code/vmt0_stamp.py)"; exit 4; }
grep -q 'commit [0-9a-f]\{40\}' "$CODE_ROOT/DEPLOY_COMMIT.txt" 2>/dev/null || { echo "== STOP: $CODE_ROOT/DEPLOY_COMMIT.txt carries no 40-hex commit"; exit 4; }
HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
nmc=$(grep -c . "$HFA_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$HFA_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $HFA_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain (E31 runner, case setup): $nmc modules ok"
for c in $CASES; do
  for f in DONE.json meta.json scalars.jsonl frames/u_0000000.npy; do
    [ -f "$LRF/$c/$f" ] || { echo "== STOP: long run input $LRF/$c/$f missing"; exit 4; }
  done
  echo "== long run $c: $(ls $LRF/$c/frames | grep -c '^u_.*\.npy$') saved states, window start sha $(sha256sum $LRF/$c/frames/u_0000000.npy | cut -c1-16)"
done
P3=$MAIN/experiments/P3_physics_variety/cases
KH0=$P3/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/snapshots/cons_t0.000000.npy
TG0=$P3/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/snapshots/cons_t0.000000.npy
for f in $KH0 $TG0; do [ -f "$f" ] || { echo "== STOP: stored t = 0 snapshot $f missing"; exit 4; }; done
Q0=/orcd/pool/005/sanaamz/E4/states/Q1a_64/setup/orig_case_Q1_64.json   # the weak heater state's copy of its run JSON
QD=$D/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3/runs/N64_t1.2/setup/case_Q1_64.json
cmp -s "$Q0" "$QD" && echo "== weak heater: deployed case_Q1_64.json == the E31 state's orig_case_Q1_64.json (record)" || echo "== NOTE weak heater: deployed case_Q1_64.json differs from $Q0 (record only)"
echo "== pool free: $(df -h /orcd/pool/005/sanaamz | tail -1 | awk '{print $4}')  (this job writes ~24 GB of states)"
PY=$MAIN/env/bin/python                    # jax env (the runs)
PPY=$MAIN/env_plots/bin/python             # plotting venv (numpy, matplotlib, ffmpeg); never jax
export PATH=$MAIN/env_plots/bin:$PATH      # ffmpeg (env_plots/bin/ffmpeg, as the existing movie job)
command -v ffmpeg >/dev/null || { echo "== STOP: no ffmpeg on PATH"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT MPLBACKEND=Agg
unset JAX_PLATFORMS
C=$D/experiments/S5_3d/plots_vorticity_samples/code
mkdir -p "$PRE" "$W/logs"
if [ -n "$DRY" ]; then
  ( cd "$D" && $PY -B $C/vortpre.py plan ) || { echo "== STOP: plan failed"; exit 4; }
  ( cd "$D" && $PY -B -m py_compile $C/ic_t0.py $C/vortpre.py $C/vortfull_movies.py $C/test_vortfull.py ) && echo "== py_compile ok" || { echo "== STOP: py_compile"; exit 4; }
  # the IC builders read the DEPLOYED (gated) setup JSONs, as in the run (ic_t0.EXP default)
  ( cd "$C" && VFT_TMP=$W $PPY -B test_vortfull.py --stored-t0 $KH0 $TG0 --render ) || { echo "== STOP: tests"; exit 4; }
  $PPY -B -c "import sys, matplotlib; assert 'jax' not in sys.modules; print('== plot venv', sys.executable, 'matplotlib', matplotlib.__version__)" || exit 4
  echo "== ffmpeg $(command -v ffmpeg)"
  echo "== DRY RUN done: stops before the GPU check (no jax, no compute)"; exit 0
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO L40S visible to JAX: refusing to run"; exit 4; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
cd $D
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:?}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
worst=0
for c in $CASES; do
  echo "== STAGE pre-window run $c  $(date)"
  $PY -B $C/vortpre.py run --case "$c" --out "$PRE" --lrf "$LRF" & p=$!; wait $p; r=$?
  echo "== $c: rc $r (0 done, 2 refused, 3 guard fired)  $(date)"
  [ -f "$PRE/$c/continuity.json" ] && echo "== $c continuity: $(tr -d '\n ' < $PRE/$c/continuity.json | grep -o '"all":{[^}]*}' | head -1)"
  [ "$r" -gt "$worst" ] && worst=$r
done
NW=$(( ${SLURM_CPUS_PER_TASK:-16} - 1 ))
echo "== STAGE render ($NW workers)  $(date)"
( cd "$C" && $PPY -B vortfull_movies.py "$LRF" "$PRE" "$W" --workers $NW --cases "$(echo $CASES | tr " " ",")" ) & p=$!; wait $p; r=$?
echo "== render rc $r  $(date)"
[ "$r" -gt "$worst" ] && worst=$r
ls -la $W/final/*/ 2>/dev/null
du -sh "$PRE" "$W/frames" 2>/dev/null
echo "== END worst rc $worst  $(date)"
exit $worst
