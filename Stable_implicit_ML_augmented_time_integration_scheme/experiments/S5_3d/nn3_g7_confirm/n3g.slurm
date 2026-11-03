#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue                   # every stage resumes by itself (finished cells / the gate record are skipped)
#SBATCH --signal=B:USR1@900         # 15 min before the limit the job requeues itself (n3g_stages.sh trap)
#SBATCH -J n3g3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn3_g7_confirm/run_n3g/log/%x.%j.log
#SBATCH --open-mode=append
# 3-D NN3 (learned error estimate) confirmation under the g7 rules (spec experiments/S5_3d/spec/NN3_3D_G7_CONFIRM_spec.md
# v1): retrain the learned-estimate net (warm start, under-estimate penalty, pre-registered gate on held-out cells), then
# plain Picard exact vs learned estimate on the 5 full-T cases and ladders of job 27564772 (one change: the estimate).
# Writes ONLY under $OUT.  READS: the full-campaign estimate records + parent net, job 27564772's prices / rows, the E31
# references (all read only).
# PREPARED; submitted only on Sanaa's word (after the in-loop data and the NN2 retrain):
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn3_g7_confirm/run_n3g/log
#   cd <code tree>/experiments/S5_3d/nn3_g7_confirm && sbatch --export=ALL,S5_CODE_ROOT=<code tree> n3g.slurm
# Dry run (login node, no jax init, no compute; every sha gate; the inputs; the import walk): DRYRUN=1 bash n3g.slurm
# Pins: python -B code/n3g_stamp.py (restamp) / --check.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=$MAIN/experiments/S5_3d/nn3_g7_confirm/run_n3g      # fixed: the #SBATCH -o log lives in $OUT/log (no override)
[ -z "${N3G_OUT:-}" ] || { echo "== STOP: N3G_OUT is not offered (the Slurm log path is fixed to $OUT/log)"; exit 4; }
OLDF=${N3G_OLDF:-$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d}
PARENT=$MAIN/experiments/S5_3d/full_campaign_four_test_cases/run_20261025/models/learned_estimate
PARENTSHA=178fdd3994e0d13dc6755512ac17e26a24f8f0f1723d4ca38dc6d15d31b3e370
REPEATS=${N3G_REPEATS:-2}
export N3G_FALLBACK=${N3G_FALLBACK:-halves}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
# the E31 runner chain is read from the MAIN tree (as every earlier 3-D job and the stored references; the hfa job's
# approved rule, 2 Nov): every module of it is sha-gated below (code/n3g_mainchain.sha256) and re-checked at runtime
# against the loaded files (n3g.provenance -> json/<campaign>/provenance/)
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export N3G_MAIN_ROOT=$MAIN
export N3G_MAINCHAIN=$D/experiments/S5_3d/nn3_g7_confirm/code/n3g_mainchain.sha256
export N3G_MAINALL=$D/experiments/S5_3d/nn3_g7_confirm/code/n3g_mainall.sha256
export N3G_MAINALL_STRICT=1          # a repository module loaded from outside the stamped tree and not listed: REFUSED
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at the g7 data lane's tolerance (as jobs 27564772 / hfa)
export S5_ENFORCE_ACFL=0             # runs beyond the acoustic CFL envelope are recorded, never refused (Sanaa 22 Oct)
unset JAX_PLATFORMS JAX_ENABLE_X64
echo "== n3g 3-D NN3 g7 confirmation (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== fallback $N3G_FALLBACK  repeats $REPEATS  parent $PARENT  reads: full-T $OLDF"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$N3G_FALLBACK" in halves|ramp) ;; *) echo "== STOP: N3G_FALLBACK $N3G_FALLBACK (halves | ramp)"; exit 4;; esac
case "$OUT" in "$OLDF"*|/orcd/pool/005/sanaamz/E31*|$MAIN/experiments/S5_3d/full_campaign_four_test_cases*) echo "== STOP: OUT $OUT lies inside a read-only input"; exit 4;; esac
MAXRESTART=${N3G_MAX_RESTARTS:-8}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$OUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (nn3_g7_confirm/code/n3g_stamp.py)
chk $D/experiments/S5_3d/nn3_g7_confirm/code/n3g.py 8d1bc8eef4c08943e5910a0e18ee1ff9d15f10c94f6b61adc9880cdfbd091c6f
chk $D/experiments/S5_3d/nn3_g7_confirm/code/n3g_stages.sh d1088cee1ccf2b5c83c1c4c6b552ba15f4a31cf21869ea541f154ab625bf4c61
chk $D/experiments/S5_3d/nn3_g7_confirm/code/n3g_estdata.sha256 f83d6e0816b121a10cde7dad56344d922b00a9ff6c86908be6c3ee4e0a494a13
chk $D/experiments/S5_3d/nn3_g7_confirm/code/n3g_mainchain.sha256 54d6cc1e43ec09f4daff1a9f650e453640e31192632bc99d9577a232f724693b
chk $D/experiments/S5_3d/nn3_g7_confirm/code/n3g_mainall.sha256 0b62649ba8a5a763b7af4ac44075075611c9c474587acf449582a50f6a0c9fd3
chk $D/experiments/S5_3d/nn3_g7_confirm/code/n3g_importwalk.py c51176573240bbbc194a2aa1107e809db845375cba839288704b51582accccfd
chk $D/experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d.py e8ec234992da748cac6ea9547edb3b5a66c80b4423128f0d997df31bd88e2345
chk $D/ml3d/g7/nn13_scheme.py 6c6073d8cfd5fb8aba7975e28f2f6adcac9f9756b783354a5542d9c5be0a4c00
chk $D/experiments/S5_3d/cost_like_1d/code/c3d.py 3365bb6db943dfa1698ba0ee9c0ebba947302f2a7467711faaf88b38f48196b1
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_report.py 35e01f5fffc3a4ac14c123a73af97163e2139c77f1d89b666066a18bde6f977f
chk $D/experiments/S5_3d/cost_like_1d/code/breakeven_core.py b9d5933e676a284fb639e75314123688c7ac6c71235ac1fa6ddf8ea14e361681
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_gaps.py 18b97fb82c9ae3e5edb6888b387dc54849318f59aa768c1caaed8a84c5e6175e
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_recost.py 3f701d7c68c87bd673e0a6f72109cc0da48956aa627352d52fd7f13fef6833d2
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/ml3d/nnprice.py 3d913543f6732031e60a40efe13475dbe08710821d2c29a1d7599bbb76caee72
chk $D/ml3d/models3d.py af00fa9ca2ac46609cdbef8decf5731e5a853b157a8d32533dc12167036cc046
chk $D/integrators/scheme/rhem3.py a37bcbd6b8b544a30deeed63995979ef0806e955617157016a95f722488c48b7
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/scheme/march3.py 3aee132d5ffa156c572f7de1e16f3fbf7f281afbb4f9d4b916c5b7cb45db1a97
chk $D/integrators/tools/ledger3d.py 0b618b8862084bcdb1ee228096dcbaca5d9877bdf6bf00a086645c836dd041b1
chk $D/integrators/tools/cost3d.py 34c7aff08d8c6513061c6c77219ec3c21a57962dbe1c5a3207d243588ede5707
chk $D/integrators/tools/prices3d.py 24018bf6689da3ca4ea078d14d0e3613e153b84dee463fb6f578d0fe5e165794
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/integrators/baseline/ark3.py 8f581a2c61d32abb3971fbd6e2368bfa279789208be76e1853253b9797000d53
chk $D/integrators/rhs/jaxfluids_heat.py d6b32bf8f6a2ea929354206d03cb6c8bcf8264cbedc3bfb93a018e7eb2714ea9
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/rhem2_E3.json f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
chk $D/ml3d/__init__.py 2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/ml3d/g7/__init__.py ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842
chk $D/ml3d/g7/models.py 202cf44e6a8d71cb618cb64c80b589734e4138038add26b4df5cbaff289acd46
chk $D/ml3d/g7/features.py 2d3c8ad0afecdcacafc244bc554630c63db4c9f844ea1cc78c68eae20fd67e60
chk $D/ml3d/g7/data.py ff12b0afe39bd4fbf9c572e54d75d5fbe73013ba7ab5d7ce53f69cb4ac89373e
chk $D/ml3d/g7/families.py 0f1cba785cd36dbca5340a12bc4aab6304f99fc479150d33fcbb87996688faab
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/experiments/S5_3d/code/ctx16.py ef102749106e36d62e8697deb2a224ab3dc9323ca22cb9a9f5461568607fbd71
chk $D/experiments/P3_physics_variety/shared_code/p3_cases.py 68e5b4f9b31e3c741cc3a2bde6638c2b8d4308a9287ac8c906004b2d542a87f6
chk $D/experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/case_KH_k2_64.json 073a0f0e96330ea7aa33eafd9a7199e714a431c116f3ab35a8f73183a9593c8d
chk $D/experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/numerical_setup.json bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70
chk $D/experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/case_TGV_k2_64.json 2d8cb3ffeeeb9686365078033cdd8e695967f425bfa3e24260986deb15746932
chk $D/experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/numerical_setup.json bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70
chk $D/experiments/P3_physics_variety/cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72/setup/case_SLABp_k2_64.json 218097fb9e3cf7c33f70a51e6f5b3a7fbaf74e1a05a079980aa7f5e673696b0f
chk $D/experiments/P3_physics_variety/cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72/setup/numerical_setup.json bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70
chk $D/experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/setup/case_10k0_64.json 56ff423626575bde27a5827533157500d404aa8b9ad3165fb215b1713da9a141
chk $D/experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/setup/numerical_setup.json aaae1b55463b101a7f6079094497bd537d495e74aea1d994faac958ed78c0e6e
#SHA-END
[ "$NG" -ge 40 ] || { echo "== STOP only $NG file gates (restamp: python -B code/n3g_stamp.py)"; exit 4; }
# the main-tree import chain: every gated module unchanged (STOP otherwise)
nmc=$(grep -c . "$N3G_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$N3G_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $N3G_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain: $nmc modules sha ok"
( cd "$MAIN" && sha256sum -c --quiet "$N3G_MAINALL" ) && echo "== main-tree code manifest: $(grep -c . $N3G_MAINALL) files sha ok" || { echo "== STOP a main-tree code file differs from $N3G_MAINALL"; exit 4; }
# the training records (pinned; n3g.py train re-checks every file) and the warm-start parent net
( cd "$MAIN/experiments" && sha256sum -c --quiet "$D/experiments/S5_3d/nn3_g7_confirm/code/n3g_estdata.sha256" ) || { echo "== STOP an estimate record differs from its pin"; exit 4; }
echo "== estimate records: $(grep -c . $D/experiments/S5_3d/nn3_g7_confirm/code/n3g_estdata.sha256) files sha ok"
chk "$PARENT/weights.pkl" $PARENTSHA
( cd "$D" && $PY -B $D/experiments/S5_3d/nn3_g7_confirm/code/n3g.py parentcheck --parent "$PARENT" ) || { echo "== STOP parent net $PARENT"; exit 4; }
# the read-only inputs of the arms / report: job 27564772's price tables and plain Picard rows
for c in KHr_64 TGVL_64 H1_64 Q1a_64 HOT_64; do
  ls "$OLDF"/prices/cost_breakeven_3d_like_1d/$c/N64/csv/prices3d_${c}_N64_*.csv >/dev/null 2>&1 || { echo "== STOP no 27564772 price table for $c"; exit 4; }
done
( cd "$D" && $PY -B $D/experiments/S5_3d/nn3_g7_confirm/code/n3g.py oldcheck --old-fullt "$OLDF" ) || { echo "== STOP a 27564772 plain Picard row is missing for a ladder rung"; exit 4; }
if [ -n "$DRY" ]; then   # the login-node import walk (no jax init): outside-tree modules the job could load, unlisted / changed
  ( cd "$D" && $PY -B $D/experiments/S5_3d/nn3_g7_confirm/code/n3g_importwalk.py ) && echo "== import walk PASS" || { echo "== STOP import walk: UNLISTED / CHANGED modules above (add them to n3g_mainall.sha256)"; exit 4; }
fi
if [ -z "$DRY" ]; then
  ( cd "$D" && $PY -B $D/experiments/S5_3d/nn3_g7_confirm/code/n3g.py gpucheck ) || { echo "== NO L40S visible to JAX (the L40S price table needs one): refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
cd $D
source $D/experiments/S5_3d/nn3_g7_confirm/code/n3g_stages.sh
exit $rc
