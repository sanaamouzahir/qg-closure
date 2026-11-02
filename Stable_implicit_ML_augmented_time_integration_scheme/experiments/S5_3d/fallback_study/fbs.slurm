#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --requeue                   # every stage resumes by itself (finished cells / items are skipped)
#SBATCH --signal=B:USR1@900         # 15 min before the limit the job requeues itself (fbs_stages.sh trap)
#SBATCH -J fbs3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fallback_study/run_fb/log/%x.%j.log
#SBATCH --open-mode=append
# 3-D fallback study, ONE job (spec experiments/S5_3d/spec/FALLBACK_STUDY_3D_spec.md v1, 1 Nov 2026): on the 3 slow-sub-step
# cells (KH 64^3 dt 1.180e-2 and 1.534e-2, TGV 64^3 dt 2.040e-2) + the control KH dt 9.586e-3, every formula step of job
# 27483236's recorded run replayed as paid by plain Picard, Picard + NN2, and Picard + NN2 with the net also in the sub-step
# fallback (switch A); errors vs the same reference; report + plots (Newton / RK3 read from 27483236's items).
# Question B is closed without a GPU (LOG.md section 1): not built.  Resumable; self-requeue.
# PREPARED; submitted only by the launcher via the orders-file queue:
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fallback_study/run_fb/log  (the -o dir)
#   cd <code tree>/experiments/S5_3d/fallback_study && sbatch --export=ALL,S5_CODE_ROOT=<code tree> fbs.slurm
# Dry run (login node, no jax, no compute; every sha gate; the net's sha; job 27483236's inputs): DRYRUN=1 bash fbs.slurm
# Pins: python -B code/fbs_stamp.py (restamp) / --check.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${FBS_OUT:-$MAIN/experiments/S5_3d/fallback_study/run_fb}
OLD=${FBS_OLD:-$MAIN/experiments/S5_3d/cost_like_1d/run_highq}
POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
NET=$POOL/models/n2_v3_3d_picard_loop1_noslab
NETSHA=66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at the g7 data lane's tolerance (as job 27483236)
unset JAX_PLATFORMS
echo "== fbs 3-D fallback study (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== net $NET  old (job 27483236) $OLD"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (fallback_study/code/fbs_stamp.py)
chk $D/experiments/S5_3d/cost_like_1d/code/c3d.py 4c8192f03e4aaea98adade60bc968754b563467beeb416c0a3b7c3b52f061719
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_report.py 35e01f5fffc3a4ac14c123a73af97163e2139c77f1d89b666066a18bde6f977f
chk $D/experiments/S5_3d/cost_like_1d/code/breakeven_core.py b9d5933e676a284fb639e75314123688c7ac6c71235ac1fa6ddf8ea14e361681
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/ml3d/nnprice.py 3d913543f6732031e60a40efe13475dbe08710821d2c29a1d7599bbb76caee72
chk $D/ml3d/models3d.py 951992d0528227422dfcb263143b7ff6968109722febfd805896189a249aeec8
chk $D/integrators/scheme/rhem3.py cef62ba20375631e8c1f91de990534f1d1bd9567ebcbf5d66892f358f6ecbe32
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
chk $D/experiments/S5_3d/fallback_study/code/fbs.py 1507ab014c043aee5a1d6cd026db1f0da132f8a04d745a92ed8e5c1a7c0ad1e5
chk $D/experiments/S5_3d/fallback_study/code/fbs_report.py f2514b5cd2aa6ac2d0155453e58eb5964bb8ff2f10de7ace5b7d222757322b4a
chk $D/experiments/S5_3d/fallback_study/code/fbs_stages.sh 3aad5c78f016c3ea078936713ceac5428a3ace93ffd298c397b7cfba39052838
#SHA-END
[ "$NG" -ge 42 ] || { echo "== STOP only $NG file gates (restamp: python -B code/fbs_stamp.py)"; exit 4; }
# the net: the weights' sha256 verified at job start (spec 1A: STOP on mismatch); fbs.py run checks the full sha again
chk $NET/weights.pkl $NETSHA
python3 -c "import json, sys; m = json.load(open(sys.argv[1] + '/manifest.json')); ok = m.get('complete') is True and m.get('variant') == 'picard' and m.get('weights_sha256', sys.argv[2]) == sys.argv[2]; print('== manifest %s: name %s, variant %s, complete %s, %s MACs/pt -> %s' % (sys.argv[1], m.get('name'), m.get('variant'), m.get('complete'), m.get('macs_per_point'), 'ok' if ok else 'STOP')); sys.exit(0 if ok else 1)" "$NET" "$NETSHA" || { echo "== STOP net manifest $NET"; exit 4; }
# job 27483236's inputs (read only): the done records and items of arm picard_loop1, its price tables (L40S)
for c in KHr_64__30 KHr_64__40 TGVL_64__50 KHr_64__25; do
  [ -f "$OLD/json/cost_breakeven_3d_like_1d/picard_loop1/done/hq__$c.json" ] || { echo "== STOP no 27483236 done record for $c"; exit 4; }
  n=$(ls "$OLD/json/cost_breakeven_3d_like_1d/picard_loop1/items/" | grep -c "^hq__${c}__step[0-9]*\.json$")
  echo "== 27483236 $c: $n items"
done
for c in KHr_64 TGVL_64; do
  ls "$OLD"/prices/cost_breakeven_3d_like_1d/$c/N64/csv/prices3d_${c}_N64_*.csv >/dev/null 2>&1 || { echo "== STOP no 27483236 price table for $c"; exit 4; }
done
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO L40S visible to JAX (pairing with 27483236 and its L40S prices need one): refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
cd $D
source $D/experiments/S5_3d/fallback_study/code/fbs_stages.sh
exit $rc
