#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --requeue                   # every stage resumes by itself (finished items / records / tables are skipped)
#SBATCH --signal=B:USR1@900         # 15 min before the limit the job requeues itself (c3d_stages.sh trap)
#SBATCH -J c3d_reuse
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/cost_like_1d/run_reuse/log/%x.%j.log
#SBATCH --open-mode=append
# The 3-D cost study, REUSE plan (REUSE_PLAN.md; Sanaa approval 30 Oct): ONE packed GPU job -- (1) price tables: the
# existing step_profile tables of the six test cases copied and completed with the missing keys, one new table per val
# family point; (2) recost of EVERY existing record (S5 / nn12 / cam / wle / lp cells, the g7port records on the pool):
# counts x prices vs the recorded wall; (3) gap 1: the pinned g7 nets on the six test cases + plain g7 Picard on hot
# bump and slab; (4) gap 3: RK3 on the val family points; (5) gap 2: the per-step Newton measurement on the HIGH-q
# test-case cells; (6) recost + report with the gap runs.  ARK3 is not run.  Resumable; self-requeue.
# PREPARED; submitted by the launcher after the supervisor confirms:
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/cost_like_1d/run_reuse/log  (the -o dir)
#   cd <code tree>/experiments/S5_3d/cost_like_1d && sbatch --export=ALL,S5_CODE_ROOT=<code tree> c3d_reuse.slurm
# Optional env: C3D_PICARD_NET / C3D_NEWTON_NET (+ _SHA), C3D_STEPS (measured steps per gap-2 cell, default 2).
# Dry run (login node, no jax; every sha gate; prints the commands): DRYRUN=1 bash c3d_reuse.slurm
# Pins: python -B code/c3d_stamp.py (restamp) / --check.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${C3D_OUT:-$MAIN/experiments/S5_3d/cost_like_1d/run_reuse}
POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
PICNET=${C3D_PICARD_NET:-$POOL/models/n2_v3_3d_picard}
NEWNET=${C3D_NEWTON_NET:-$POOL/models/n2_v3_3d_newton}
if [ -z "${C3D_PICARD_NET:-}" ]; then PICSHA=${C3D_PICARD_SHA:-58901b3c98d69ac0}; else PICSHA=${C3D_PICARD_SHA:-}; fi
if [ -z "${C3D_NEWTON_NET:-}" ]; then NEWSHA=${C3D_NEWTON_SHA:-45d409bfb39f1c43}; else NEWSHA=${C3D_NEWTON_SHA:-}; fi
STEPS=${C3D_STEPS:-2}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at the g7 data lane's tolerance (ml3d/g7/data.py asserts it)
unset JAX_PLATFORMS
echo "== c3d reuse (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $POOL"
echo "== nets: picard $PICNET (sha ${PICSHA:-unpinned})  newton $NEWNET (sha ${NEWSHA:-unpinned})"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (cost_like_1d/code/c3d_stamp.py)
chk $D/experiments/S5_3d/cost_like_1d/code/c3d.py 7f779d86fa2bbeea4da9a5f06a62d58bc5b6cfcce329d3ac4708bbee6aedd61a
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_report.py 35e01f5fffc3a4ac14c123a73af97163e2139c77f1d89b666066a18bde6f977f
chk $D/experiments/S5_3d/cost_like_1d/code/breakeven_core.py b9d5933e676a284fb639e75314123688c7ac6c71235ac1fa6ddf8ea14e361681
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_stages.sh 9475087056a4b438e0130f91791a83aab30a9450ba43cc7025fd6e4c0d90451f
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_gaps.py 18b97fb82c9ae3e5edb6888b387dc54849318f59aa768c1caaed8a84c5e6175e
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_recost.py 3f701d7c68c87bd673e0a6f72109cc0da48956aa627352d52fd7f13fef6833d2
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_reuse_stages.sh c8beb376bcfcad8375133184ce702881227319e04d36957441c4e6f6ebf5ee2e
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_highq_stages.sh c96b1574100881e5fdcab8a664607488eed227fd5a7faf44a75bedefcb067638
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/ml3d/nnprice.py 3d913543f6732031e60a40efe13475dbe08710821d2c29a1d7599bbb76caee72
chk $D/ml3d/models3d.py 951992d0528227422dfcb263143b7ff6968109722febfd805896189a249aeec8
chk $D/integrators/scheme/rhem3.py f933a3016a84ddc65d0b51e2e8c280d22872bb22d68081812034e467325a9b13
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
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  for n in "$PICNET" "$NEWNET"; do [ -f "$n/weights.pkl" ] || { echo "== STOP net $n missing"; exit 4; }; done
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
cd $D
source $D/experiments/S5_3d/cost_like_1d/code/c3d_reuse_stages.sh
exit $rc
