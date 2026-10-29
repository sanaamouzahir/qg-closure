#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=192G
#SBATCH --time=24:00:00             # estimate: design NN1_NN3_DESIGN.md section 3 (30-80 GPU-h): several 24-h segments, requeued
#SBATCH --requeue                   # every stage resumes by itself and is re-gated at restart
#SBATCH --signal=B:USR1@900         # 15 min before the 24-h limit: the job requeues itself (nn13_stages.sh trap)
#SBATCH -J nn13_job4_inloop
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4/log/%x.%j.log
#SBATCH --open-mode=append
# NN1 / NN3 under the g7 port (spec experiments/S5_3d/spec/NN1_NN3_3d_g7port_spec.md v1), JOB 4 = IN LOOP + JOINT: the in-loop data
# lanes: NN3 in the loop (est ml) -> N3loop stage; NN1 in the loop (pred nn1) -> N1loop stage; the JOINT lane (final NN2 + NN1_in +
# NN3_in) -> joint warm stages; a-priori validation after each (nn13_stages.sh).  Refuses to start before JOB 3 passed and Job 2's
# val_loop of N2_FINAL (default picard; --export=ALL,N2_FINAL=newton) passed.  PREPARED, NOT SUBMITTED.
#   cd <code tree>/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=<code tree> nn13_job4_inloop.slurm
# Dry run (login node, no jax; runs every sha gate, exit 4 on a missing or changed file):  DRYRUN=1 bash nn13_job4_inloop.slurm
set -u
JOB=4
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${NN13_OUT:-$MAIN/experiments/S5_3d/g7port/run_v4}
POOL=${NN13_POOL:-/orcd/pool/005/sanaamz/S5_3d/g7port/v4}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve of the job (ml3d/g7/data.py also sets and asserts it)
echo "== nn13 job $JOB  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
# the sha gates run IN THE DRY RUN TOO (L011)
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (g7port/job/nn13_stamp.py)
chk $D/experiments/S5_3d/g7port/job/nn13_stages.sh 78a4d0a1e5aaa37dbf6e11d758e95ccc2fee69c5fff4eaf40d02862a61875522
chk $D/ml3d/g7/__init__.py ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842
chk $D/ml3d/g7/features.py 2d3c8ad0afecdcacafc244bc554630c63db4c9f844ea1cc78c68eae20fd67e60
chk $D/ml3d/g7/models.py 202cf44e6a8d71cb618cb64c80b589734e4138038add26b4df5cbaff289acd46
chk $D/ml3d/g7/data.py 8c22b9874739d95a3d28347bcb552d5af388985d2539bdcc63f9c582372a08a2
chk $D/ml3d/g7/train.py 56243601aa698e13d455530bb14bc13bf4a7f5854f3686b06308b9c7afe38006
chk $D/ml3d/g7/validate.py e4bd2bea221721cd0dd54c9eeba362f9ad23b9bb643f8f864eb4646563b0e7bb
chk $D/ml3d/g7/init_dil2t_c23_o5_d3_seed0.npz 78077e3cf04aade3281416692f3282824401f87685486bfc43add7e0cb58a7a4
chk $D/ml3d/__init__.py 2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/ml3d/toy3d.py 044f371c0574cd979adaddc8b8ee4e476437dab63c02156ff0c63212584acb4c
chk $D/integrators/scheme/rhem3.py f933a3016a84ddc65d0b51e2e8c280d22872bb22d68081812034e467325a9b13
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/scheme/march3.py 3aee132d5ffa156c572f7de1e16f3fbf7f281afbb4f9d4b916c5b7cb45db1a97
chk $D/integrators/tools/ledger3d.py 0b618b8862084bcdb1ee228096dcbaca5d9877bdf6bf00a086645c836dd041b1
chk $D/integrators/rhs/jaxfluids_heat.py d6b32bf8f6a2ea929354206d03cb6c8bcf8264cbedc3bfb93a018e7eb2714ea9
chk $D/integrators/weights/rhem3_Q23.json be7f263fcfa4f3db6f75e35e46fdfba2eeea7a23901529178f0fa1f8b02c1596
chk $D/integrators/weights/rhem2_E3.json f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b
chk $D/integrators/weights/SHA256.txt 8ebc6b263546db548ea85e305cf20e2e2c7ba1ea1959c8b207c962885a41865a
chk $D/experiments/S5_3d/code/s5_run.py 0db32318ea1d1fd269ccd0c9279a81b4da8bf2e6243644074e077ffb6472ef6a
chk $D/experiments/S5_3d/code/e31ctx.py 90cd9d3d9e042007a81f84e7e798eb53730f07c380e75ad192389bda00195d8c
chk $D/experiments/S5_3d/code/kcache.py b8004f8d1ce3e3ab68730d7fdb1cb4b1d892a28fffa8ebf0a03e896b4c3ad73e
chk $D/ml3d/g7/families.py 87c312303ae2c4e00a97fe179f7bf984bfcb90fb069b490024bdfaeca8d3ff4e
chk $D/ml3d/g7/init_dil2t_sep_c23_o5_seed0.npz 4528f34f02c3b93351c68b6987b534b68ff5708237a119b0254c9977e72bb48c
chk $D/experiments/S5_3d/code/ctx16.py ef102749106e36d62e8697deb2a224ab3dc9323ca22cb9a9f5461568607fbd71
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/experiments/P3_physics_variety/shared_code/p3_cases.py 68e5b4f9b31e3c741cc3a2bde6638c2b8d4308a9287ac8c906004b2d542a87f6
chk $D/experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/case_KH_k2_64.json 073a0f0e96330ea7aa33eafd9a7199e714a431c116f3ab35a8f73183a9593c8d
chk $D/experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/numerical_setup.json bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70
chk $D/experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/case_TGV_k2_64.json 2d8cb3ffeeeb9686365078033cdd8e695967f425bfa3e24260986deb15746932
chk $D/experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/numerical_setup.json bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70
chk $D/experiments/P3_physics_variety/cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72/setup/case_SLABp_k2_64.json 218097fb9e3cf7c33f70a51e6f5b3a7fbaf74e1a05a079980aa7f5e673696b0f
chk $D/experiments/P3_physics_variety/cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72/setup/numerical_setup.json bc774983d4dc30d8ccf47d7af1bb131df5bfad4898021b4b32868771e8ea8a70
chk $D/experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/setup/case_10k0_64.json 56ff423626575bde27a5827533157500d404aa8b9ad3165fb215b1713da9a141
chk $D/experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/setup/numerical_setup.json aaae1b55463b101a7f6079094497bd537d495e74aea1d994faac958ed78c0e6e
chk $D/ml3d/g7/nn13_scheme.py 6c6073d8cfd5fb8aba7975e28f2f6adcac9f9756b783354a5542d9c5be0a4c00
chk $D/ml3d/g7/nn13_data.py 70127728695a26559e526840fa1ec77cd415e5f325e326be51a95b5c85213af0
chk $D/ml3d/g7/nn13_train.py 2b05cdf2265d5db774809a53fb057cfe6bc5f4085f4175ea74497c25f1ed4906
chk $D/ml3d/g7/nn13_validate.py 31c1defa11a03d83903e0d91639625978704a1920dd1655f63b9d0eb9b957836
chk $D/ml3d/g7/init_n3_mlp9_seed0.npz 2d05e8e0a00003e96d25bb2abf24780cac92c2c8e0ebe3a145b5c8c80d651cb8
chk $D/ml3d/nn12.py 61e0246560cdb09bf70d80f9b85f80a6f5d704ed3daa3a9ffd682618e763b61f
chk $D/ml3d/nn12_train.py 716f04ee2a6a5745e5bfe3108b6e8c76cd84f739ee8f867423373e465e61c15a
chk $D/ml3d/models3d.py 951992d0528227422dfcb263143b7ff6968109722febfd805896189a249aeec8
chk $D/ml3d/fit3d.py 9a02b3cb6e6a5c84786d3f89725822e6928b81cd425ff02afc2db2f8aef86f40
#SHA-END
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  mkdir -p $OUT/log $POOL
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
cd $D
source $D/experiments/S5_3d/g7port/job/nn13_stages.sh
