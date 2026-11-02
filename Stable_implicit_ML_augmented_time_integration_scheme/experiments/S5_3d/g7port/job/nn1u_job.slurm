#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=200G                  # peak estimate ~130 GiB (in-loop training holds base + loop records of one arm in float64,
#                                   # ~115 GB, + JAX/runtime); data lanes ~110 GiB (Job 2N MaxRSS during its data loop)
#SBATCH --time=24:00:00             # the whole chain is ~30-70 GPU-h: it requeues itself past 24 h; every stage resumes
#SBATCH --requeue
#SBATCH --signal=B:USR1@900         # 15 min before the 24-h limit: the job requeues itself (nn1u_stages.sh trap)
#SBATCH -J nn1u_job
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4/log/%x.%j.log
#SBATCH --open-mode=append
# The 3-D NN1 that predicts the starting iterate u0 itself (Sanaa 30 Oct; plan experiments/S5_3d/spec/NN1_3d_u0_direct_PLAN.md
# sections 9-10): ONE packed job -- selection -> base-lane data -> feasibility -> 4 arms x 3 seeds out of loop -> winner ->
# in-loop data (N1_out in the loop) -> in-loop training -> online validation lane -> reports (nn1u_stages.sh).
# Switches (env): NN1_SELECT q_or_cfl (default) | q_and_cfl | q | cfl | all;  FIRST_STEP 1 (default) | 0;
#                 EXCLUDE_FAMILIES SLABp (default, Sanaa 30 Oct: the slab removed from the 3-D lane) | none | F1,F2;
#                 STOP_BEFORE_INLOOP 0 (default, Sanaa approved the in-loop part 30 Oct) | 1.
#   cd <code tree>/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=<code tree> nn1u_job.slurm
# Dry run (login node, no jax; runs every sha gate, exit 4 on a missing or changed file):  DRYRUN=1 bash nn1u_job.slurm
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${NN1U_OUT:-$MAIN/experiments/S5_3d/g7port/run_v4}
POOL=${NN1U_POOL:-/orcd/pool/005/sanaamz/S5_3d/g7port/v4}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve of the job (ml3d/g7/data.py also sets and asserts it)
echo "== nn1u job  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
# one nn1u job at a time (a second one would write the same records / models)
if [ -z "$DRY" ]; then
  OTHER=$(squeue -h -u "$USER" -n nn1u_job -o %i | grep -v "^${SLURM_JOB_ID:-none}$" | tr '\n' ' ')
  [ -z "$OTHER" ] || { echo "== STOP: another nn1u_job is in the queue ($OTHER)"; exit 6; }
fi
# the sha gates run IN THE DRY RUN TOO (L011)
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (g7port/job/nn1u_stamp.py)
chk $D/experiments/S5_3d/g7port/job/nn1u_stages.sh bba6ce05b9e28bafb6077d15db63825ca0feab6658d4a3d4f56b3ee645b0f29d
chk $D/ml3d/g7/__init__.py ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842
chk $D/ml3d/g7/features.py 2d3c8ad0afecdcacafc244bc554630c63db4c9f844ea1cc78c68eae20fd67e60
chk $D/ml3d/g7/models.py 202cf44e6a8d71cb618cb64c80b589734e4138038add26b4df5cbaff289acd46
chk $D/ml3d/g7/data.py ff12b0afe39bd4fbf9c572e54d75d5fbe73013ba7ab5d7ce53f69cb4ac89373e
chk $D/ml3d/g7/train.py 4b7da5a7b0f10af07681017157a26370bcce0fa7085eba896aa6e96217b8e4fd
chk $D/ml3d/g7/validate.py 385c36e8fadf19bbc3c9d14e42fb019fc337e19ea1e9ac000a9763a829343850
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
chk $D/ml3d/g7/families.py 0f1cba785cd36dbca5340a12bc4aab6304f99fc479150d33fcbb87996688faab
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
chk $D/ml3d/nn1u.py 191520d34c79fe41898607f1638eb3cd507bd08c48b3b17e2da44efcadca9f43
chk $D/ml3d/g7/nn1u_scheme.py d7053c967c7631bde84a95820d2ee80e5d7ecf6dc3a09d35dd8278efb86ebcf0
chk $D/ml3d/g7/nn1u_data.py 91f29d29055cf522427d028c39b49d24745f9db669c50094e1fc395925edc718
chk $D/ml3d/g7/nn1u_train.py 873039594ae1c8d78f1074e3d3743b9a74b36a6e28a61d8e230933a3a451985b
chk $D/ml3d/g7/nn1u_validate.py a5cbf1495e3347614b5d686d15ced6326a98a5256048cf0e462ef4d5c1440f1b
chk $D/ml3d/nn12.py 61e0246560cdb09bf70d80f9b85f80a6f5d704ed3daa3a9ffd682618e763b61f
chk $D/ml3d/models3d.py af00fa9ca2ac46609cdbef8decf5731e5a853b157a8d32533dc12167036cc046
chk $D/ml3d/g7/famfilter.py b76d3fa78f1d45f97ee60187ab596ab74d32b473060888a56e409b0010c2abd9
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
source $D/experiments/S5_3d/g7port/job/nn1u_stages.sh
