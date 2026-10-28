#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=192G
#SBATCH --time=06:00:00             # partition limit; records ~6 h on CPU (less on GPU), probe 4 x 70 min = 4 h 40 + setup
#SBATCH -J g7port_smoke_gpu
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_smoke/log/%x.%j.log
# GPU smoke of the 3-D g7 port: the SAME payload and MODE switch as g7port_smoke_cpu.slurm (kept unchanged), on one L40S.
# Sanaa 27 Oct: the two CPU smokes sat pending on mit_normal for hours; cancelled and resubmitted here on GPU.
# Partition mit_normal_gpu (not mit_preemptable as Job 1): both modes fit its 6-h limit and the smoke is not built to
# resume, so a preemption + requeue would restart it from zero; Job 1 needs 24 h and self-requeue, the smoke does not.
# Cores / memory / node exclusion / XLA env / GPU gate as Job 1 (g7port_job1_data.slurm).  No JAX_PLATFORMS=cpu.
# Two modes (MODE), submitted as two jobs:
#   MODE=records  the REAL data step of Job 1 on one validation point per family (hot bump, Kelvin-Helmholtz, slab,
#       Taylor-Green), rung r0, smoke caps G7_SMOKE (4 formula steps, every step stored, 3 drawn per run): see the CPU file
#   MODE=probe  q over time for the n_dt decision: the same four points, rung r2, the whole run from t = 0, pass scalars
#       only, each case stopped cleanly at a 70-min wall budget (4 cases in sequence)
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_smoke/log
#   cd <code tree>/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=<code tree>,MODE=records g7port_smoke_gpu.slurm
#   cd <code tree>/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=<code tree>,MODE=probe g7port_smoke_gpu.slurm
# Dry run (login node, no jax; runs every sha gate, exit 4 on a missing or changed file):  DRYRUN=1 MODE=records bash g7port_smoke_gpu.slurm
set -u
MODE=${MODE:-records}
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
unset JAX_PLATFORMS                  # --export=ALL must not carry a cpu pin from the login shell
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export S5_SOLVE_TOL=1e-12 S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT PYTHONDONTWRITEBYTECODE=1
case "$MODE" in
  records) R=r0; export G7_SMOKE='{"max_steps": 4, "per_run": 3}';;
  probe)   R=r2; export G7_SMOKE='{"probe": 1, "max_wall_s": 4200}';;
  *) echo "== MODE $MODE: records or probe"; exit 2;;
esac
export G7_WIRING="{\"splits\": {\"train\": {}, \"val\": {\"HOT_A4.8_s0.086_k0.001106\": [\"$R\"], \"KH_dU0.88_a0.032_k0.002143\": [\"$R\"], \"SLABp_Ts0.945_w0.056_k0.6752\": [\"$R\"], \"TGV_V00.305_k0.0286\": [\"$R\"]}}}"
ROOT=/orcd/pool/005/sanaamz/S5_3d/g7port/smoke_$MODE/records
OUT=$MAIN/experiments/S5_3d/g7port/run_smoke/$MODE
echo "== g7port GPU smoke ($MODE)  host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  code $D${DRY:+  DRY RUN}"
echo "== G7_SMOKE $G7_SMOKE"
echo "== G7_WIRING $G7_WIRING"
# the sha gates run IN THE DRY RUN TOO (27 Oct, L011: the check must be the real path -- the dry run used to skip them,
# so it printed rc=0 while the GPU smokes 27081039/40 stopped at the missing p3_cases.py)
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (g7port/job/g7_stamp.py)
chk $D/experiments/S5_3d/g7port/job/g7port_stages.sh fa41cd5897367bfe97b5b4827be590cc8c0387ee25033d3d673bbecc69799a93
chk $D/ml3d/g7/__init__.py ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842
chk $D/ml3d/g7/features.py 2d3c8ad0afecdcacafc244bc554630c63db4c9f844ea1cc78c68eae20fd67e60
chk $D/ml3d/g7/models.py 058ed12282e16fb7ad8c76878af06969953421b885bd778f6820d50ee8518260
chk $D/ml3d/g7/data.py a2637409a6cfb138d313ae5c26823f84e2a52f254767753836316b413ef5306a
chk $D/ml3d/g7/train.py 77b5e8ed3a20d7c62746733a836c9d8b2aad65690354bb2a84761e5573d32342
chk $D/ml3d/g7/validate.py d9faff5a15c3715a3b5a70eb017ae530cb654e39799fc7496fe42bff5d287692
chk $D/ml3d/g7/init_dil2t_c23_o5_d3_seed0.npz 78077e3cf04aade3281416692f3282824401f87685486bfc43add7e0cb58a7a4
chk $D/ml3d/__init__.py 2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/ml3d/toy3d.py 044f371c0574cd979adaddc8b8ee4e476437dab63c02156ff0c63212584acb4c
chk $D/integrators/scheme/rhem3.py 04dc7b0f2f5dc4b555a13d195c0e80e4e3223b00d97258062ab65dc1d5daed4f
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
chk $D/ml3d/g7/families.py 10f2189244b42f3d09813aa9f13a4552d7e82a7fcc238649b68dbd4245c4f7dc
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
#SHA-END
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@"; }
[ -n "$DRY" ] || mkdir -p $ROOT $OUT/json/runs $OUT/log
cd $D
rc=0
for c in $($PY -B -m ml3d.g7.data labels --split val --root $ROOT); do
  echo "== smoke $MODE $c  $(date)"
  run $PY -B -m ml3d.g7.data generate --split val --case $c --root $ROOT --data-rule g7 || { echo "== smoke $c FAILED"; rc=1; }
done
run $PY -B -m ml3d.g7.data report --split val --root $ROOT --out $OUT/json/report_val.json || rc=1
if [ "$MODE" = records ]; then
  run $PY -B -m ml3d.g7.data check --split val --root $ROOT --data-rule g7 --report $OUT/json/check_val.json || rc=1
  run $PY -B -m ml3d.g7.data fdcheck --split val --root $ROOT --data-rule g7 --out $OUT/json/fdcheck_val.json || rc=1
fi
if [ -z "$DRY" ]; then        # the small per-run files next to the log (the bulk stays in the pool)
  for f in $ROOT/n2_v3_3d_base/val/*/*/meta.json; do
    rd=$(dirname $f); tag=$(basename $(dirname $rd))_$(basename $rd)
    cp $f $OUT/json/runs/${tag}_meta.json
    for g in candidates.json.gz steps.json.gz; do [ -f $rd/$g ] && cp $rd/$g $OUT/json/runs/${tag}_$g; done
  done
fi
echo "== smoke $MODE rc=$rc  $(date)"
exit $rc
