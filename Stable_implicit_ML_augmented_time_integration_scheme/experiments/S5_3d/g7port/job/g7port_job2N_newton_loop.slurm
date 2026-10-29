#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --requeue                   # every stage resumes by itself and is re-gated at restart
#SBATCH --signal=B:USR1@900         # 15 min before the 24-h limit: the job requeues itself (g7port_stages_2N.sh trap)
#SBATCH -J g7port_job2N_newton
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4/log/%x.%j.log
#SBATCH --open-mode=append
# The 3-D g7 port, JOB 2N = the NEWTON half of Job 2 (spec experiments/S5_3d/spec/NN2_3d_inloop_highq_draw_spec.md v2 + v3,
# Sanaa 29 Oct): resume the out-of-loop Newton training from its per-epoch state (the exact Job 2 command) -> out-of-loop
# validation -> in-loop data with the in-loop draw flag of LOG.md section 36 -> in-loop training (warm stage, gate, fresh
# fallback, as Job 2) -> in-loop validation (g7port_stages_2N.sh).  Runs at the same time as Job 2P (Picard): it writes
# Newton names only.  REFUSES to start while Job 2 (g7port_job2_train, 27206406) or another Newton job is in the queue.
# PREPARED, NOT SUBMITTED.
#   cd <code tree>/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=<code tree> g7port_job2N_newton_loop.slurm
# Dry run (login node, no jax; every sha gate runs, exit 4 on a missing or changed file; the Job 2 guard is evaluated and a
# refusal is REPORTED, '(dry) guard WOULD REFUSE', exit 6 only with G7_GUARD_STRICT=1):  DRYRUN=1 bash g7port_job2N_newton_loop.slurm
set -u
JOB=2N
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=$MAIN/experiments/S5_3d/g7port/run_v4
POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve of the job (ml3d/g7/data.py also sets and asserts it)
echo "== g7port job $JOB  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
# the sha gates run IN THE DRY RUN TOO (L011)
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (g7port/job/g7port_stamp_2N.py)
chk $D/experiments/S5_3d/g7port/job/g7port_stages.sh f7ba35cdf7bb680d53fadd7e1312f2edad7d3d21a3f62120174f208b427c0259
chk $D/ml3d/g7/__init__.py ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842
chk $D/ml3d/g7/features.py 2d3c8ad0afecdcacafc244bc554630c63db4c9f844ea1cc78c68eae20fd67e60
chk $D/ml3d/g7/models.py 202cf44e6a8d71cb618cb64c80b589734e4138038add26b4df5cbaff289acd46
chk $D/ml3d/g7/data.py ff12b0afe39bd4fbf9c572e54d75d5fbe73013ba7ab5d7ce53f69cb4ac89373e
chk $D/ml3d/g7/train.py 56243601aa698e13d455530bb14bc13bf4a7f5854f3686b06308b9c7afe38006
chk $D/ml3d/g7/validate.py 57ad0d2d4d2b89a6bb1a3919f60d8dc76984f63f464d8cdc6ebb479ddb91ccbd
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
chk $D/experiments/S5_3d/g7port/job/g7port_stages_2N.sh e3ff3eb5b0f2e6b42a9923457d7019663b813275b301ae5df6786b0c0e90946e
#SHA-END
# The Job 2 guard (also in the dry run): Job 2 (27206406) runs the same Newton training on the same fit_state.pkl and
# model dir.  This job refuses to start (exit 6) while any job of this user named below is in the queue in ANY state
# (pending, running, suspended, completing, requeued), except this job itself (a requeue keeps its id).  Names:
#   g7port_job2_train   Job 2 (both variants; the supervisor cancels it first)
#   g7port_job2n_newton the earlier draft Newton job (g7port_job2n_newton.slurm): the same Newton outputs
#   g7port_job2N_newton this job: never two at once
# squeue missing or failing three times (20 s apart): refused (the guard cannot prove Job 2 is gone).  G7_SQUEUE and
# G7_GUARD_SLEEP: test hooks only.
SQ=${G7_SQUEUE:-squeue}
GUARD_NAMES="g7port_job2_train g7port_job2n_newton g7port_job2N_newton"
# a dry run REPORTS a refusal and goes on (so it can be run while Job 2 still runs: it prints every stage command);
# G7_GUARD_STRICT=1 makes the dry run refuse as the real job does.  The real job always refuses (exit 6).
guard_refuse() {
  if [ -n "$DRY" ] && [ -z "${G7_GUARD_STRICT:-}" ]; then echo "== (dry) guard WOULD REFUSE the real job (exit 6): $1"; return 1; fi
  echo "== STOP guard: $1"; exit 6
}
guard_job2() {
  local me=${SLURM_JOB_ID:-none} u=${USER:-$(id -un)} out="" ok="" i hits
  if ! command -v "$SQ" > /dev/null 2>&1; then
    [ -n "$DRY" ] && { echo "== (dry) guard: $SQ is not on this host; not evaluated (it runs at submission)"; return 0; }
    echo "== STOP guard: $SQ not found: cannot prove that Job 2 (g7port_job2_train) is gone"; exit 6
  fi
  for i in 1 2 3; do
    out=$("$SQ" -h -u "$u" -o '%A %j %T' 2>&1) && { ok=1; break; }
    echo "== guard: $SQ failed (try $i): $out"; [ "$i" = 3 ] || sleep "${G7_GUARD_SLEEP:-20}"
  done
  [ -n "$ok" ] || guard_refuse "$SQ failed 3 times: cannot prove that Job 2 (g7port_job2_train) is gone" || return 0
  hits=$(echo "$out" | awk -v me="$me" -v names="$GUARD_NAMES" 'BEGIN { n = split(names, a, " "); for (i = 1; i <= n; i++) w[a[i]] = 1 }
         NF >= 2 && ($2 in w) && $1 != me { print }')
  [ -z "$hits" ] || guard_refuse "a job that writes the Newton outputs is in the queue: $(echo $hits)" || return 0
  echo "== guard ok: no $GUARD_NAMES job in the queue but this one ($me)"
}
guard_job2
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  mkdir -p $OUT/log $POOL
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONDONTWRITEBYTECODE=1
cd $D
source $D/experiments/S5_3d/g7port/job/g7port_stages_2N.sh
