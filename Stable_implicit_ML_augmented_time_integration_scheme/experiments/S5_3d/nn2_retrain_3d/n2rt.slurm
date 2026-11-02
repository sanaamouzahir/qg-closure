#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=400G                  # the train stage holds the whole pool in float32 (old 2537 + new ~430 records x 35 channels
#                                   # at 64^3 ~ 110 GiB) plus the stacked train / val groups (~120 GiB): as job 27409097 (400G)
#SBATCH --time=24:00:00
#SBATCH --requeue                   # every stage resumes by itself (drawn runs, complete models, validations, items, done)
#SBATCH --signal=B:USR1@900         # 15 min before the limit the job requeues itself (n2rt_stages.sh trap)
#SBATCH -J n2rt
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_3d/run_20261101/log/%x.%j.log
#SBATCH --open-mode=append
# 3-D NN2 retrain where decisions happen, ONE job (spec experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1, 1 Nov): new KH / TGV
# records at two new CFL rungs per family, passes 0-20, out of the loop (plain Picard) and in the loop (Picard + 66884ca4);
# arms A (new data) then, if the pre-registered gate passes, B (+ new inputs) [and C (+ weighted loss): N2RT_ARMS=A,B,C];
# warm start 66884ca4 (sha verified, STOP on mismatch), step-0 equality asserted; a-priori validation per cell (EV, true
# rho_k); costing on the 8 high-q cells of job 27483236 incl. classical Anderson.
# Arm C is OFF by default: the estimate with C is ~24.5 GPU-h > 22 h (spec item 11: drop C first; LOG D9).
# 2 Nov (Sanaa: the 3-D strategy is NN2 + halves): the costing is under the HALVES strategy (each arm's net in the attempt
# and in every piece; the Anderson twin in both), part C's reference arms (job 27632634) reused; the accept rule vs
# plain_halves AND nn2_halves_subnet (66884ca4).  The data stage resumes: job 27590366's 15 out-of-loop runs are on disk
# (skipped, re-checked with the small-sample rule); the 15 in-loop runs are NOT on disk (N2RT_LOOP_DATA=on, the spec
# default, generates them; off = out-of-loop records only).  Switches: N2RT_PIECE_DATA (off; the halves pieces as
# records, new marches), N2RT_COST_RAMP (off; the 1 Nov ramp light arms).
# PREPARED; submitted by the launcher (the coder never submits):
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_3d/run_20261101/log
#   cd <code tree>/experiments/S5_3d/nn2_retrain_3d && sbatch --export=ALL,S5_CODE_ROOT=<code tree> n2rt.slurm
# Dry run (login node, no jax, no compute, no writes; every sha gate, the warm-start sha, the inputs; prints the commands):
#   cd <code tree>/experiments/S5_3d/nn2_retrain_3d && S5_CODE_ROOT=<code tree> DRYRUN=1 bash n2rt.slurm
# Pins: python -B code/n2rt_stamp.py (restamp) / --check.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${N2RT_OUT:-$MAIN/experiments/S5_3d/nn2_retrain_3d/run_20261101}
C3DOUT=$OUT/cost
HQ=$MAIN/experiments/S5_3d/cost_like_1d/run_highq          # job 27483236's output (read only: copied from)
PARTC=${N2RT_PARTC:-$MAIN/experiments/S5_3d/ark3_comparator/run_ark3cmp}   # job 27632634's part C (read only)
LOOPDATA=${N2RT_LOOP_DATA:-on}
COSTRAMP=${N2RT_COST_RAMP:-off}
export N2RT_PIECE_DATA=${N2RT_PIECE_DATA:-off}
POOLG=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
WARM=$POOLG/models/n2_v3_3d_picard_loop1_noslab
WARMSHA=66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab
OLDROOT=$POOLG/records                                     # read only (the existing pool)
NEWROOT=/orcd/pool/005/sanaamz/S5_3d/n2rt/records
MODELS=/orcd/pool/005/sanaamz/S5_3d/n2rt/models
ARMS=${N2RT_ARMS:-A,B}
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at the g7 data lane's tolerance (ml3d/g7/data.py asserts it)
export PYTHONDONTWRITEBYTECODE=1
unset JAX_PLATFORMS
echo "== n2rt (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  arms $ARMS${DRY:+  DRY RUN}"
echo "== switches: in-loop data $LOOPDATA, piece data $N2RT_PIECE_DATA, ramp costing $COSTRAMP; part C (reused) $PARTC"
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (nn2_retrain_3d/code/n2rt_stamp.py)
chk $D/experiments/S5_3d/nn2_retrain_3d/code/n2rt_stages.sh b1d6b4a413619ffc70a62bf785d5f75c6e3befcec029807981cc3c3f70cc0131
chk $D/experiments/S5_3d/nn2_retrain_3d/code/n2rt_halves.py a1cd39495eb853e5cfab441569da7dcc3673a016cf58b0b857de7fbbd653c081
chk $D/experiments/S5_3d/ark3_comparator/code/a3c.py 79e44cb4eb36bb330d88c48ca51360b6f061ad7551e6c1214490fbfb9643ee65
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_metrics.py d6eaab7b7d1245c3bd62bef62104d977f07c39f15195b802e36b1aea32dd13e2
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_report.py 1aeb2dfad700514b08b314a108177bc955dbb5e8cbc093338bc1f0c489a470ae
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_hunits.py ff0bbb6841e55c270593d9323c9597506a20344f444d02bd125fde0a4710181a
chk $D/experiments/S5_3d/fallback_study/code/fbs.py 1507ab014c043aee5a1d6cd026db1f0da132f8a04d745a92ed8e5c1a7c0ad1e5
chk $D/ml3d/g7/n2rt.py f046ab177769995b2e09c84654ac6cdfd1d4be1240d13b588dd1e1ff28bcdd51
chk $D/ml3d/g7/data.py 26d0a608f8457066bf378fca3a246ba385809e14f77041af08df314c76f84615
chk $D/ml3d/g7/train.py 4b7da5a7b0f10af07681017157a26370bcce0fa7085eba896aa6e96217b8e4fd
chk $D/ml3d/g7/features.py 4a37ce7a0f82b8cf97636a7d0e3ce8c321ce5ed534d86ce240ad49bc650fad43
chk $D/ml3d/g7/models.py c8d42d96961b96f0a37df5d95403f61e8184dd37e0b20e48b174b89205b45309
chk $D/ml3d/g7/families.py 11be530b575f51a91bfe16c499171e67259950ff1c401c65988626c8451072c7
chk $D/ml3d/g7/famfilter.py b76d3fa78f1d45f97ee60187ab596ab74d32b473060888a56e409b0010c2abd9
chk $D/ml3d/g7/__init__.py ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842
chk $D/ml3d/g7/init_dil2t_sep_c23_o5_seed0.npz 4528f34f02c3b93351c68b6987b534b68ff5708237a119b0254c9977e72bb48c
chk $D/ml3d/g7/init_dil2t_c23_o5_d3_seed0.npz 78077e3cf04aade3281416692f3282824401f87685486bfc43add7e0cb58a7a4
chk $D/ml3d/__init__.py 2e30c00be86ddc21b26cea37beec70a0e7a965c81348284c1b37fc265beade16
chk $D/ml3d/fields3d.py 371fd3b39c0e4d32f985948b384f19eabd5fe1b65dcd721bf5bb6881a4ff2404
chk $D/ml3d/features3d.py 7928c5c65be67dec233554be6fdbed033017a10a9d0f2fe93c7ab314f7d69765
chk $D/ml3d/nnprice.py 3d913543f6732031e60a40efe13475dbe08710821d2c29a1d7599bbb76caee72
chk $D/ml3d/models3d.py af00fa9ca2ac46609cdbef8decf5731e5a853b157a8d32533dc12167036cc046
chk $D/experiments/S5_3d/cost_like_1d/code/c3d.py a2b2545127bf4ce1a580f43ec57a2b5a1a1f34d4bef6df09e02e30c2d7f74de1
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_report.py 35e01f5fffc3a4ac14c123a73af97163e2139c77f1d89b666066a18bde6f977f
chk $D/experiments/S5_3d/cost_like_1d/code/breakeven_core.py b9d5933e676a284fb639e75314123688c7ac6c71235ac1fa6ddf8ea14e361681
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/integrators/scheme/rhem3.py 909cc9438f428b422b5367e764488f0c59d428190e43951824b3b45509c842b6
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
[ "$NG" -ge 51 ] || { echo "== STOP only $NG file gates (restamp: python -B code/n2rt_stamp.py)"; exit 4; }
case "$ARMS" in A|A,B|A,B,C|A,P|A,B,P|A,B,C,P) ;; *) echo "== STOP N2RT_ARMS=$ARMS (A, A,B, A,B,C [,P])"; exit 4 ;; esac
for v in "$LOOPDATA" "$N2RT_PIECE_DATA" "$COSTRAMP"; do
  case "$v" in on|off) ;; *) echo "== STOP a switch is '$v' (on or off)"; exit 4 ;; esac
done
case "$ARMS" in *P*) [ "$N2RT_PIECE_DATA" = on ] || { echo "== STOP arm P needs N2RT_PIECE_DATA=on"; exit 4; } ;; esac
cd $D
# spec item 1: the warm start's sha256, verified at job start (STOP on mismatch); no jax
$PY -B -m ml3d.g7.n2rt verify-warm --warm "$WARM" || { echo "== STOP warm start"; exit 4; }
# the inputs this job reads (read only)
for x in "$OLDROOT/n2_v3_3d_base/train" "$OLDROOT/n2_v3_3d_base/val" "$OLDROOT/n2_v3_3d_picard_loop1/train" \
         "$OLDROOT/n2_v3_3d_picard_loop1/val" "$HQ/json/cost_breakeven_3d_like_1d/select" \
         "$HQ/json/cost_breakeven_3d_like_1d/picard_loop1/items" "$HQ/json/cost_breakeven_3d_like_1d/picard_net/items" "$HQ/prices/cost_breakeven_3d_like_1d"; do
  [ -d "$x" ] || { echo "== STOP input $x missing"; exit 4; }
done
for c in KHr_64 TGVL_64; do                                # the seed price tables of the cost stage (review 7)
  f="$HQ/prices/cost_breakeven_3d_like_1d/$c/N64/csv/prices3d_${c}_N64_gpu_NVIDIA_L40S.csv"
  [ -f "$f" ] || { echo "== STOP seed price table $f missing"; exit 4; }
done
echo "== inputs: old pool, 27483236 items ($(ls $HQ/json/cost_breakeven_3d_like_1d/picard_loop1/items | grep -c 'json$') files), price tables: present"
for x in plain_ramp plain_halves nn2_ramp nn2_halves_subnet; do       # part C's reference arms (reused, never re-run)
  n=$(ls "$PARTC/json/ark3_comparator_3d/halves/$x/items" 2>/dev/null | grep -v '\.failed\.json$' | grep -c 'json$')
  [ "$n" -ge 82 ] || { echo "== STOP part C arm $x: $n items under $PARTC (82 expected: 8 cells x their steps)"; exit 4; }
  echo "== part C arm $x: $n items (reused)"
done
np_=$(ls "$PARTC/json/ark3_comparator_3d/perstep/items" 2>/dev/null | grep -c 'json$')
echo "== part B per-step ARK3 items under part C's root: $np_ (0 = the ARK3 / RK3 columns of the halves tables stay empty)"
$PY -B -m ml3d.g7.n2rt plan || { echo "== STOP plan"; exit 4; }
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  mkdir -p "$OUT/log" "$NEWROOT" "$MODELS"
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
source $D/experiments/S5_3d/nn2_retrain_3d/code/n2rt_stages.sh
exit $rc
