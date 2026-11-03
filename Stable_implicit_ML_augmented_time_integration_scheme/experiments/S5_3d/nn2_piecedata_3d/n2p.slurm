#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=400G                  # the train stage holds arm A's pool (~2970 records) + ~900 new records x 35 channels at
#                                   # 64^3 in float32 (~140 GiB) plus the stacked train / val groups (~120 GiB): as 27703749
#SBATCH --time=24:00:00
#SBATCH --requeue                   # every stage resumes by itself (drawn runs, complete models, validations, items)
#SBATCH --signal=B:USR1@900         # 15 min before the limit the job requeues itself (n2p_stages.sh trap)
#SBATCH -J n2p
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_piecedata_3d/run_20261103/log/%x.%j.log
#SBATCH --open-mode=append
# NN2 piece data (halves) + arm P (+ arm B if 27703749 skipped it) + coverage, ONE job (spec experiments/S5_3d/spec/
# NN2_PIECE_DATA_ARMP_spec.md v1, 2 Nov).  In the loop (66884ca4 in the attempt AND in every piece, halves): the halves
# pieces of the retrain's points and rungs as records (polished roots for converged pieces, Newton roots for failed ones,
# a pre-registered Newton audit on the held-out runs) + coverage runs (KH low heat stiffness, KH CFL 0.98, TGV CFL 0.88 /
# 1.41); arm P = arm A's pool (27703749) + these records; arm B and B+P only if 27703749's gate skipped B; costing under
# the halves strategy on the 8 high-q cells; arm A / Anderson read from 27703749, the reference arms from part C.
# Launch ONLY after job 27703749 has ended (it provides arm A's pool, its gate, its costing): checked below.
# PREPARED; submitted by the launcher (the coder never submits):
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_piecedata_3d/run_20261103/log
#   cd <code tree>/experiments/S5_3d/nn2_piecedata_3d && sbatch --export=ALL,S5_CODE_ROOT=<code tree> n2p.slurm
# Dry run (login node, no jax init, no compute, no writes; every sha gate, the main chain, the inputs, the import walk):
#   cd <code tree>/experiments/S5_3d/nn2_piecedata_3d && S5_CODE_ROOT=<code tree> DRYRUN=1 bash n2p.slurm
# Pins: python -B code/n2p_stamp.py (restamp) / --check.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${N2P_OUT:-$MAIN/experiments/S5_3d/nn2_piecedata_3d/run_20261103}
HQ=$MAIN/experiments/S5_3d/cost_like_1d/run_highq          # job 27483236's output (read only)
PARTC=${N2P_PARTC:-$MAIN/experiments/S5_3d/ark3_comparator/run_ark3cmp}   # job 27632634's part C (read only)
RTJOB=${N2P_RT_JOB:-27703749}
RTOUT=${N2P_RT_OUT:-$MAIN/experiments/S5_3d/nn2_retrain_3d/run_20261101}  # job 27703749's output (read only)
RTHOUT=$RTOUT/cost_halves
POOLG=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
WARM=$POOLG/models/n2_v3_3d_picard_loop1_noslab
WARMSHA=66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab
OLDROOT=$POOLG/records                                     # read only (the existing pool)
RTROOT=/orcd/pool/005/sanaamz/S5_3d/n2rt/records           # read only (27703749's new records)
NEWROOT=/orcd/pool/005/sanaamz/S5_3d/n2p/records
MODELS=/orcd/pool/005/sanaamz/S5_3d/n2p/models
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at the g7 data lane's tolerance (ml3d/g7/data.py asserts it)
export PYTHONDONTWRITEBYTECODE=1
# provenance as the full-run job: the main-tree chain sha-gated below (code/n2p_mainchain.sha256, shas read on ORCD) and
# every loaded repository module recorded per stage (n2p.provenance -> $OUT/json/provenance/<stage>.json; a listed module
# with another sha256 = refused; code/n2p_mainall.sha256 = every .py of the main tree's code folders, ORCD shas)
export N2P_MAIN_ROOT=$MAIN N2P_PROV_OUT=$OUT/json/provenance
export N2P_MAINCHAIN=$D/experiments/S5_3d/nn2_piecedata_3d/code/n2p_mainchain.sha256
export N2P_MAINALL=$D/experiments/S5_3d/nn2_piecedata_3d/code/n2p_mainall.sha256
unset JAX_PLATFORMS
echo "== n2p (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$OUT" in "$RTOUT"*|"$PARTC"*|"$HQ"*) echo "== STOP: OUT $OUT lies inside a read-only input"; exit 4;; esac
MAXRESTART=${N2P_MAX_RESTARTS:-8}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$OUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (nn2_piecedata_3d/code/n2p_stamp.py)
chk $D/experiments/S5_3d/nn2_piecedata_3d/code/n2p_stages.sh 850f37e527ded816eb29b01887f3fbb28aba731ff84588ea5db5441fb771c75b
chk $D/experiments/S5_3d/nn2_piecedata_3d/code/n2p_importwalk.py ca325f6d430146820af61619708af346edd9bc1a7870e53c02181e975f5e6f86
chk $D/experiments/S5_3d/nn2_piecedata_3d/code/n2p_mainchain.sha256 d3a4d873532fb46e08cdd906dffbb5103bfee302bdd9208c16a413eb337e4d8a
chk $D/experiments/S5_3d/nn2_piecedata_3d/code/n2p_mainall.sha256 1b3170d9a0043fef0833e85fc6b0b850a26ec05ab1ca061f43cc2613d056893f
chk $D/ml3d/g7/n2p.py 3ec83ce864ec247380e921ea2dc0afb2419c8ca0575b908966976e86f9cb2cf8
chk $D/experiments/S5_3d/nn2_retrain_3d/code/n2rt_halves.py 0edf7ce1e61a627dd4d633366f956c2223128ac696320c415f53ce41392a728f
chk $D/experiments/S5_3d/ark3_comparator/code/a3c.py 79e44cb4eb36bb330d88c48ca51360b6f061ad7551e6c1214490fbfb9643ee65
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_metrics.py d6eaab7b7d1245c3bd62bef62104d977f07c39f15195b802e36b1aea32dd13e2
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_report.py 1aeb2dfad700514b08b314a108177bc955dbb5e8cbc093338bc1f0c489a470ae
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_hunits.py ff0bbb6841e55c270593d9323c9597506a20344f444d02bd125fde0a4710181a
chk $D/experiments/S5_3d/fallback_study/code/fbs.py 1507ab014c043aee5a1d6cd026db1f0da132f8a04d745a92ed8e5c1a7c0ad1e5
chk $D/integrators/scheme/__init__.py 76a60369d29485e9fe0f790a032800dbfa78ee4f9db99d4593e05d119bc49281
chk $D/integrators/rhs/__init__.py 39e1abccd7956409f9bd75818e8accd2079ac0bf17f6daf5dd26c8c82694ad08
chk $D/integrators/__init__.py e8d7e0179deb26bb30cc496ae24ead97f3eecef1596d8097d114379cd94570ad
chk $D/integrators/baseline/__init__.py 81f54a6364e2cc4a8051fb6991f3200ad5ffbf6efd1af4a541603ad8da310d9a
chk $D/ml3d/g7/n2rt.py 6e4fd54910d27b36d771873d7b7a2cc2b7341a9817ac8e091636f783de48e3a8
chk $D/ml3d/g7/data.py 79d0fe1116a613d619dd0c192c9fc3c4648c87a2456eb6108d8bc0345744bb9d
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
[ "$NG" -ge 59 ] || { echo "== STOP only $NG file gates (restamp: python -B code/n2p_stamp.py)"; exit 4; }
# the main-tree chain (read from $MAIN/experiments as every earlier S5 job): sha-gated before python starts
( cd "$MAIN" && sha256sum -c --quiet "$N2P_MAINCHAIN" ) || { echo "== STOP main-tree chain differs from n2p_mainchain.sha256"; exit 4; }
echo "== main-tree chain: $(grep -c . $N2P_MAINCHAIN) modules sha ok"
cd $D
$PY -B -m ml3d.g7.n2rt verify-warm --warm "$WARM" || { echo "== STOP warm start"; exit 4; }
# job 27703749 must have ENDED (it provides arm A's pool, its gate and its costing): never run beside it
if command -v squeue >/dev/null 2>&1; then
  st_=$(squeue -h -j "$RTJOB" -o %T 2>/dev/null)
  [ -z "$st_" ] || { echo "== STOP job $RTJOB is still $st_ (launch after it ends)"; [ -n "$DRY" ] || exit 4; }
fi
for f in "$RTOUT/train/pool.json" "$RTOUT/train/gate_after_A.json"; do
  [ -f "$f" ] || { echo "== STOP 27703749 output $f missing"; [ -n "$DRY" ] || exit 4; }
done
ls "$RTOUT"/status/train_*.ok >/dev/null 2>&1 || { echo "== STOP 27703749 train marker missing"; [ -n "$DRY" ] || exit 4; }
for x in rtA_halves_subnet anderson_halves; do              # 27703749's halves costing (reused, never re-run)
  n=$(ls "$RTHOUT/json/ark3_comparator_3d/halves/$x/items" 2>/dev/null | grep -v '\.failed\.json$' | grep -c 'json$')
  echo "== 27703749 halves arm $x: $n items"
  [ "$n" -ge 82 ] || { echo "== STOP 27703749 arm $x: $n items (82 expected)"; [ -n "$DRY" ] || exit 4; }
done
for x in "$OLDROOT/n2_v3_3d_base/train" "$OLDROOT/n2_v3_3d_picard_loop1/train" "$RTROOT/n2_v3_3d_base/trainx" \
         "$RTROOT/n2_v3_3d_picard_loop1/trainx" "$HQ/json/cost_breakeven_3d_like_1d/select" \
         "$HQ/json/cost_breakeven_3d_like_1d/picard_loop1/items" "$HQ/prices/cost_breakeven_3d_like_1d"; do
  [ -d "$x" ] || { echo "== STOP input $x missing"; exit 4; }
done
for x in plain_ramp plain_halves nn2_ramp nn2_halves_subnet; do       # part C's reference arms (reused, never re-run)
  n=$(ls "$PARTC/json/ark3_comparator_3d/halves/$x/items" 2>/dev/null | grep -v '\.failed\.json$' | grep -c 'json$')
  [ "$n" -ge 82 ] || { echo "== STOP part C arm $x: $n items under $PARTC (82 expected)"; exit 4; }
  echo "== part C arm $x: $n items (reused)"
done
$PY -B -m ml3d.g7.n2p plan || { echo "== STOP plan"; exit 4; }
if [ -n "$DRY" ]; then   # the login-node import walk (no jax init): outside-tree modules the job could load, unlisted / changed
  ( cd "$D" && $PY -B $D/experiments/S5_3d/nn2_piecedata_3d/code/n2p_importwalk.py ) > /tmp/n2p_walk_$$.txt 2>&1; wrc=$?
  grep '^==\|^UNLISTED\|^CHANGED\|^WALK-FAIL\|^RUNTIME-UNLISTED' /tmp/n2p_walk_$$.txt | head -40; rm -f /tmp/n2p_walk_$$.txt
  [ $wrc -eq 0 ] && echo "== import walk PASS" || echo "== import walk rc $wrc (UNLISTED / CHANGED above)"
fi
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  mkdir -p "$OUT/log" "$NEWROOT" "$MODELS"
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
source $D/experiments/S5_3d/nn2_piecedata_3d/code/n2p_stages.sh
exit $rc
