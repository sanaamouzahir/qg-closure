#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --requeue                   # every part resumes by itself (finished rows / items / march records are skipped)
#SBATCH --signal=B:USR1@900         # 15 min before the limit the job requeues itself (a3c_stages.sh trap)
#SBATCH -J a3c3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/ark3_comparator/run_ark3cmp/log/%x.%j.log
#SBATCH --open-mode=append
# 3-D ARK3 (IMEX RK3, heat Jacobian implicit) as the cost comparator, ONE job (spec
# experiments/S5_3d/spec/ARK3_COMPARATOR_3D_spec.md v2, 1 Nov 2026): (A) full-T ARK3 ladders on the 5 full-T cases with job
# 27564772's starts / T / references + the RK3 probe on the heaters / hot bump; (B) per-step ARK3 on the 8 high-q cells from
# job 27483236's recorded states; (C) the halves fallback schedule (Sanaa, 1 Nov) in six arms on the same steps; report.
# Writes ONLY under $OUT; READS job 27564772 (run_fullT3d), job 27483236 (run_highq), the fallback study (run_fb, finished
# cells only).  Resumable; self-requeue.
# PREPARED; submitted only by the launcher via the orders-file queue:
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/ark3_comparator/run_ark3cmp/log
#   cd <code tree>/experiments/S5_3d/ark3_comparator && sbatch --export=ALL,S5_CODE_ROOT=<code tree> a3c.slurm
# Dry run (login node, no jax, no compute; every sha gate; the net; the read-only inputs): DRYRUN=1 bash a3c.slurm
# Pins: python -B code/a3c_stamp.py (restamp) / --check.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${A3C_OUT:-$MAIN/experiments/S5_3d/ark3_comparator/run_ark3cmp}
OLDF=${A3C_OLDF:-$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d}
OLDH=${A3C_OLDH:-$MAIN/experiments/S5_3d/cost_like_1d/run_highq}
FB=${A3C_FB:-$MAIN/experiments/S5_3d/fallback_study/run_fb}
COND=${A3C_COND:-$MAIN/experiments/S5_3d/conduction_sweep/run_20261101}
POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
NET=$POOL/models/n2_v3_3d_picard_loop1_noslab
NETSHA=66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every shifted solve at the g7 data lane's tolerance (as jobs 27564772 / 27483236)
unset JAX_PLATFORMS
echo "== a3c 3-D ARK3 comparator (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== reads: full-T $OLDF  high-q $OLDH  fallback study $FB  conduction sweep $COND  net $NET"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$OUT" in "$OLDF"*|"$OLDH"*|"$FB"*|"$COND"*) echo "== STOP: OUT $OUT lies inside a read-only input"; exit 4;; esac
MAXRESTART=${A3C_MAX_RESTARTS:-3}    # requeue cap: no endless requeue loop (every finished item is kept anyway)
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$OUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART (status file $OUT/STOPPED_RESTART_CAP.txt)"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (ark3_comparator/code/a3c_stamp.py)
chk $D/experiments/S5_3d/ark3_comparator/code/a3c.py e1bb92da93bfd3860f72b138f02bb179f030b96354dcbc6dbdbcec6e7ac99a3c
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_report.py 895e794c0efdc9b8e3af2c92dcf5934c6b00ab9a366d1b82799efc3f934cdee9
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_stages.sh 813ca20f4e53ad06853910477eee1654ad8ca410b03b359d187cf640cc0731e6
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_metrics.py d6eaab7b7d1245c3bd62bef62104d977f07c39f15195b802e36b1aea32dd13e2
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_hunits.py ff0bbb6841e55c270593d9323c9597506a20344f444d02bd125fde0a4710181a
chk $D/experiments/S5_3d/conduction_sweep/code/cond3d.py 44b7e6353910bb0efdfff879bbc0191eb12f41491f85b0d816f069e269cbb248
chk $D/experiments/S5_3d/conduction_sweep/code/cond3d_report.py d4b37f7de29c243892fa85f19a7e4c2d1cf9d74178d5c711dd49ce3bff37f2cc
chk $D/experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d.py e8ec234992da748cac6ea9547edb3b5a66c80b4423128f0d997df31bd88e2345
chk $D/experiments/S5_3d/fallback_study/code/fbs.py 1507ab014c043aee5a1d6cd026db1f0da132f8a04d745a92ed8e5c1a7c0ad1e5
chk $D/experiments/S5_3d/cost_like_1d/code/c3d.py 3365bb6db943dfa1698ba0ee9c0ebba947302f2a7467711faaf88b38f48196b1
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_report.py 35e01f5fffc3a4ac14c123a73af97163e2139c77f1d89b666066a18bde6f977f
chk $D/experiments/S5_3d/cost_like_1d/code/breakeven_core.py b9d5933e676a284fb639e75314123688c7ac6c71235ac1fa6ddf8ea14e361681
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_gaps.py 18b97fb82c9ae3e5edb6888b387dc54849318f59aa768c1caaed8a84c5e6175e
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_recost.py 3f701d7c68c87bd673e0a6f72109cc0da48956aa627352d52fd7f13fef6833d2
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/ml3d/nnprice.py 3d913543f6732031e60a40efe13475dbe08710821d2c29a1d7599bbb76caee72
chk $D/ml3d/models3d.py af00fa9ca2ac46609cdbef8decf5731e5a853b157a8d32533dc12167036cc046
chk $D/integrators/scheme/rhem3.py 5a58d1d2e36affc6f066b168bf9fc5f6bd4df3d3ea9eabe6a9006918cafe3e5f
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
[ "$NG" -ge 45 ] || { echo "== STOP only $NG file gates (restamp: python -B code/a3c_stamp.py)"; exit 4; }
# the net: the weights' sha256 (STOP on mismatch); a3c perstep / halves check the full sha again
chk "$NET/weights.pkl" $NETSHA
python3 -c "import json, sys; m = json.load(open(sys.argv[1] + '/manifest.json')); ok = m.get('complete') is True and m.get('variant') == 'picard'; print('== manifest %s: name %s, variant %s, complete %s -> %s' % (sys.argv[1], m.get('name'), m.get('variant'), m.get('complete'), 'ok' if ok else 'STOP')); sys.exit(0 if ok else 1)" "$NET" || { echo "== STOP net manifest $NET"; exit 4; }
# the read-only inputs: job 27564772's rows + price tables, job 27483236's done records + items + price tables
for c in KHr_64 TGVL_64 H1_64 Q1a_64 HOT_64; do
  n=$(ls "$OLDF/json/cells/plain_picard/" "$OLDF/json/cells/picard_inloop_nn2/" 2>/dev/null | grep -c "^${c}_M.*[0-9]\.json$")
  [ "$n" -ge 2 ] || { echo "== STOP job 27564772 rows of $c missing under $OLDF"; exit 4; }
  ls "$OLDF"/prices/cost_breakeven_3d_like_1d/$c/N64/csv/prices3d_${c}_N64_*.csv >/dev/null 2>&1 || { echo "== STOP no 27564772 price table for $c"; exit 4; }
  echo "== 27564772 $c: $n Picard rows, price table ok"
done
for c in KHr_64__20 KHr_64__25 KHr_64__30 KHr_64__40 TGVL_64__25 TGVL_64__30 TGVL_64__40 TGVL_64__50; do
  [ -f "$OLDH/json/cost_breakeven_3d_like_1d/picard_loop1/done/hq__$c.json" ] || { echo "== STOP no 27483236 done record for $c"; exit 4; }
  n=$(ls "$OLDH/json/cost_breakeven_3d_like_1d/picard_loop1/items/" | grep -c "^hq__${c}__step[0-9]*\.json$")
  echo "== 27483236 $c: $n items"
done
for c in KHr_64 TGVL_64; do
  ls "$OLDH"/prices/cost_breakeven_3d_like_1d/$c/N64/csv/prices3d_${c}_N64_*.csv >/dev/null 2>&1 || { echo "== STOP no 27483236 price table for $c"; exit 4; }
done
for c in KH_F1 TGV_F1 TGV_F4 TGV_F16 KH_F16; do
  for f in json/conduction_sweep_3d/$c/prep.json json/conduction_sweep_3d/$c/prices.json; do
    [ -f "$COND/$f" ] || { echo "== STOP conduction sweep record missing: $COND/$f"; exit 4; }
  done
done
for c in TGV_F4 TGV_F16 KH_F16; do
  for f in work/conduction_sweep_3d/$c/u_t0.npz work/conduction_sweep_3d/$c/u_ref.npz json/conduction_sweep_3d/$c/ref.json; do
    [ -f "$COND/$f" ] || { echo "== STOP conduction sweep state missing: $COND/$f"; exit 4; }
  done
  echo "== conduction sweep $c: stored u(t0), reference, prep, prices ok (sha checked again by a3c cond)"
done
echo "== fallback study march records (finished cells are read by the report): $(ls $FB/json/fallback_study_3d/march/ 2>/dev/null | tr '\n' ' ')"
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO L40S visible to JAX (pairing with 27483236 / 27564772 and their L40S prices need one): refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
cd $D
source $D/experiments/S5_3d/ark3_comparator/code/a3c_stages.sh
exit $rc
