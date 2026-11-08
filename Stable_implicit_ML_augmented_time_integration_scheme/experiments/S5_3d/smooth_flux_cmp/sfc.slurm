#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=06:00:00             # one segment; job 2 = the same script with --dependency=afterany:<job 1> (resume)
#SBATCH --requeue                   # pre-emption: the segment restarts and resumes (finished items are skipped)
#SBATCH -J sfc_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/smooth_flux_cmp/run_sfc/log/%x.%j.log
#SBATCH --open-mode=append
# SMOOTH-FLUX fourth-order comparators (smooth_flux_cmp/LOG.md): the FOURTH_ORDER_COMPARATORS v2 job (+ corrections)
# rerun with EVERY method and EVERY reference on the smooth convective flux F = (F_L+F_R)/2 - alpha (U_R-U_L)/2,
# alpha = 0.5 (sqrt(u_L^2+d^2)+c_L+sqrt(u_R^2+d^2)+c_R), d frozen per case (Q15 rule, order-loss job 28030008 arm lfsoft);
# positivity limiters ON as in production.  All 5 cases (KH, TGV, hot bump, strong heater, weak heater): plain Picard g10 + halves everywhere,
# + NN2 66884ca4 and NN2 14ac168d (halves) on KH / TGV; RK3, RK4 (to their stability limits), ARK3 cold / warm,
# ARK4 cold / warm; exact integer searches keyed by our error levels, both norms; the last field of every run.
# New references in the job (RK3 h_RK3/4 under the smooth flux from the stored u0 + 48 h_RK3 warm-up; self-convergence by
# h/8 and h/2).  A stock-flux identity GATE (foc.py identity, unchanged) proves the tree before any smooth run.
# Writes ONLY under $OUT (run_sfc), $WORK and $FOC_LASTFIELD.  READS: the stored E31 references (u0 + alpha0 samples),
# job 27911326's reference records (G10OUT), job 27818706's (PREVOUT), the extended KH / TGV production references
# (WORKH, alpha0 samples + the gate), job 27564772's identity row + L40S prices (OLDF), 2 nets.
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/smooth_flux_cmp/run_sfc/log
#   cd <code tree>/experiments/S5_3d/smooth_flux_cmp && sbatch --export=ALL,S5_CODE_ROOT=<code tree> sfc.slurm
#   job 2: the same with --dependency=afterany:<job 1 id>
# Dry run (login node, no jax, no compute; every sha gate; the nets; the read-only inputs): DRYRUN=1 bash sfc.slurm
# Pins: python -B code/sfc_stamp.py (restamp) / --check (against the committed bytes).
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${SFC_OUT:-$MAIN/experiments/S5_3d/smooth_flux_cmp/run_sfc}
SG=$OUT/stock_gate                                                              # the stock-flux identity gate's own out
POOL=/orcd/pool/005/sanaamz/S5_3d/smooth_flux_cmp
WORK=${SFC_WORK:-$POOL/work/run_sfc}                                            # the smooth references (written here)
export FOC_LASTFIELD=${FOC_LASTFIELD:-$POOL/lastfield/run_sfc}
WORKH=/orcd/pool/005/sanaamz/S5_3d/halves_fullT_vs_ark3/work                    # KH / TGV extended production refs (read only)
G10OUT=$MAIN/experiments/S5_3d/g10_fullrun/run_g10                              # job 27911326 (read only)
PREVOUT=$MAIN/experiments/S5_3d/halves_fd_relstop/run_hfr                       # job 27818706 (read only)
OLDF=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d           # job 27564772 (read only)
PRICE_ROOT=$OLDF/prices/cost_breakeven_3d_like_1d
REFB=/orcd/pool/005/sanaamz/E31/ref
REFDS=/orcd/pool/005/sanaamz/E31/DS/ref
NETA=/orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab   # the current net
NETSHAA=66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab
NETB=/orcd/pool/005/sanaamz/S5_3d/n2rt/models/n2rt_A_newdata                     # the retrained net
NETSHAB=14ac168d6be7aff91846c895eb0cbf0223c36160b65604dadafc138cb11c3170
PY=$MAIN/env/bin/python               # the venv python, ALSO in the dry run (the login-node python3 has no numpy: 4 Nov)
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every solve outside the inexact rule at 1e-12 (g10: unchanged from g7)
export S5_PIECE_FLOOR=1e-9           # the relative piece stop floor 1e-9 (1 + |u^P|) (g10 switch 2), recorded per row
export S5_ENFORCE_ACFL=0             # runs beyond the acoustic CFL envelope are recorded, never refused (Sanaa 22 Oct)
unset JAX_PLATFORMS
echo "== smooth-flux comparators (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  work $WORK  fields $FOC_LASTFIELD"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
for ro in "$OLDF" "$G10OUT" "$PREVOUT" "$WORKH" "$REFB" "$REFDS"; do
  for w in "$OUT" "$WORK" "$FOC_LASTFIELD"; do
    case "$w/" in "$ro"/*) echo "== STOP: $w lies inside the read-only input $ro"; exit 4;; esac
  done
done
MAXRESTART=${SFC_MAX_RESTARTS:-8}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$OUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (smooth_flux_cmp/code/sfc_stamp.py)
chk $D/experiments/S5_3d/smooth_flux_cmp/code/sfc.py 1670d6ce3d6df12ced64a63afe421f173f878d74ce5ce68bb8cb14365420531e
chk $D/experiments/S5_3d/smooth_flux_cmp/code/sfc_report.py 5ebaae051e0b0ce6411ee2ba437b444e8c13315e7f2474b6abcfb3b788a18f18
chk $D/experiments/S5_3d/smooth_flux_cmp/code/sfc_stages.sh c790ccd8edcdd758a5913f14387313ab6767fa50d21a4b19d670f690e32a013c
chk $D/experiments/S5_3d/fourth_order_cmp/code/foc.py f3995f73cd1d6c76cc01ff6cb4a557e659c7ff37ca8f852cd18047e43843f7d6
chk $D/experiments/S5_3d/fourth_order_cmp/code/foc_report.py 583e464e70eca5137a90154e1616ecc3c1b08717de93da096e19c40b186b4ced
chk $D/experiments/S5_3d/fourth_order_cmp/code/foc_stages.sh 0f8c6ba04430b7b4c150f0807117efb53b048081c3de4da56ffa8b19eac57f33
chk $D/integrators/baseline/rk4.py c7e3cf41cfa86fb5b110c47168ca3ec5ac0345eca84d77958fcbdac8d4e608e7
chk $D/integrators/baseline/ark4.py 342844dba73eda464253f43ebbe7fa1a502c86118cb1574e5177a239ccd015c3
chk $D/integrators/tests/test_rk4_ark4.py 49a187a76508bfe9e10e34ca2f477453511302c1d04eae129c6ba46902c835d3
chk $D/experiments/S5_3d/lowq_g10/code/lowq.py 0162c1f69192e2653bb3edac7e158865cdbf0c369dc2e09456215fb23488c1f3
chk $D/experiments/S5_3d/lowq_g10/code/lowq_report.py 3ae833ff4b6dd290061176ce42390b67e371932fcda6f262b8a565f0e595d437
chk $D/experiments/S5_3d/lowq_g10/code/lowq_stages.sh 7354cd8358a91376e900e0c385ad21a8abaaf9bed26d1854eeb8f69a32e8e9a5
chk $D/experiments/S5_3d/g10_fullrun/code/g10_report.py ed0a083ef5b9400708b5686ee134e35062825318bcf7d9f11d4cfd710ab26af6
chk $D/experiments/S5_3d/g10_fullrun/code/g10.py a3db96d5cd529b82a474b27f6fd7d19b15e5b3afade297b5636fa25e229b2de1
chk $D/experiments/S5_3d/g10_fullrun/code/g10_stages.sh 9daad09fe45b55ead246543b1d3344fa9b73c207a7ee2de4dd46bc631cc1947f
chk $D/experiments/S5_3d/halves_fd_relstop/code/hfr.py 11cafa403c6890864e6060e27e5f5e617252f20747840f679293d3227c0bf322
chk $D/experiments/S5_3d/beat_ark3_night/code/bn.py 3fb9bf8ddbbaf53336ed833e4642973ee7b8fa457dce52d179b3255320742344
chk $D/experiments/S5_3d/beat_ark3_night/code/bn_probe.py db7bdafe69458a69758e8c7cf9894a8fd0f5c407f20c8a153ac34a90f0d2a0c8
chk $D/experiments/S5_3d/beat_ark3_night/code/bn_report.py 5fcceb5139d6ac48b0dc3997c72298bf3c0995cf6626a2f2a825ca5a20b2b711
chk $D/experiments/S5_3d/beat_ark3_night/code/bn_stages.sh be213b758f04310c92dbaf9e290a41d1d48e48f770e93eff2a042f45d8b3fb4e
chk $D/integrators/rhs/pair_solve.py b7067ca127fe6daf50b4a51c6334aaefed9bf4ab2ea646ad31baeceb7262535a
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py de1c0d7d21d66383c6152b138981c4645d8b92ab8929c47268f0475341d65b9f
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_report.py a09968829f72fc74fe539ffd6f9f96f5305123a60a572d9017427e1570dc51db
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_stages.sh 66422e92cb2c4635a74470a89c1e9cf02bd636cae79cacbd9a9788390e83a485
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256 54d6cc1e43ec09f4daff1a9f650e453640e31192632bc99d9577a232f724693b
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256 0b62649ba8a5a763b7af4ac44075075611c9c474587acf449582a50f6a0c9fd3
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_importwalk.py b5eff4b57a96255d35434fd18f5804015c0afac0f668751b908542f7c70779a6
chk $D/experiments/S5_3d/ark3_comparator/code/a3c.py e1bb92da93bfd3860f72b138f02bb179f030b96354dcbc6dbdbcec6e7ac99a3c
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_hunits.py ff0bbb6841e55c270593d9323c9597506a20344f444d02bd125fde0a4710181a
chk $D/experiments/S5_3d/ark3_comparator/code/a3c_metrics.py d6eaab7b7d1245c3bd62bef62104d977f07c39f15195b802e36b1aea32dd13e2
chk $D/experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d.py e8ec234992da748cac6ea9547edb3b5a66c80b4423128f0d997df31bd88e2345
chk $D/experiments/S5_3d/cost_like_1d/code/c3d.py 3365bb6db943dfa1698ba0ee9c0ebba947302f2a7467711faaf88b38f48196b1
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_report.py 35e01f5fffc3a4ac14c123a73af97163e2139c77f1d89b666066a18bde6f977f
chk $D/experiments/S5_3d/cost_like_1d/code/breakeven_core.py b9d5933e676a284fb639e75314123688c7ac6c71235ac1fa6ddf8ea14e361681
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_gaps.py 18b97fb82c9ae3e5edb6888b387dc54849318f59aa768c1caaed8a84c5e6175e
chk $D/experiments/S5_3d/cost_like_1d/code/c3d_recost.py 3f701d7c68c87bd673e0a6f72109cc0da48956aa627352d52fd7f13fef6833d2
chk $D/experiments/S5_3d/nn12_job/code/nnj.py c125d28f6eff398f1bb732be73d17512443d85e765b809599ddb589f70cadeb8
chk $D/ml3d/nnprice.py 3d913543f6732031e60a40efe13475dbe08710821d2c29a1d7599bbb76caee72
chk $D/ml3d/models3d.py af00fa9ca2ac46609cdbef8decf5731e5a853b157a8d32533dc12167036cc046
chk $D/integrators/scheme/rhem3.py 1cbd4950efe976ef0158c5dc08a1ef7178c0e02d73ff550d2395494b53cd2f05
chk $D/integrators/scheme/rhem2.py fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2
chk $D/integrators/scheme/march3.py 3aee132d5ffa156c572f7de1e16f3fbf7f281afbb4f9d4b916c5b7cb45db1a97
chk $D/integrators/tools/ledger3d.py 697545d261730c4fca56f8d83b0279ddf34b4f40e560429047cc7d834d8d0c50
chk $D/integrators/tools/cost3d.py 34c7aff08d8c6513061c6c77219ec3c21a57962dbe1c5a3207d243588ede5707
chk $D/integrators/tools/prices3d.py 24018bf6689da3ca4ea078d14d0e3613e153b84dee463fb6f578d0fe5e165794
chk $D/integrators/baseline/rk3.py 068a6bd86961a1aa84cda204424ae704b989695c9156715ff8440d291dc36dab
chk $D/integrators/baseline/ark3.py 8f581a2c61d32abb3971fbd6e2368bfa279789208be76e1853253b9797000d53
chk $D/integrators/rhs/jaxfluids_heat.py 39506d105a4c66e455fd592634b3bc699737a0f508a223af33e22bd0a7232209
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
[ "$NG" -ge 70 ] || { echo "== STOP only $NG file gates (restamp: python -B code/sfc_stamp.py)"; exit 4; }
grep -q 'commit [0-9a-f]\{40\}' "$CODE_ROOT/DEPLOY_COMMIT.txt" 2>/dev/null || { echo "== STOP: $CODE_ROOT/DEPLOY_COMMIT.txt carries no 40-hex commit"; exit 4; }
nmc=$(grep -c . "$HFA_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$HFA_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $HFA_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain: $nmc modules sha ok ($HFA_MAINCHAIN)"
netchk() {
  chk "$1/weights.pkl" "$2"
  $PY -c "import json, sys; m = json.load(open(sys.argv[1] + '/manifest.json')); ok = m.get('complete') is True and m.get('variant') == 'picard' and m.get('weights_sha256') in (sys.argv[2], None); print('== manifest %s: name %s, variant %s, complete %s, manifest sha %s -> %s' % (sys.argv[1], m.get('name'), m.get('variant'), m.get('complete'), str(m.get('weights_sha256'))[:8], 'ok' if ok else 'STOP')); sys.exit(0 if ok else 1)" "$1" "$2" || { echo "== STOP net manifest $1"; exit 4; }
}
netchk "$NETA" "$NETSHAA"
netchk "$NETB" "$NETSHAB"
# the read-only inputs: the stored production-flux references (u0 = c 0; the alpha0 samples reach T), the gate's rows
for x in HOT_64:6200 H1_64:3393 Q1a_64:1010; do
  c=${x%%:*}; w=${x##*:}
  for k in 0 $w; do f=$REFB/$c/$(printf 'h4_%06d.npy' $k); [ -f "$f" ] || { echo "== STOP: reference $f missing (c 0 = u0, c T = an alpha0 sample)"; exit 4; }; done
  echo "== stored reference $c: c 0 and T = c $w ($(ls $REFB/$c | grep -c '^h4_[0-9]*\.npy$') h4 files)"
done
for x in KHr_64:KHr_64 TGVL_64:TGV64; do
  c=${x%%:*}; d=$REFDS/${x##*:}
  n=$(ls "$d" | grep -c '^h4_[0-9]*\.npy$'); echo "== base reference $d: $n stored h4 files"; [ "$n" -ge 400 ] || { echo "== STOP reference $d has $n files"; exit 4; }
  n=$(ls "$WORKH/reference/$c/" 2>/dev/null | grep -c '^h4_[0-9]*\.npy$'); echo "== extended production reference $c: $n files"; [ "$n" -ge 10 ] || { echo "== STOP: extended reference $c"; exit 4; }
  [ -f "$WORKH/reference/$c/h4_002000.npy" ] || { echo "== STOP: the extended reference $c does not reach T = 2000"; exit 4; }
  cmp -s "$G10OUT/json/halves_fullT_vs_ark3_3d/reference/$c.json" "$PREVOUT/json/halves_fullT_vs_ark3_3d/reference/$c.json" || { echo "== STOP: job 27911326's reference record $c differs from job 27818706's"; exit 4; }
done
IDROW=$OLDF/json/cells/plain_picard/H1_64_M400.json
[ -f "$IDROW" ] || { echo "== STOP: no job 27564772 identity row $IDROW"; exit 4; }; echo "== gate row ok $IDROW $(sha256sum $IDROW | cut -c1-12)"
for x in KHr_64:65 TGVL_64:50; do
  f=$PREVOUT/json/halves_fullT_vs_ark3_3d/runs/nn2_halves_all__w14ac168d/${x%%:*}_N$(printf %04d ${x##*:}).json
  [ -f "$f" ] || { echo "== STOP: no 27818706 arm-4 row $f for the gate"; exit 4; }; echo "== gate row ok $f"
done
for c in HOT_64 H1_64 Q1a_64 KHr_64 TGVL_64; do
  ls "$PRICE_ROOT"/$c/N64/csv/prices3d_${c}_N64_*L40S*.csv >/dev/null 2>&1 || { echo "== STOP no 27564772 L40S price table for $c"; exit 4; }
done
echo "== L40S price tables: all 5 cases"
( cd "$D" && $PY -B $D/experiments/S5_3d/smooth_flux_cmp/code/sfc.py plan ) || { echo "== STOP: the plan does not give the spec's Delta t"; exit 4; }
if [ -n "$DRY" ]; then   # the login-node import walk (no jax init) + the preset + the no-jax import of sfc / sfc_report
  ( cd "$D" && $PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_importwalk.py ); wrc=$?
  case $wrc in
    0) echo "== import walk PASS (no unlisted / changed outside-tree module; every runtime-only name resolved)";;
    1) echo "== import walk FOUND unlisted / changed modules (listed above): STOP, add them to hfa_mainall.sha256"; exit 4;;
    *) echo "== import walk FAIL (rc $wrc): STOP"; exit 4;;
  esac
  ( cd "$D" && $PY -B -c "import sys; sys.path.insert(0, '.'); from integrators.scheme import rhem3 as R; from integrators.baseline import rk4, ark4; assert 'jax' not in sys.modules, 'rhem3 / rk4 / ark4 import pulled in jax'; print('== g10 preset:', sorted(R.PRESETS['g10'].items())); print('== RK4 / ARK4 import without jax: %d / %d stages, ARK4 gamma %s' % (len(rk4.B), ark4.S, ark4.G))" ) || { echo "== STOP: the g10 preset / new schemes do not load"; exit 4; }
  ( cd "$D" && $PY -B -c "import sys; sys.path.insert(0, 'experiments/S5_3d/smooth_flux_cmp/code'); import sfc, sfc_report; assert 'jax' not in sys.modules, 'sfc / sfc_report pulled in jax'; print('== sfc + sfc_report import without jax; warm-up %d h_RK3, grid every %d, order band [%g, %g], fingerprint tol %g' % (sfc.WARM_H, sfc.GRID_EVERY, sfc.P_LO, sfc.P_HI, sfc.FP_TOL))" ) || { echo "== STOP: sfc import"; exit 4; }
fi
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO L40S visible to JAX (the L40S price table needs one): refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  mkdir -p "$FOC_LASTFIELD" "$WORK" "$SG"
fi
cd $D
source $D/experiments/S5_3d/smooth_flux_cmp/code/sfc_stages.sh
exit $rc
