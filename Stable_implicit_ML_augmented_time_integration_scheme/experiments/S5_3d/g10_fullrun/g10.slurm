#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006)
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=11:55:00
#SBATCH --requeue                   # every stage resumes by itself (finished rows / records / matches are skipped)
#SBATCH --signal=B:USR1@900         # 15 min before the limit the job requeues itself (g10_stages.sh trap)
#SBATCH -J g10_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g10_fullrun/run_g10/log/%x.%j.log
#SBATCH --open-mode=append
# G10_LOCK_AND_FULLRUN v1 (4 Nov): the LOCKED g10 rules (rhem3 preset 'g10' = g7 + 7 switches) in full runs, KH 64^3
# (8 rungs) and TGV 64^3 (7 rungs), window 2000 h_RK3 (the ladders of job 27818706), 4 arms: (a) net 66884ca4, (b) the
# retrained net 14ac168d, (c) the piece-data net 97f70692 (job 27794414 arm P), (d) plain Picard; ARK3 exact equal-error
# searches cold + warm, both norms.  Stages (g10_stages.sh): 1 import (references, stored + night ARK3 runs) -> 2 identity
# GATE -> 3 the 4 arms -> 4 ARK3 cold (rel l2, scheme) + report -> 5 ARK3 warm (rel l2, scheme) -> 6 report.
# Writes ONLY under $OUT (run_g10).  READS: job 27818706 reference records + arm-4 rows (PREVOUT), job 27728303 stored
# ARK3 runs (OLDOUT) and extended references (WORK), job 27859760 ARK3 runs (BNOUT), the E31 base references, job
# 27564772 prices, the three nets.
#   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g10_fullrun/run_g10/log
#   cd <code tree>/experiments/S5_3d/g10_fullrun && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=<code tree> g10.slurm
# Dry run (login node, no jax, no compute; every sha gate; the nets; the read-only inputs): DRYRUN=1 bash g10.slurm
# Pins: python -B code/g10_stamp.py (restamp) / --check.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=${G10_OUT:-$MAIN/experiments/S5_3d/g10_fullrun/run_g10}
PREVOUT=$MAIN/experiments/S5_3d/halves_fd_relstop/run_hfr                     # job 27818706 (read only)
OLDOUT=$MAIN/experiments/S5_3d/halves_fullT_vs_ark3/run_hfa                   # job 27728303 (read only)
BNOUT=$MAIN/experiments/S5_3d/beat_ark3_night/run_bn                          # job 27859760 (read only)
WORK=/orcd/pool/005/sanaamz/S5_3d/halves_fullT_vs_ark3/work                   # its extended references (read only)
OLDF=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d
G10_KH=${G10_KH:-100,80,65,50,40,33,25,20}    # dt/h_RK3 20 25 30.8 40 50 60.6 80 100 (job 27818706 KH ladder)
G10_TGV=${G10_TGV:-80,65,50,40,33,25,20}      # dt/h_RK3 25 30.8 40 50 60.6 80 100 (job 27818706 TGV ladder)
G10_ID=${G10_ID:-KHr_64:65 TGVL_64:50}        # the identity rungs (job 27843588 idprev rungs, both bit-equal there)
NETA=/orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab   # (a) the current net
NETSHAA=66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab
NETB=/orcd/pool/005/sanaamz/S5_3d/n2rt/models/n2rt_A_newdata                   # (b) the retrained net (job 27818706 arm 4)
NETSHAB=14ac168d6be7aff91846c895eb0cbf0223c36160b65604dadafc138cb11c3170
NETP=/orcd/pool/005/sanaamz/S5_3d/n2p/models/n2rt_P_pieces                     # (c) the piece-data net (job 27794414 arm P)
NETSHAP=97f7069209b179e49bafe832992610dad6f82f8cb8197dafdb9681c286ef6ffc
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python3; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$CODE_ROOT
export S5_SOLVE_TOL=1e-12            # every solve outside the inexact rule at 1e-12 (g10: unchanged from g7)
export S5_PIECE_FLOOR=1e-9           # the relative piece stop floor 1e-9 (1 + |u^P|) (g10 switch 2), recorded per row
export HFR_IDENTITY_RTOL=1e-10       # hfr.compare_rows error tolerance; g10.py ALSO requires the errors BIT-equal
export S5_ENFORCE_ACFL=0             # runs beyond the acoustic CFL envelope are recorded, never refused (Sanaa 22 Oct)
unset JAX_PLATFORMS
echo "== g10 3-D full runs (GPU)  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT"
echo "== rungs: KH [$G10_KH]  TGV [$G10_TGV]  identity [$G10_ID]; nets (a) $NETSHAA (b) $NETSHAB (c) $NETSHAP + (d) plain"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}"
case "$OUT" in "$OLDOUT"*|"$OLDF"*|"$PREVOUT"*|"$BNOUT"*|/orcd/pool/005/sanaamz/*) echo "== STOP: OUT $OUT lies inside a read-only input"; exit 4;; esac
MAXRESTART=${G10_MAX_RESTARTS:-8}
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  mkdir -p "$OUT"; echo "restart cap $MAXRESTART reached at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_RESTART_CAP.txt"
  echo "== STOP: restart count ${SLURM_RESTART_COUNT} > $MAXRESTART"; exit 6
fi
NG=0
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; NG=$((NG + 1)); echo "== sha ok $f"; }
#SHA-BEGIN (g10_fullrun/code/g10_stamp.py)
chk $D/experiments/S5_3d/g10_fullrun/code/g10.py a3db96d5cd529b82a474b27f6fd7d19b15e5b3afade297b5636fa25e229b2de1
chk $D/experiments/S5_3d/g10_fullrun/code/g10_report.py ed0a083ef5b9400708b5686ee134e35062825318bcf7d9f11d4cfd710ab26af6
chk $D/experiments/S5_3d/g10_fullrun/code/g10_stages.sh 9daad09fe45b55ead246543b1d3344fa9b73c207a7ee2de4dd46bc631cc1947f
chk $D/experiments/S5_3d/halves_fd_relstop/code/hfr.py 11cafa403c6890864e6060e27e5f5e617252f20747840f679293d3227c0bf322
chk $D/experiments/S5_3d/beat_ark3_night/code/bn.py 3fb9bf8ddbbaf53336ed833e4642973ee7b8fa457dce52d179b3255320742344
chk $D/experiments/S5_3d/beat_ark3_night/code/bn_probe.py db7bdafe69458a69758e8c7cf9894a8fd0f5c407f20c8a153ac34a90f0d2a0c8
chk $D/experiments/S5_3d/beat_ark3_night/code/bn_report.py 5fcceb5139d6ac48b0dc3997c72298bf3c0995cf6626a2f2a825ca5a20b2b711
chk $D/experiments/S5_3d/beat_ark3_night/code/bn_stages.sh be213b758f04310c92dbaf9e290a41d1d48e48f770e93eff2a042f45d8b3fb4e
chk $D/integrators/rhs/pair_solve.py b7067ca127fe6daf50b4a51c6334aaefed9bf4ab2ea646ad31baeceb7262535a
chk $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py c3c81516b981072a9e7840406ab44217c421ad9313b69326b371412e68e5f155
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
chk $D/integrators/scheme/rhem3.py c620d2b014e309673b2fe1fc2e806f2eb7efeb455ea4236696006549e525e880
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
[ "$NG" -ge 55 ] || { echo "== STOP only $NG file gates (restamp: python -B code/g10_stamp.py)"; exit 4; }
grep -q 'commit [0-9a-f]\{40\}' "$CODE_ROOT/DEPLOY_COMMIT.txt" 2>/dev/null || { echo "== STOP: $CODE_ROOT/DEPLOY_COMMIT.txt carries no 40-hex commit (the provenance fix needs it)"; exit 4; }
nmc=$(grep -c . "$HFA_MAINCHAIN")
( cd "$MAIN" && sha256sum -c --quiet "$HFA_MAINCHAIN" ) || { echo "== STOP a main-tree chain module differs from $HFA_MAINCHAIN"; exit 4; }
[ "$nmc" -ge 18 ] || { echo "== STOP only $nmc main-chain gates"; exit 4; }
echo "== main-tree import chain: $nmc modules sha ok ($HFA_MAINCHAIN)"
netchk() {
  chk "$1/weights.pkl" "$2"
  python3 -c "import json, sys; m = json.load(open(sys.argv[1] + '/manifest.json')); ok = m.get('complete') is True and m.get('variant') == 'picard' and m.get('weights_sha256') in (sys.argv[2], None); print('== manifest %s: name %s, variant %s, complete %s, manifest sha %s (absent = older manifest; weights.pkl itself is sha-gated just above) -> %s' % (sys.argv[1], m.get('name'), m.get('variant'), m.get('complete'), str(m.get('weights_sha256'))[:8], 'ok' if ok else 'STOP')); sys.exit(0 if ok else 1)" "$1" "$2" || { echo "== STOP net manifest $1"; exit 4; }
}
netchk "$NETA" "$NETSHAA"
netchk "$NETB" "$NETSHAB"
netchk "$NETP" "$NETSHAP"
# the read-only inputs: 27818706 reference records + arm-4 identity rows, 27728303 stored ARK3 runs, the night ARK3 runs,
# the extended + E31 base references, job 27564772 price tables
for c in KHr_64 TGVL_64; do
  n=$(ls "$OLDOUT/json/halves_fullT_vs_ark3_3d/ark3/$c/" 2>/dev/null | grep -c '^N[0-9]*\.json$'); echo "== stored ARK3 runs $c (27728303): $n"
  [ "$n" -ge 20 ] || { echo "== STOP: too few stored ARK3 runs for $c"; exit 4; }
  n=$(ls "$BNOUT/json/halves_fullT_vs_ark3_3d/ark3/$c/" 2>/dev/null | grep -c '^N[0-9]*\.json$'); echo "== night ARK3 runs $c (27859760, window 2000, cold, incl. its copies): $n"
  n=$(ls "$WORK/reference/$c/" 2>/dev/null | grep -c '^h4_[0-9]*\.npy$'); echo "== extended reference files $c: $n"; [ "$n" -ge 10 ] || { echo "== STOP: extended reference $c"; exit 4; }
  ls "$OLDF"/prices/cost_breakeven_3d_like_1d/$c/N64/csv/prices3d_${c}_N64_*.csv >/dev/null 2>&1 || { echo "== STOP no 27564772 price table for $c"; exit 4; }
  python3 -c "import json, sys; r = json.load(open(sys.argv[1])); ok = r.get('complete') is True and int(r['window']) == 2000 and 400 in r['grid']; print('== 27818706 reference record %s: complete %s, window %s -> %s' % (sys.argv[1], r.get('complete'), r.get('window'), 'ok' if ok else 'STOP')); sys.exit(0 if ok else 1)" "$PREVOUT/json/halves_fullT_vs_ark3_3d/reference/$c.json" || { echo "== STOP: job 27818706 reference record $c"; exit 4; }
done
for x in $G10_ID; do
  f=$PREVOUT/json/halves_fullT_vs_ark3_3d/runs/nn2_halves_all__w14ac168d/${x%%:*}_N$(printf %04d ${x##*:}).json
  [ -f "$f" ] || { echo "== STOP: no 27818706 arm-4 row $f for the identity stage"; exit 4; }; echo "== identity row ok $f"
done
for d in /orcd/pool/005/sanaamz/E31/DS/ref/KHr_64 /orcd/pool/005/sanaamz/E31/DS/ref/TGV64; do
  n=$(ls "$d" | grep -c '^h4_[0-9]*\.npy$'); echo "== base reference $d: $n stored h4 files"; [ "$n" -ge 400 ] || { echo "== STOP reference $d has $n files"; exit 4; }
done
if [ -n "$DRY" ]; then   # the login-node import walk (no jax init) + the preset definition
  ( cd "$D" && $PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_importwalk.py ); wrc=$?
  case $wrc in
    0) echo "== import walk PASS (no unlisted / changed outside-tree module; every runtime-only name resolved)";;
    1) echo "== import walk FOUND unlisted / changed modules (listed above): STOP, add them to hfa_mainall.sha256"; exit 4;;
    *) echo "== import walk FAIL (rc $wrc): STOP"; exit 4;;
  esac
  ( cd "$D" && $PY -B -c "import sys; sys.path.insert(0, '.'); from integrators.scheme import rhem3 as R; assert 'jax' not in sys.modules, 'rhem3 import pulled in jax on the login node'; print('== g10 preset:', sorted(R.PRESETS['g10'].items()))" ) || { echo "== STOP: the g10 preset does not load"; exit 4; }
fi
if [ -z "$DRY" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO L40S visible to JAX (the L40S price table needs one): refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
cd $D
source $D/experiments/S5_3d/g10_fullrun/code/g10_stages.sh
exit $rc
