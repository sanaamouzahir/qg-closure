#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006          # CUDA init fails on this node (memory orcd-bad-node3006); excluded on every job
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -J g7port_job1_regate
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4/log/%x.%j.log
#SBATCH --open-mode=append
# Re-gate of JOB 1's data stage (data_oof) under the FD gate rule v2 (ml3d/g7/data.py FD_RULE; LOG.md section 32), ONE CPU
# job, read only on the records (Job 1 = Slurm 27092384, stopped at its FD gate: data_oof.failed.json).  Nothing is
# generated and nothing is recomputed.  In order, each a hard gate (any failure: exit 5, no ok mark):
#   1. data check train, val  (the stage gate of Job 1 AND Job 2's loader placeholder rebuild, data.rebuild_placeholders,
#      on every g7 run: the same function iter_passes applies at load; its per-run lines are echoed for the supervisor)
#   2. data fdcheck --reeval --split val  (rule v2 on the FD numbers Job 1 stored in the run metas; the previous
#      json/fdcheck_val.json is kept as json/fdcheck_val.rule_v1.json, never deleted)
#   3. data report train, val
#   4. read-only proof: no file under the records root is newer than this job's start mark
# then, and only then, status/data_oof.ok.json (Job 2's start condition, g7port_stages.sh).  data_oof.failed.json is kept.
# The check / report outputs go to json/regate/ and log/regate/ (Job 1's own files are not overwritten).
# Submit ONLY after the supervisor's confirmation verdict is NOISE (AUTONOMY_ORDERS_20261029.md item 3-4):
#   cd <code tree>/experiments/S5_3d/g7port/job && sbatch --export=ALL,S5_CODE_ROOT=<code tree> g7port_job1_regate.slurm
# Dry run (login node, no jax; runs every sha gate, exit 4 on a missing or changed file):  DRYRUN=1 bash g7port_job1_regate.slurm
set -u
DRY=${DRYRUN:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
OUT=$MAIN/experiments/S5_3d/g7port/run_v4
POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
PY=$MAIN/env/bin/python
if [ -n "$DRY" ] && [ ! -x "$PY" ]; then PY=python; fi
export JAX_PLATFORMS=cpu S5_SOLVE_TOL=1e-12 S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export S5_CODE_ROOT=$CODE_ROOT PYTHONDONTWRITEBYTECODE=1
echo "== g7port job 1 RE-GATE  code root $CODE_ROOT (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}${DRY:+  DRY RUN}"
chk() { local f=$1 want=$2 got; [ -f "$f" ] || { echo "== STOP $f is missing (not deployed), not $want"; exit 4; }
        got=$(sha256sum "$f" | cut -d' ' -f1); [ "$got" = "$want" ] || { echo "== STOP $f is $got, not $want"; exit 4; }; echo "== sha ok $f"; }
#SHA-BEGIN (g7port/job/g7_stamp.py)
chk $D/experiments/S5_3d/g7port/job/g7port_stages.sh f7ba35cdf7bb680d53fadd7e1312f2edad7d3d21a3f62120174f208b427c0259
chk $D/ml3d/g7/__init__.py ebdb19239f18d5e29eb38dd76a6381ef1ece78125b186f4568eacd2df8544842
chk $D/ml3d/g7/features.py 2d3c8ad0afecdcacafc244bc554630c63db4c9f844ea1cc78c68eae20fd67e60
chk $D/ml3d/g7/models.py 202cf44e6a8d71cb618cb64c80b589734e4138038add26b4df5cbaff289acd46
chk $D/ml3d/g7/data.py 865f10d3a71a2890d6ece482b3ea40c20ddd359109b2e8e5f4eb2599ea8087a8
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
#SHA-END
ROOT=$POOL/records
STAT=$OUT/status
JR=$OUT/json/regate
LR=$OUT/log/regate
RULE=g7
fail() { echo "== RE-GATE FAILED: $1  $(date)  (no ok mark written)"; exit 5; }
exec 3>&1                                          # the job log (the RUN lines are not lost in the per-command logs)
run() { echo "== RUN $*" >&3; [ -n "$DRY" ] && return 0; "$@"; }
if [ -z "$DRY" ]; then
  [ -f "$STAT/data_oof.ok.json" ] && { echo "== $STAT/data_oof.ok.json exists already: nothing to re-gate"; exit 0; }
  [ -f "$STAT/data_oof.failed.json" ] || fail "no $STAT/data_oof.failed.json: this job re-gates Job 1's stopped data stage only"
  [ -d "$ROOT/n2_v3_3d_base" ] || fail "no records at $ROOT/n2_v3_3d_base"
fi
mkdir -p "$JR" "$LR"                                # small folders, also in a dry run (the redirects need them; as g7port_stages.sh)
MARK=$LR/start.${SLURM_JOB_ID:-none}.mark
[ -n "$DRY" ] || touch "$MARK"
cd $D
for sp in train val; do
  run $PY -B -m ml3d.g7.data check --split $sp --root "$ROOT" --variant picard --data-rule $RULE --report "$JR/check_${sp}_picard.json" > "$LR/check_${sp}_picard.txt" 2>&1 || fail "data check $sp (see $LR/check_${sp}_picard.txt)"
  if [ -z "$DRY" ]; then
    n=$(grep -c "placeholder rebuild" "$LR/check_${sp}_picard.txt")
    echo "== $sp: $n per-run placeholder-rebuild lines (Job 2 loader rebuild, check mode):"
    grep "placeholder rebuild" "$LR/check_${sp}_picard.txt"
    [ "$n" -gt 0 ] || fail "data check $sp printed no placeholder-rebuild line"
  fi
done
run $PY -B -m ml3d.g7.data fdcheck --reeval --split val --root "$ROOT" --out "$OUT/json/fdcheck_val.json" > "$LR/fdcheck_val_reeval.txt" 2>&1 || { grep "^==" "$LR/fdcheck_val_reeval.txt"; fail "FD gate rule v2 on Job 1's stored numbers (see $LR/fdcheck_val_reeval.txt)"; }
[ -n "$DRY" ] || grep "^==" "$LR/fdcheck_val_reeval.txt"
for sp in train val; do
  run $PY -B -m ml3d.g7.data report --split $sp --root "$ROOT" --out "$JR/report_${sp}.json" > "$LR/report_${sp}.txt" 2>&1 || fail "data report $sp (see $LR/report_${sp}.txt)"
done
if [ -z "$DRY" ]; then
  newer=$(find "$ROOT" -newer "$MARK" -print -quit)
  [ -z "$newer" ] || fail "the records root was written during the re-gate (e.g. $newer): not read only"
  echo "{\"stage\": \"data_oof\", \"job\": \"1-regate\", \"fd_rule\": \"v2_inconclusive_eabs\", \"fdcheck\": \"$OUT/json/fdcheck_val.json\", \"checks\": \"$JR\", \"time\": \"$(date)\", \"slurm\": \"${SLURM_JOB_ID:-none}\"}" > "$STAT/data_oof.ok.json"
  echo "== wrote $STAT/data_oof.ok.json (data_oof.failed.json kept)"
fi
echo "== JOB 1 RE-GATE PASSED${DRY:+ (dry run: nothing executed)}  $(date)"
exit 0
