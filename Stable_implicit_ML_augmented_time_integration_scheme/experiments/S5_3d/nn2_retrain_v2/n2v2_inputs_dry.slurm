#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --exclude=node3006,node4207
#SBATCH -J n2v2_inp_dry
# CPU dry run of the 10 Nov job-input change (Sanaa rulings 1-2; LOG.md D6).  No GPU.  Submit with -o (no path here):
#   O=<dry out>; mkdir -p $O && sbatch -o $O/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,DRY_OUT=$O,V3REC=<v3 trainer_root> n2v2_inputs_dry.slurm
# V3REC = the nn2_data_v3 dry-run records (assembled trainer layout, preset g10p; read only, never written).
#   A. test_n2v2 on ORCD's python (incl. the body refusal check, POSIX only)
#   B. the job body refuses (exit 2): N2V2_RECORDS unset; a missing path; N2V2_PRESET=g10s against the g10p data
#   C. the job body on the v3 records (a test-only twin with select / test_both copies of the train folder) to the
#      preflight (simulated card, diskcheck on): rc 0; RUN_MANIFEST.json says g10p + the data sha
#   D. train out (2 epochs, CPU) -> evalnets -> report on the twin; the model manifest carries the same data sha
#   E. the ORIGINAL v3 dry records (train only): inputs rc 0 (g10p); train refused (no select records) after reading them
set -u
D=${S5_CODE_ROOT:?}
O=${DRY_OUT:?}
V3=${V3REC:?}
ND=$D/experiments/S5_3d/nn2_retrain_v2
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
W=$O/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== n2v2 inputs dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null)), v3 records $V3"
R=()
res() { R+=("$1 rc $2 (want $3) $([ "$2" = "$3" ] && echo OK || echo FAIL)"); echo "== RESULT $1 rc $2 want $3  $(date +%T)"; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
cd "$ND/code"
$PY -B test_n2v2.py > $W/A.log 2>&1; a=$?; grep -E "FAIL|body refus|ALL OK|FAILED" $W/A.log | tail -4; res "A test_n2v2" $a 0
# ---- B. refusals
body() { local name=$1 want=$2; shift 2
  env "$@" N2V2_NO_GPU_CHECK=1 N2V2_SIM_DIR=$W/sim_$name N2V2_STOP_AFTER_PREFLIGHT=1 bash $ND/code/n2v2_body.sh > $W/B_$name.log 2>&1
  local r=$?; grep -E "== STOP|inputs|preset|REFUSED|preflight" $W/B_$name.log | tail -4; res "$name" $r $want; }
body B_unset 2 -u N2V2_RECORDS N2V2_OUT=$W/b1/out N2V2_POOL=$W/b1/pool N2V2_COMPARE_NETS=none
body B_missing 2 N2V2_RECORDS=$W/no_such_records N2V2_OUT=$W/b2/out N2V2_POOL=$W/b2/pool N2V2_COMPARE_NETS=none
body B_flag_vs_data 2 N2V2_RECORDS=$V3 N2V2_PRESET=g10s N2V2_OUT=$W/b3/out N2V2_POOL=$W/b3/pool N2V2_COMPARE_NETS=none
grep -q "the data say g10p" $W/b3/out/log/inputs_*.log && res "B the refusal names the data's label g10p" 0 0 || res "B the refusal names the data's label g10p" 1 0
# ---- C. the twin (TEST ONLY: select / test_both = copies of the train folder, meta split relabelled)
TW=$W/rec_twin
mkdir -p $TW && cp -r $V3/out $TW/
for sp in select test_both; do
  for f in $V3/out/train/*/N*; do
    c=$(basename $(dirname $f)); n=$(basename $f); mkdir -p $TW/out/$sp/$c
    cp -r $f $TW/out/$sp/$c/$n && sed -i "s/\"split\": \"train\"/\"split\": \"$sp\"/" $TW/out/$sp/$c/$n/meta.json
  done
done
find $TW -name meta.json | sed 's/^/== twin folder: /'
body C_body_to_preflight 0 N2V2_RECORDS=$TW N2V2_OUT=$W/c/out N2V2_POOL=$W/c/pool N2V2_COMPARE_NETS=none
$PY -c "import json,sys; m=json.load(open('$W/c/out/RUN_MANIFEST.json')); d=m['data']; print('== RUN_MANIFEST:', d['preset'], d['preset_source'], d['data_manifest_sha256'], d['per_split'], m['paths']); sys.exit(0 if d['preset']=='g10p' else 1)"
res "C RUN_MANIFEST preset g10p (read from the data)" $? 0
# ---- D. train out / evalnets / report on the twin, CPU
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false LTJ_JOB=2
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export N2V2_RECORDS=$TW N2V2_COMPARE_NETS=none N2V2_PRESET=g10p N2V2_EPOCHS=2
export N2SF_OUT=$W/c/out N2SF_POOL=$W/c/pool FOC_LASTFIELD=$W/c/pool/lastfield LTJ_MON=$W/c/pool/monitor LTJ_DUMP=$W/c/pool/dumps
cd "$D"
N2="$PY -B $ND/code/n2v2.py"
step() { local name=$1 want=$2; shift 2
  "$@" > $W/${name}.log 2>&1; local r=$?
  grep -E "\[n2sf|\[n2v2|n2v2 |REFUSED|Error|tree check|TREE CHECK|WARN" $W/${name}.log | tail -6; res "$name" $r $want; }
step D_train_out 0 $N2 train --which out
$PY -c "import json,sys; m=json.load(open('$W/c/pool/models/n2v2_out/manifest.json')); r=json.load(open('$W/c/out/RUN_MANIFEST.json')); a=m['inputs']['data_manifest_sha256']; b=r['data']['data_manifest_sha256']; print('== model inputs', m['inputs']); sys.exit(0 if a==b and m['inputs']['preset']=='g10p' else 1)"
res "D model manifest: the run's data sha + preset g10p" $? 0
step D_evalnets 0 $N2 evalnets
step D_report 0 $N2 report
grep -E "Data preset|data manifest sha256|records:" $W/c/out/md/N2V2_REPORT.md | head -5
grep -q "Data preset g10p" $W/c/out/md/N2V2_REPORT.md && res "D report names the data preset g10p" 0 0 || res "D report names the data preset g10p" 1 0
# ---- E. the original v3 dry records, unmodified
export N2V2_RECORDS=$V3 N2SF_OUT=$W/e/out N2SF_POOL=$W/e/pool
unset N2V2_PRESET
step E_inputs 0 $N2 inputs
step E_train_refused 2 $N2 train --which out
grep -h "no usable early-stopping\|read)" $W/E_train_refused.log | tail -2
echo "== dry work dir KEPT: $W"
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done
n_fail=$(printf '%s\n' "${R[@]}" | grep -c FAIL)
[ "$n_fail" = 0 ] && echo "== ALL OK (${#R[@]} checks)" || echo "== $n_fail FAILED of ${#R[@]}"
