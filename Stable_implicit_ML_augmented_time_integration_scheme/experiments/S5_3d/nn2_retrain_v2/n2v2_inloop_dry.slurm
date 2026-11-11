#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --exclude=node3006,node4207,node4203
#SBATCH -J n2v2_il_dry
# CPU dry run (smoke) of the in-loop round wiring (11 Nov; LOG.md D9; plan ../INLOOP_PLAN_20261111.md).  No GPU, toy
# data only, nothing outside DRY_OUT is written.  NOT SUBMITTED by the builder.  Submit with -o (no path here):
#   O=<dry out>; mkdir -p $O && sbatch -o $O/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,DRY_OUT=$O n2v2_inloop_dry.slurm
#   A. test_n2v2_inloop, test_n2v2 (incl. the POSIX body refusals), test_n2d3_inloop on ORCD's python
#   B. out-of-loop toy: n2d3 toy16 (TGV16 16^3, N2D3_NET=none) -> records; TEST-ONLY twin (select / test_both = copies
#      of the toy's train folder); train out 2 epochs (CPU) on the twin = the toy PARENT (complete, sha, data sha)
#   C. in-loop toy: n2d3 toy16 with the toy parent in the loop (N2D3_NET + N2D3_NET_SHA256 pinned; stop reads D by
#      default = Sanaa's ruling of 11 Nov) -> records under in/train_loop; twin select_loop / test_both_loop
#   D. the n2v2 job body, plan inloop, to the preflight (combine + inputs + config; simulated card): rc 0; refusals:
#      wrong pinned parent sha (rc 2), N2V2_RECORDS set (rc 2), in-loop records of another net (rc 2)
#   E. train in (2 epochs, CPU, warm from the pinned toy parent) -> evalnets (v2_out = parent vs v2_in, per split incl.
#      the _loop test splits, never pooled) -> report
# Loss E (11 Nov; ../INLOOP_PLAN_lossE_20261111.md): DRY_LOSS=E (default) | A.  Under E: after B's toy records, TOY solver
#   weights (n2v2_inloop_check.py toyweights: sch.p.w of the toy16 scheme, checked against a least-squares fit to the
#   stored nd) -> N2V2_LOSS=E for the parent AND the in-loop round; C adds `n2v2_inloop_check.py records` (own-d |d_k|_S
#   vs rhem3's nd_d and the d_k array, q fed vs q input); D adds N2V2_PARENT_LOSS declared ok / mismatch refused (rc 2);
#   E checks the n2v2_in manifest loss_E.mode and that its in-loop records took the own-d path.
# Laptop / non-ORCD runs: DRY_MAIN (default $HOME/Stable_implicit_ML_augmented_time_integration_scheme) and N2V2_PY.
set -u
D=${S5_CODE_ROOT:?}
O=${DRY_OUT:?}
ND=$D/experiments/S5_3d/nn2_retrain_v2
C3=$D/experiments/S5_3d/nn2_data_v3/code
MAIN=${DRY_MAIN:-$HOME/Stable_implicit_ML_augmented_time_integration_scheme}
PY=${N2V2_PY:-$MAIN/env/bin/python}
export N2V2_PY=$PY
LOSS=${DRY_LOSS:-E}
case "$LOSS" in A|E) ;; *) echo "== STOP: DRY_LOSS=$LOSS: A | E"; exit 2;; esac
W=$O/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== n2v2 in-loop dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null)), loss $LOSS"
R=()
res() { R+=("$1 rc $2 (want $3) $([ "$2" = "$3" ] && echo OK || echo FAIL)"); echo "== RESULT $1 rc $2 want $3  $(date +%T)"; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false LTJ_JOB=2
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export G10P_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2                     # READ ONLY (toy16 does not read it)
export G10P_SRC_WORK=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2         # READ ONLY
# ---- A. laptop tests on ORCD's python
cd "$ND/code"
$PY -B test_n2v2_inloop.py > $W/A1.log 2>&1; a=$?; grep -E "FAIL|test_n2v2_inloop:" $W/A1.log | tail -4; res "A test_n2v2_inloop" $a 0
$PY -B test_n2v2.py > $W/A2.log 2>&1; a=$?; grep -E "FAIL|body refus|ALL OK|FAILED" $W/A2.log | tail -4; res "A test_n2v2" $a 0
cd "$C3"
$PY -B test_n2d3_inloop.py > $W/A3.log 2>&1; a=$?; grep -E "FAIL|test_n2d3_inloop:" $W/A3.log | tail -4; res "A test_n2d3_inloop" $a 0
cd "$D"
# TEST-ONLY twin: copy <root>/<ph>/<from>/* to <root>/<ph>/<to>/* with meta split relabelled (the toy has one split)
twin() { local root=$1 ph=$2 from=$3; shift 3
  for to in "$@"; do for f in $root/$ph/$from/*/N*; do
    c=$(basename $(dirname $f)); n=$(basename $f); mkdir -p $root/$ph/$to/$c
    cp -r $f $root/$ph/$to/$c/$n && sed -i "s/\"split\": \"$from\"/\"split\": \"$to\"/" $root/$ph/$to/$c/$n/meta.json
  done; done; }
# ---- B. out-of-loop toy records + the toy parent
N2D3_NET=none $PY -B $C3/n2d3.py toy16 --out $W/gen_out > $W/B_gen.log 2>&1; res "B toy16 no net" $? 0
grep -E "assembled|assemble:" $W/B_gen.log | tail -2
ROOL=$W/gen_out/trainer_root
twin $ROOL out train select test_both
if [ "$LOSS" = E ]; then                                   # TOY solver weights (TEST ONLY) -> loss E for parent + round
  $PY -B $ND/code/n2v2_inloop_check.py toyweights --records $ROOL --out $W/sw > $W/B_toyweights.log 2>&1; res "B toy solver weights (sch.p.w = lsq)" $? 0
  grep "toyweights\]" $W/B_toyweights.log | tail -1
  export N2V2_LOSS=E N2V2_SOLVER_WEIGHTS=$W/sw N2V2_SOLVER_WEIGHTS_SHA256=$(sed -n 's/^N2V2_SOLVER_WEIGHTS_SHA256=//p' $W/B_toyweights.log | tail -1)
else
  export N2V2_LOSS=A
fi
N2="$PY -B $ND/code/n2v2.py"
mkdir -p $W/par/out $W/par/pool
( export N2V2_RECORDS=$ROOL N2V2_COMPARE_NETS=none N2V2_EPOCHS=2 N2V2_PLAN=outofloop N2SF_OUT=$W/par/out N2SF_POOL=$W/par/pool \
    FOC_LASTFIELD=$W/par/pool/lastfield LTJ_MON=$W/par/pool/monitor LTJ_DUMP=$W/par/pool/dumps
  $N2 inputs > $W/B_inputs.log 2>&1 && $N2 train --which out > $W/B_train_out.log 2>&1 ); res "B train out (toy parent)" $? 0
PAR=$W/par/pool/models/n2v2_out
PSHA=$(sha256sum $PAR/weights.pkl | cut -c1-64)
$PY -c "import json,sys; m=json.load(open('$PAR/manifest.json')); print('== toy parent', m['complete'], m['weights_sha256'][:16], m['inputs']['preset'], m['inputs']['data_manifest_sha256'][:16]); sys.exit(0 if m['complete'] is True and m['weights_sha256']=='$PSHA' else 1)"
res "B toy parent complete, sha = manifest" $? 0
$PY -c "import json,sys; m=json.load(open('$PAR/manifest.json')); print('== toy parent loss', m['loss_E']['mode']); sys.exit(0 if m['loss_E']['mode']=='$LOSS' else 1)"
res "B toy parent trained with loss $LOSS" $? 0
# ---- C. in-loop toy records (the toy parent in the loop, sha pinned)
N2D3_NET=$PAR N2D3_NET_SHA256=$PSHA $PY -B $C3/n2d3.py toy16 --out $W/gen_in > $W/C_gen.log 2>&1; res "C toy16 with the parent in the loop" $? 0
grep -E "net input|assembled|assemble:" $W/C_gen.log | tail -3
RL=$W/gen_in/trainer_root
NL=$(find $RL/in -name meta.json 2>/dev/null | grep -c train_loop/); NO=$(find $RL/out -name meta.json 2>/dev/null | wc -l)
[ "$NL" -gt 0 ] && [ "$NO" -eq 0 ]; res "C records under in/train_loop only ($NL folders, $NO under out/)" $? 0
$PY -c "import json,glob,sys; ms=[json.load(open(p)) for p in glob.glob('$RL/in/*/*/*/meta.json')]; print('== loop meta net', sorted(set((m['net']['net_weights_sha256'][:16], m['net']['v3_net_stop_reads']) for m in ms))); sys.exit(0 if ms and all(m['net']['net_weights_sha256']=='$PSHA' and m['net']['v3_net_stop_reads']=='D' and m['phase']=='in' for m in ms) else 1)"
res "C in-loop meta: the pinned parent sha, stop reads D (default), phase in" $? 0
twin $RL in train_loop select_loop test_both_loop
if [ "$LOSS" = E ]; then
  $PY -B $ND/code/n2v2_inloop_check.py records --records $RL --weights $N2V2_SOLVER_WEIGHTS --pins $N2V2_SOLVER_WEIGHTS_SHA256     --out $W/C_records_check.json > $W/C_records_check.log 2>&1; rc_=$?; grep "\[records\]" $W/C_records_check.log | tail -6
  res "C in-loop records: own-d |d_k|_S = rhem3 nd_d = |d_k array|_S (1e-5); q fed vs q input recorded" $rc_ 0
fi
N2D3_NET=$PAR N2D3_NET_SHA256=$(printf '0%.0s' $(seq 64)) $PY -B $C3/n2d3.py toy16 --out $W/gen_bad > $W/C_bad.log 2>&1; res "C wrong pinned sha refused" $? 2
# ---- D. the job body, plan inloop, to the preflight
body() { local name=$1 want=$2; shift 2
  env -u N2V2_RECORDS "$@" N2V2_PLAN=inloop N2V2_NO_GPU_CHECK=1 N2V2_SIM_DIR=$W/sim_$name N2V2_STOP_AFTER_PREFLIGHT=1 \
    bash $ND/code/n2v2_body.sh > $W/D_$name.log 2>&1
  local r=$?; grep -E "== STOP|plan inloop|combine|inputs|preflight" $W/D_$name.log | tail -5; res "D $name" $r $want; }
IN="N2V2_PARENT_NET=$PAR N2V2_RECORDS_OUT=$ROOL N2V2_RECORDS_LOOP=$RL N2V2_COMPARE_NETS=none"
body ok 0 $IN N2V2_PARENT_SHA256=$PSHA N2V2_OUT=$W/d/out N2V2_POOL=$W/d/pool
body bad_sha 2 $IN N2V2_PARENT_SHA256=$(printf '1%.0s' $(seq 64)) N2V2_OUT=$W/d2/out N2V2_POOL=$W/d2/pool
env N2V2_RECORDS=$ROOL $IN N2V2_PARENT_SHA256=$PSHA N2V2_OUT=$W/d3/out N2V2_POOL=$W/d3/pool N2V2_PLAN=inloop \
  N2V2_NO_GPU_CHECK=1 N2V2_STOP_AFTER_PREFLIGHT=1 bash $ND/code/n2v2_body.sh > $W/D_records_set.log 2>&1
res "D N2V2_RECORDS set under plan inloop refused" $? 2
body parent_loss_declared 0 $IN N2V2_PARENT_SHA256=$PSHA N2V2_PARENT_LOSS=$LOSS N2V2_OUT=$W/d5/out N2V2_POOL=$W/d5/pool
body parent_loss_mismatch 2 $IN N2V2_PARENT_SHA256=$PSHA N2V2_PARENT_LOSS=$([ $LOSS = E ] && echo A || echo E) N2V2_OUT=$W/d6/out N2V2_POOL=$W/d6/pool
grep -h "parent trained with loss" $W/D_ok.log | tail -1
body other_net 2 N2V2_PARENT_NET=$PAR N2V2_RECORDS_OUT=$ROOL N2V2_RECORDS_LOOP=$ROOL N2V2_COMPARE_NETS=none \
  N2V2_PARENT_SHA256=$PSHA N2V2_OUT=$W/d4/out N2V2_POOL=$W/d4/pool
$PY -c "import json,sys; m=json.load(open('$W/d/out/RUN_MANIFEST.json')); il=m['inloop']; print('== RUN_MANIFEST inloop:', il['parent']['weights_sha256'][:16], il['combine']['combined']['per_split'], il['changes_vs_outofloop'][:80]); sys.exit(0 if il['parent']['weights_sha256']=='$PSHA' and m['plan']=='inloop' else 1)"
res "D RUN_MANIFEST: plan inloop, the pinned parent, the combined records" $? 0
# ---- E. train in -> evalnets -> report (CPU, 2 epochs), on the body's combined root
export N2V2_PLAN=inloop N2V2_PARENT_NET=$PAR N2V2_PARENT_SHA256=$PSHA N2V2_RECORDS_OUT=$ROOL N2V2_RECORDS_LOOP=$RL
export N2V2_RECORDS=$W/d/out/records_combined N2V2_COMPARE_NETS=none N2V2_EPOCHS=2
export N2SF_OUT=$W/d/out N2SF_POOL=$W/d/pool FOC_LASTFIELD=$W/d/pool/lastfield LTJ_MON=$W/d/pool/monitor LTJ_DUMP=$W/d/pool/dumps
step() { local name=$1 want=$2; shift 2
  "$@" > $W/${name}.log 2>&1; local r=$?
  grep -E "\[n2sf|\[n2v2|n2v2 |REFUSED|Error|TREE CHECK|WARN|selected" $W/${name}.log | tail -6; res "$name" $r $want; }
step E_train_in 0 $N2 train --which in
$PY -c "import json,sys; m=json.load(open('$W/d/pool/models/n2v2_in/manifest.json')); ws=m.get('warm_start') or {}; print('== n2v2_in: selection', (m.get('selection') or {}).get('reason'), 'parent', ws.get('weights_sha256','')[:16], 'fit', m['data']['fit']); sys.exit(0 if ws.get('weights_sha256')=='$PSHA' and m['data']['fit']==['train','train_loop'] else 1)" 2>/dev/null \
  || $PY -c "import json,sys; m=json.load(open('$W/d/pool/models/n2v2_in/manifest.json')); s=m.get('selection') or {}; print('== n2v2_in (fresh selected):', s); sys.exit(0 if m['data']['fit']==['train','train_loop'] else 1)"
res "E n2v2_in: fit = train + train_loop, warm parent = the pinned sha" $? 0
$PY -c "
import json,sys
m=json.load(open('$W/d/pool/models/n2v2_in/manifest.json')); le=m.get('loss_E') or {}
nc=le.get('nd_check_fit') or {}
print('== n2v2_in loss', le.get('mode'), 'nd check fit', nc.get('n_checked'), 'out-of-loop checked,', nc.get('n_in_loop_unchecked'), 'in-loop own-d')
ok = le.get('mode') == '$LOSS' and ('$LOSS' == 'A' or ((nc.get('n_in_loop_unchecked') or 0) > 0 and (nc.get('n_checked') or 0) > 0))
sys.exit(0 if ok else 1)"
res "E n2v2_in trained with loss $LOSS (E: in-loop records on the own-d path, out-of-loop nd-checked)" $? 0
step E_evalnets 0 $N2 evalnets
EV=$(find $W/d/out -name ev_tables.csv | head -1)
grep -c "^v2_out," $EV | sed 's/^/== ev rows v2_out: /'; grep -c "^v2_in," $EV | sed 's/^/== ev rows v2_in: /'
grep -q "_loop|" $EV && grep -q "^v2_out," $EV && grep -q "^v2_in," $EV; res "E ev tables: v2_out and v2_in, _loop test splits as their own groups" $? 0
step E_report 0 $N2 report
echo "== dry work dir KEPT: $W"
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done
n_fail=$(printf '%s\n' "${R[@]}" | grep -c FAIL)
[ "$n_fail" = 0 ] && echo "== ALL OK (${#R[@]} checks)" || echo "== $n_fail FAILED of ${#R[@]}"
exit $([ "$n_fail" = 0 ] && echo 0 || echo 1)
