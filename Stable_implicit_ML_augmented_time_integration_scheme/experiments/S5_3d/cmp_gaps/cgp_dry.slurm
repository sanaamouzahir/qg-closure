#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --exclude=node3006,node4207
#SBATCH -J cgp_dry
# CPU dry run of the two comparator-gap jobs + the optional low-q rescale probe (../LOG.md).  No GPU.  Inputs (all required;
# the sources are READ ONLY, every write goes under CGP_DRY_ROOT):
#   sbatch -o <CGP_DRY_ROOT>/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,CGP_DRY_ROOT=..,CGP_SRC_OUT=<run_ltj2>,
#          CGP_SRC_WORK=<run_ltj2 work>,CGP_SRC_PRICES=<locked tables>,LQ_SRC_OUT=<run_ltj1t>,LQ_SRC_WORK=<run_ltj1t work>,
#          LQ_CASE_ROOT=<run_ltj1t cases>,LQ_PRICES=<run_ltj1t prices> cgp_dry.slurm
#   A  test_cgp.py on ORCD's python (patches, real rhem3 g10p preset, both task graphs, stage filter + idempotence)
#   B  both job bodies to the preflight (CGP_STOP_AFTER_PREFLIGHT, no GPU check, a SIMULATED card LTJ_SIM_DIR as
#      ltj_dry / shc_dry: a CPU node has no nvidia-smi; dry run 28634524 failed here with rc 4), twice (a requeue)
#   C  the REAL hq stage from run_ltj2 (read only) into the dry OUT, twice (requeue: nothing new); the lq stage
#   D  armsmoke: hfa's real arms entry point, g10p_plain, TGV16 toy on CPU (row completed, preset g10p effective)
#   E  real entry points of the job's task command lines (timeout; 77 = reached the E31 context, 124 = inside the first
#      real CPU run; both pass): ref KH (staged record: rc 0 at once), arms KH g10p, cmp KH RK4, ark3 KH, cmp TGV RK3,
#      ref HOT_64, setup SHC_64 (real ljc setup on CPU, rc 0)
#   F  the report on the staged hq OUT (old-rule rows + stored brackets; rc 0)
#   G  the optional low-q probe: plan + the real TGC path (g10p_lq_body.sh G10P_DRY=1)
set -u
D=${S5_CODE_ROOT:?}
for v in CGP_DRY_ROOT CGP_SRC_OUT CGP_SRC_WORK CGP_SRC_PRICES LQ_SRC_OUT LQ_SRC_WORK LQ_CASE_ROOT LQ_PRICES; do
  [ -n "${!v:-}" ] || { echo "== STOP: $v is not set"; exit 4; }; done
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
CD=$D/experiments/S5_3d/cmp_gaps/code
W=$CGP_DRY_ROOT/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== cgp dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null))"
R=()
res() { R+=("$1 rc $2 (want $3) $(case " $3 " in *" $2 "*) echo OK;; *) echo FAIL;; esac)"); echo "== RESULT $1 rc $2 want $3"; }
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
# ---- A
cd "$CD"; $PY -B test_cgp.py > "$W/A.log" 2>&1; res "A test_cgp" $? 0; tail -1 "$W/A.log"; grep FAIL "$W/A.log"
# ---- B
for p in hq lq; do
  for k in 1 2; do
    ( export CGP_DRY=1 LTJ_NO_GPU_CHECK=1 CGP_STOP_AFTER_PREFLIGHT=1 CGP_OUT=$W/$p/out CGP_POOL=$W/$p/pool LTJ_SIM_DIR=$W/$p/sim_$k
      [ $p = hq ] && export CGP_SRC_OUT CGP_SRC_WORK
      export CGP_PART=$p; source $CD/cgp_body.sh ) > "$W/B_${p}_$k.log" 2>&1
    res "B body $p to the preflight (pass $k)" $? 0
  done
  grep -E "config|preflight|STOP|tasks" "$W/B_${p}_2.log" | tail -4
done
# ---- C
cd "$D"
for k in 1 2; do
  $PY -B $CD/cgp.py stage --part hq --out $W/hq/out --work $W/hq/pool/work --price-root $W/hq/pool/prices \
    --src-prices $CGP_SRC_PRICES --src-out $CGP_SRC_OUT --src-work $CGP_SRC_WORK > "$W/C_hq_$k.log" 2>&1; res "C stage hq pass $k" $? 0
  grep "stage hq" "$W/C_hq_$k.log" | head -4
done
grep -q "(0 new copies)" "$W/C_hq_2.log"; res "C stage hq pass 2 copies nothing new (requeue)" $? 0
$PY -B $CD/cgp.py stage --part lq --out $W/lq/out --work $W/lq/pool/work --price-root $W/lq/pool/prices \
  --src-prices $CGP_SRC_PRICES > "$W/C_lq.log" 2>&1; res "C stage lq" $? 0; grep "stage lq" "$W/C_lq.log" | head -3
ls -la $W/hq/pool/work/reference/ 2>&1 | head -4
# ---- D
mkdir -p $W/smoke/out $W/smoke/work $W/smoke/lf $W/smoke/mon $W/smoke/dump
FOC_LASTFIELD=$W/smoke/lf LTJ_MON=$W/smoke/mon LTJ_DUMP=$W/smoke/dump LTJ_JOB=cgh timeout 1200 \
  $PY -B $CD/cgp.py armsmoke --out $W/smoke/out --work $W/smoke/work > "$W/D.log" 2>&1; res "D armsmoke g10p (TGV16, CPU)" $? 0
grep "armsmoke" "$W/D.log" | tail -14
# ---- E
export FOC_LASTFIELD=$W/hq/pool/lastfield LTJ_MON=$W/hq/pool/monitor LTJ_DUMP=$W/hq/pool/dumps
mkdir -p $FOC_LASTFIELD $LTJ_MON $LTJ_DUMP
CMDS=$W/hq/out/state/config.json
run_e() {   # $1 label, $2 task id, $3 cmd index, $4 want, $5 timeout, $6 config
  mapfile -t AV < <($PY -c "import json,sys; t=[x for x in json.load(open(sys.argv[1]))['tasks'] if x['id']==sys.argv[2]][0]; [print(y) for y in t['cmds'][int(sys.argv[3])]]; import shlex; open(sys.argv[4],'w').write(chr(10).join('%s=%s' % (k, shlex.quote(v)) for k, v in t['env'].items()))" "$6" "$2" "$3" "$W/env_$1")
  ( set -a; . "$W/env_$1"; set +a; S5_TEST_STOP_AT_CONTEXT=1 timeout $5 "${AV[@]}" ) > "$W/E_$1.log" 2>&1; g=$?
  [ $g = 124 ] && g=77
  grep -qE "Traceback|REFUSED" "$W/E_$1.log" && g=96
  echo "---- E $1 (rc $g)"; grep -E "ref |done|REACHED|tree check|REFUSED|Traceback|Error|patches|stage" "$W/E_$1.log" | cut -c1-300 | tail -8
  res "E $1" $g "$4"
}
run_e ref_KH ref:KHr_64 0 0 600 $CMDS
run_e arms_KH arms:KHr_64:g10p_plain 0 77 180 $CMDS
run_e cmp_KH_rk4 cmp:KHr_64:rk4 0 77 180 $CMDS
run_e ark3_KH cmp:KHr_64:ark3 0 77 180 $CMDS
run_e cmp_TGV_rk3 cmp:TGVL_64:rk3 0 77 180 $CMDS
export FOC_LASTFIELD=$W/lq/pool/lastfield LTJ_MON=$W/lq/pool/monitor LTJ_DUMP=$W/lq/pool/dumps
mkdir -p $FOC_LASTFIELD $LTJ_MON $LTJ_DUMP
run_e ref_HOT ref:HOT_64 0 77 180 $W/lq/out/state/config.json
run_e setup_SHC setup:SHC_64 0 0 900 $W/lq/out/state/config.json
# ---- F
$PY -B $CD/cgp.py report --part hq --out $W/hq/out --price-root $W/hq/pool/prices > "$W/F.log" 2>&1; res "F report hq (staged rows)" $? 0
tail -2 "$W/F.log"; head -30 $W/hq/out/md/CMP_GAPS_HQ.md 2>/dev/null | cut -c1-250
# ---- G
( export G10P_DRY=1 G10P_OUT=$W/g10plq G10P_SRC_OUT=$LQ_SRC_OUT G10P_SRC_WORK=$LQ_SRC_WORK LTJ_CASE_ROOT=$LQ_CASE_ROOT \
         G10P_PRICE_ROOT=$LQ_PRICES G10P_DRY_TIMEOUT=420; source $D/experiments/S5_3d/g10p_test/code/g10p_lq_body.sh ) > "$W/G.log" 2>&1
res "G low-q probe dry (plan + real TGC path)" $? 0; tail -25 "$W/G.log" | cut -c1-250
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done
n=$(printf '%s\n' "${R[@]}" | grep -c "FAIL$"); echo "== DRY FAILS $n"; [ $n = 0 ]
