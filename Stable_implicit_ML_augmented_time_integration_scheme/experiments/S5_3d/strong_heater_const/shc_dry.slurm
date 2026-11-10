#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --exclude=node3006,node4207
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -J shc_dry
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/strong_heater_const/dry/shc_dry.%j.log
# CPU dry run of the SHC job (constant-density strong heater SHC_64; LOG.md).  No GPU.  Every stage is idempotent under a
# requeue (W is keyed on the job id; setup / ref / arms / comparators reuse their records).
#   sbatch -o /orcd/pool/005/sanaamz/S5_3d/strong_heater_const/dry/shc_dry.%j.log --export=ALL,S5_CODE_ROOT=<tree> shc_dry.slurm
#   A  the scheduler on a simulated card (lean_two_jobs/code/ltj_drytest.py, case-independent)
#   B  the job body (shc_body.sh) to the preflight: the tree gates, the SHC config, the preflight (rc 0); and the body
#      REFUSING an oversubscribed budget (LTJ_BUDGET 0.95 -> rc 4)
#   D  `setup SHC_64` with LJC_DRY=1 on CPU: real JAX-Fluids u(0), h_RK3, window, rung table, heater check, IC numbers
#   E  shc.py fluxcheck: smooth flux + spos sigma 0.5 on the REAL f of SHC_64 at u(0): finite f, min rho / p, theta<1
#   L  RECORD ONLY (review M1): shc.py lamprobe on a REAL setup (full window, own case root): smooth flux + spos, the
#      48 h_RK3 warm-up and RK3 h/4 over the window with the probe; lambda_max(J) at u0 / end of warm-up / mid / T;
#      lambda h/2, h/4, h/8 vs RK3's 2.51 (does the reference's h/2 leg stay stable as the heater raises T?)
#   S  (cheap) g1s armsmoke on TGV16 for g10s_plain (injected fallbacks: pieces, stop kinds, e_ref sources) + g10_plain
#   G  a SMALL REAL RUN of SHC_64 through the job's own entry points: a real (non-dry) setup into a dry case root, the
#      window shrunk by shc.py drywindow (dry only, recorded), the L40S-rule price table on CPU, the real ref (checkpoints
#      every 8 steps), the real arms entry point for g10_plain AND g10s_plain, one RK3 / RK4 / ARK3 / ARK4 comparator
#      entry point each (both norms), the real report
#   H  shc.py checktable: every quantity claimed recorded -> PRESENT / ABSENT / NOT EXERCISED; exit 1 on ABSENT
# Knobs: SHC_DRY_W (8), SHC_DRY_RUNGS (4,3), SHC_DRY_PRICES (1), SHC_DRY_SKIP (stages to skip, e.g. "A S").
set -u
D=${S5_CODE_ROOT:?}
SD=$D/experiments/S5_3d/strong_heater_const
LD=$D/experiments/S5_3d/lean_two_jobs
GD=$D/experiments/S5_3d/g10_stop_fix
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
DRY=/orcd/pool/005/sanaamz/S5_3d/strong_heater_const/dry
W=$DRY/w_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== SHC dry run on $(hostname) $(date), restarts ${SLURM_RESTART_COUNT:-0}, tree $D ($(head -1 $D/DEPLOY_COMMIT.txt)), work $W"
( cd "$SD/code" && sha256sum -c SHC_MANIFEST.sha256 ) | tail -8
R=()
res() { R+=("$1 rc $2 (want $3) $([ "$2" = "$3" ] && echo OK || echo FAIL)"); echo "== RESULT $1 rc $2 want $3  $(date +%T)"; }
skip() { case " ${SHC_DRY_SKIP:-} " in *" $1 "*) return 0;; esac; return 1; }
tree_ok() { grep -q "\[ltj\] tree check: OK" "$1" || echo 91; }
# ---- A
if ! skip A; then cd "$LD/code"; $PY -B ltj_drytest.py "$W/A" > $W/A.log 2>&1; res "A scheduler sim suite (ltj_drytest)" $? 0; tail -3 $W/A.log; fi
# ---- B
if ! skip B; then
  env SHC_OUT=$W/B/out SHC_POOL=$W/B/pool LTJ_NO_GPU_CHECK=1 SHC_STOP_AFTER_PREFLIGHT=1 LTJ_SIM_DIR=$W/B/sim \
      bash $SD/code/shc_body.sh > $W/B.log 2>&1; res "B body to preflight" $? 0; tail -4 $W/B.log
  $PY -B -c "import json,sys; c=json.load(open(sys.argv[1])); [print('   task %-22s %-11s deps %s  LTJ_JOB %s' % (t['id'], t['type'], t['deps'], t['env'].get('LTJ_JOB'))) for t in c['tasks']]" $W/B/out/state/config.json
  env SHC_OUT=$W/Bx/out SHC_POOL=$W/Bx/pool LTJ_NO_GPU_CHECK=1 SHC_STOP_AFTER_PREFLIGHT=1 LTJ_SIM_DIR=$W/Bx/sim LTJ_BUDGET=0.95 \
      bash $SD/code/shc_body.sh > $W/Bx.log 2>&1; res "B body refuses budget 0.95" $? 4
fi
# ---- CPU jax environment (the body's numerics settings)
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=3
SHC="$PY -B $SD/code/shc.py"
cd "$D"
REQ=""
# ---- D
if ! skip D; then
  LJC_DRY=1 LTJ_CASE_ROOT=$W/D/cases $SHC setup --case SHC_64 > $W/D.log 2>&1; res "D setup SHC_64 (CPU, LJC_DRY)" $? 0
  grep -E "\[ljc|REFUSED|Error" $W/D.log | tail -30; REQ="$REQ,D"
fi
# ---- E
if ! skip E; then
  LTJ_CASE_ROOT=$W/E/cases $SHC fluxcheck --root $W/E/fc > $W/E.log 2>&1; g=$?; [ $g = 0 ] && g=$(tree_ok $W/E.log || true); g=${g:-0}
  res "E fluxcheck SHC_64 (smooth flux + spos sigma 0.5, real f at u(0))" $g 0; grep -E "fluxcheck|REFUSED|Error|tree check" $W/E.log | tail -5
  REQ="$REQ,E"
fi
# ---- L (record only, early: its answer decides whether the reference's h/2 leg survives the heated core)
if ! skip L; then
  LTJ_CASE_ROOT=$W/L/cases $SHC setup --case SHC_64 > $W/L0_setup.log 2>&1; res "L0 real setup SHC_64 (own case root, full window)" $? 0
  grep -E "\[ljc" $W/L0_setup.log | tail -8
  LTJ_CASE_ROOT=$W/L/cases $SHC lamprobe --case SHC_64 --root $W/L > $W/L.log 2>&1; res "L lamprobe (record only)" $? 0
  grep -E "lamprobe|REFUSED|Error" $W/L.log | tail -10; REQ="$REQ,L"
fi
# ---- S (cheap): pieces / stop kinds / e_ref sources of g10s on TGV16 (the low-q tiny SHC run has no fallback)
if ! skip S; then
  for arm in g10s_plain g10_plain; do
    LTJ_JOB=2 FOC_LASTFIELD=$W/S/lf LTJ_MON=$W/S/mon LTJ_DUMP=$W/S/dump $PY -B $GD/code/g1s.py armsmoke --out $W/S/o --work $W/S/w --arm $arm > $W/S_$arm.log 2>&1
    g=$?; [ $g = 0 ] && g=$(tree_ok $W/S_$arm.log || true); g=${g:-0}
    res "S g1s armsmoke $arm (TGV16)" $g 0; grep -E "armsmoke" $W/S_$arm.log | tail -12
  done
fi
# ---- G: the small real run of SHC_64
if ! skip G; then
  export LTJ_CASE_ROOT=$W/G/cases FOC_LASTFIELD=$W/G/lf LTJ_MON=$W/G/mon LTJ_DUMP=$W/G/dump
  O=$W/G/out; WK=$W/G/work; PR=$W/G/prices; mkdir -p $O/log $WK $PR $W/G/stock
  $SHC setup --case SHC_64 > $W/G0_setup.log 2>&1; res "G0 real setup SHC_64 (CPU, into the dry case root)" $? 0
  grep -E "\[ljc" $W/G0_setup.log | tail -30
  SHC_DRY=1 $SHC drywindow --case-root $LTJ_CASE_ROOT --window ${SHC_DRY_W:-8} --rungs ${SHC_DRY_RUNGS:-4,3} > $W/G1.log 2>&1
  res "G1 drywindow (dry only, recorded under dry_override)" $? 0; cat $W/G1.log
  if [ "${SHC_DRY_PRICES:-1}" = 1 ]; then
    $SHC prices --case SHC_64 --price-root $PR > $W/G2_prices.log 2>&1; res "G2 prices SHC_64 (CPU table)" $? 0; tail -3 $W/G2_prices.log
  fi
  LTJ_REF_CKPT_STEPS=8 $SHC ref --out $O --work $WK --case SHC_64 --stock-work $W/G/stock > $W/G3_ref.log 2>&1; g=$?
  [ $g = 0 ] && g=$(tree_ok $W/G3_ref.log || true); g=${g:-0}
  res "G3 ref SHC_64 (warm-up 48 h_RK3, h/4 h/8 h/2, checkpoints every 8 steps)" $g 0; grep -E "ref |checkpoint|REFUSED|WARN|tree check" $W/G3_ref.log | tail -12
  for arm in g10_plain g10s_plain; do
    $SHC arms --out $O --work $WK --case SHC_64 --arm $arm --rungs auto --window-h auto > $W/G4_$arm.log 2>&1; g=$?
    [ $g = 0 ] && g=$(tree_ok $W/G4_$arm.log || true); g=${g:-0}
    res "G4 arms $arm (real entry point, rungs + window from the record)" $g 0; grep -E "SHC_64|patches|REFUSED|Error|tree check" $W/G4_$arm.log | tail -8
  done
  for s in rk3 rk4 ark4; do
    for n in rel_l2 scheme; do
      $SHC cmp --out $O --work $WK --case SHC_64 --scheme $s --variant cold --norm $n > $W/G5_${s}_$n.log 2>&1; g=$?
      [ $g = 0 ] && g=$(tree_ok $W/G5_${s}_$n.log || true); g=${g:-0}
      res "G5 cmp $s $n" $g 0; grep -E "N\*|stability|STOPPED|REFUSED|Error" $W/G5_${s}_$n.log | tail -6
    done
  done
  for n in rel_l2 scheme; do
    $SHC ark3 --out $O --work $WK --case SHC_64 --allow-ark3 --window-h auto --norm $n --ark3-variant cold --arm-prefix g10_,g10s_ > $W/G5_ark3_$n.log 2>&1; g=$?
    [ $g = 0 ] && g=$(tree_ok $W/G5_ark3_$n.log || true); g=${g:-0}
    res "G5 ark3 $n (--arm-prefix g10_,g10s_)" $g 0; grep -E "ARK3 N\*|ARK3|REFUSED|Error" $W/G5_ark3_$n.log | tail -6
  done
  $SHC report --out $O --price-root $PR --work $WK > $W/G6_report.log 2>&1; rr=$?
  echo "== G6 report rc $rr (record: check failures such as 'no identity record' are expected on CPU; H checks the md files)"
  tail -6 $W/G6_report.log; head -40 $O/md/SHC_BOTH_ARMS.md 2>/dev/null
  REQ="$REQ,G"
fi
# ---- H: the triple check
PRARG=""; [ "${SHC_DRY_PRICES:-1}" = 1 ] && PRARG="--price-root $W/G/prices"     # no price stage: cost rows NOT EXERCISED
$SHC checktable --dry-root $W --out $W/G/out --case-root $W/G/cases $PRARG --setup-dry-root $W/D/cases \
  --fluxcheck-root $W/E/fc --lamprobe-root $W/L --require "${REQ#,}" > $W/H.log 2>&1; res "H checktable (no ABSENT among the run stages ${REQ#,})" $? 0
cat $W/H.log
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done
