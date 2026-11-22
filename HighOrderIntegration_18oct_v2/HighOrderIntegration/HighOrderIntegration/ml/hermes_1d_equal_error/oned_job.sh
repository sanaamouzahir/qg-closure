#!/bin/bash
# oned_job.sh -- ONE ORCD CPU job of the 1-D equal-error lane (spec HERMES_autonomous_equal_error_spec_20261122.md, T4).
#   sbatch --export=ALL,MODE=smoke oned_job.sh      (toys, twin check, mini data / training / replay; ~30 min)
#   sbatch --export=ALL,MODE=main  oned_job.sh      (lock data, arms base/B/C, runs of arms A1d/B/C/E/K1 + the current net replay,
#                                                    P_acc replays, scores, round 2 = best arm x seeds 1, 2)
# Every phase is resumable (DONE markers / per-run meta / model skip); --requeue on.  Reads nothing from /orcd/pool.
#SBATCH -J oned_ee
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:50:00
#SBATCH --requeue
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -D /home/sanaamz/orcd/scratch/oned_ee_20261122
#SBATCH -o logs/oned_%x_%j.out
set -u
R=/home/sanaamz/orcd/scratch/oned_ee_20261122
MODE=${MODE:-smoke}
echo "START $(date -u +%FT%TZ) host $(hostname) job ${SLURM_JOB_ID:-?} mode $MODE cpus ${SLURM_CPUS_PER_TASK:-?}"
cd $R || exit 2
sha256sum -c --quiet STAGE_MANIFEST.sha256 || { echo "STAGE MANIFEST MISMATCH"; exit 2; }
echo "stage manifest OK ($(wc -l < STAGE_MANIFEST.sha256) files)"
source $HOME/envs/oned_mseasmatch/bin/activate   # numpy 2.2.6, scipy 1.13.1, torch 2.4.1 (cpu) = the mseas qg-env versions the references were built with (refcache meta check)
python -c "import numpy, scipy, torch; print(\"env numpy\", numpy.__version__, \"scipy\", scipy.__version__, \"torch\", torch.__version__)"
export PYTHONPATH=$R/pkg PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_MODELS=$R/models HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS=$R/unused_results ONED_COMMIT=$(cat $R/COMMIT_ONED)
unset HOI_LFORM HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP
NC=${SLURM_CPUS_PER_TASK:-8}
C=$R/pkg/HighOrderIntegration/ml/hermes_1d_equal_error
PY="python -B"
EXP=$R/expected; WORK=$R/work; NP=$R/extra/net_price_per_cell.csv; HV3=$EXP/herm_v3_recost.csv; HNEW=$R/extra/herm_runs_ptol3e-10_B19.csv
cd $C
score() {   # score <arm> <out>
  $PY score.py --arm $1 --hermes-runs $2/ptol3e-10_B19/hermes/runs.csv --herm-v3 $HV3 --herm-new $HNEW --net-price $NP --out-dir $2/scores || echo "SCORE FAILED $1"
}
evalarm() {  # evalarm <arm> <net> <gate> <out root> <workers>
  local O=$4/$1
  [ -f $O/RUNS.done ] || { $PY evaluate.py runs --arm $1 --net $2 --gate $3 --work $WORK --expected $EXP --out $4 --workers $5 && touch $O/RUNS.done; }
  score $1 $O
}
paccarm() {  # paccarm <arm> <net> <gate> <out root> <workers> <cells or ''>
  [ -f $4/$1/PACC.done ] || { $PY evaluate.py pacc --arm $1 --net $2 --gate $3 --work $WORK --expected $EXP --out $4 --workers $5 --cells "$6" --rungs-per-cell 3 --max-n 512 --net-price $NP && touch $4/$1/PACC.done; }
}

if [ "$MODE" = smoke ]; then
  O=$R/smoke; mkdir -p $O
  echo "== S1 toy tests (real modules)"; $PY test_oned_arms.py || echo "TOY TESTS FAILED"
  echo "== S1b u0 bits vs the stored references (record only)"; $PY check_u0.py --work $WORK | grep -E "DIFF|SUMMARY"
  echo "== S2 twin check: arm 'prod' (n2_v3_loop1, gate as job 1907271) on F3_sindecay_n1__M256 vs job 1907271"
  $PY evaluate.py runs --arm prod --net n2_v3_loop1 --gate prod --work $WORK --expected $EXP --out $O --workers $NC --cells F3_sindecay_n1__M256
  $PY - <<EOF
import csv
a={r['N']:r for r in csv.DictReader(open('$O/prod/ptol3e-10_B19/hermes/runs.csv'))}
b={r['N']:r for r in csv.DictReader(open('$R/extra/hermes_runs_ptol3e-10_B19.csv')) if r['case_code']=='F3_sindecay_n1__M256'}
bad=0
for N in sorted(a,key=int):
    x,y=a[N],b[N]; same=[k for k in ('C','net_calls','passes_total','steps_fell_back') if x[k]!=y[k]]
    de=abs(float(x['err_rel_l2'])-float(y['err_rel_l2']))/float(y['err_rel_l2'])
    print('TWIN N',N,'C',x['C'],y['C'],'calls',x['net_calls'],y['net_calls'],'err rel diff %.2e'%de,'DIFF '+str(same) if same else 'same counts/C')
    bad+=bool(same)
print('TWIN', 'OK' if not bad else f'{bad} rung(s) differ')
EOF
  echo "== S3 mini lock data"; mkdir -p $O/data
  $PY gen_lock_data.py plan --out $O/data --frac-train 0.002 --frac-val 0.02 --seed 0 | tail -3
  $PY gen_lock_data.py run --out $O/data --workers $NC --per-run 12 --kmax 8 --limit 12
  echo "== S4 mini training (3 epochs)"
  for a in base B C; do $PY train_arms.py $a smoke_$a --data $O/data --epochs 3 --threads 2 2>&1 | grep -E "records|lam|best val|saved|Error|error|skipped" ; done
  echo "== S5 replay (P_acc) prod arm, one cell"; $PY evaluate.py pacc --arm prod --net n2_v3_loop1 --gate prod --work $WORK --expected $EXP --out $O --workers 3 --cells F3_sindecay_n1__M256 --rungs-per-cell 3 --max-n 64 --net-price $NP
  cat $O/prod/pacc_by_run.csv
  echo "== S6 arm with a trained smoke net + gate E, one cell"; $PY evaluate.py runs --arm smokeE --net smoke_base --gate E --work $WORK --expected $EXP --out $O --workers $NC --cells F3_sindecay_n1__M256
  echo "SMOKE END $(date -u +%FT%TZ)"; exit 0
fi

# ------------------------------------------------------------------------------------------------ MAIN
O=$R/main; mkdir -p $O
echo "== M1 lock data (frac-train 0.25, val 1.0)"
[ -f $O/data/plan.json ] || $PY gen_lock_data.py plan --out $O/data --frac-train 0.25 --frac-val 1.0 --seed 0 | tail -3
$PY gen_lock_data.py run --out $O/data --workers $NC --per-run 12 --kmax 8 || echo "M1: some lock runs failed (listed above); training uses the finished ones"
echo "== M2 train base / B / C (seed 0) || replay of the current net"
( $PY train_arms.py base n2L_base_s0 --data $O/data --threads 4 > $O/train_base_s0.log 2>&1 ) &
( $PY train_arms.py B n2L_B_s0 --data $O/data --threads 4 > $O/train_B_s0.log 2>&1 ) &
( $PY train_arms.py C n2L_C_s0 --data $O/data --threads 4 > $O/train_C_s0.log 2>&1 ) &
paccarm cur n2_v3_loop1 prod $O $((NC - 12)) ''
wait
grep -h -E "records|lam|best val|saved|Error" $O/train_*_s0.log
echo "== M3 arm runs (296 HERMES runs each, series ptol3e-10_B19)"
evalarm A1d n2L_base_s0 prod $O $NC
evalarm B n2L_B_s0 prod $O $NC
evalarm C n2L_C_s0 prod $O $NC
evalarm E n2L_base_s0 E $O $NC
evalarm K1 n2L_base_s0 k1 $O $NC
echo "== M4 P_acc replays"
for x in "A1d n2L_base_s0 prod" "B n2L_B_s0 prod" "C n2L_C_s0 prod" "E n2L_base_s0 E" "K1 n2L_base_s0 k1"; do set -- $x; paccarm $1 $2 $3 $O $NC ''; done
echo "== M5 round 2: best arm on SELECT (S_eq, then S_acc; measured price) x seeds 1, 2"
BEST=$($PY - <<EOF
import csv, math, os
best=None
for arm in ('A1d','B','C','E','K1'):
    p='$O/'+arm+'/scores/scores_by_cell.csv'
    if not os.path.isfile(p): continue
    R=[r for r in csv.DictReader(open(p)) if r['role']=='SELECT' and r['net_price']=='meas' and r['S_eq']]
    if len(R)<14: continue
    g=lambda k: math.exp(sum(math.log(float(r[k])) for r in R)/len(R))
    key=(g('S_eq'), g('S_acc') if all(r['S_acc'] for r in R) else 9)
    if best is None or key<best[0]: best=(key,arm)
print(best[1] if best else 'NONE')
EOF
)
echo "round 2 best arm: $BEST"
case $BEST in
  A1d) TR=base; G=prod;; B) TR=B; G=prod;; C) TR=C; G=prod;; E) TR=base; G=E;; K1) TR=base; G=k1;; *) echo "no best arm"; exit 0;;
esac
for s in 1 2; do $PY train_arms.py $TR n2L_${TR}_s$s --data $O/data --threads 4 --seed $s > $O/train_${TR}_s$s.log 2>&1 & done; wait
for s in 1 2; do evalarm ${BEST}_s$s n2L_${TR}_s$s $G $O $NC; paccarm ${BEST}_s$s n2L_${TR}_s$s $G $O $NC ''; done
echo "MAIN END $(date -u +%FT%TZ)"
