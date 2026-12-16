#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
# ildg_gpu.slurm -- in-loop data generation on one L40S: plan (once) -> space (pool quota free >= 1.2 x planned output left, from ~/orcd/.quota; records/tmp/quarantine are links to the pool output, never read at startup) -> starts (each stored lab start loaded and sha-checked against its record; anchor) -> sched census -> select -> sched label -> index -> report.
# Partition / GPU / --time on the sbatch line (mit_normal_gpu, --gres=gpu:l40s:1, 06:00:00 segments).  Resumes by run: finished
# census / label runs are skipped; the scheduler stops at ILDG_BUDGET_S and the job requeues itself on USR1.
# Env: RUN, HH_ROOT, HH_COMMIT, NET, NET_SHA, JOBDIR, CONFIG (the YAML), ILDG_ONLY (optional run-id filter), ILDG_BUDGET_S.
set -u
echo "== ildg START $(date) $(hostname) job ${SLURM_JOB_ID:-none} seg ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${HH_ROOT:?}" "${HH_COMMIT:?}" "${NET:?}" "${NET_SHA:?}" "${JOBDIR:?}" "${CONFIG:?}"
[ "$(cat $HH_ROOT/COMMIT.txt)" = "$HH_COMMIT" ] || { echo "== STOP: herm_hermes checkout != HH_COMMIT"; exit 2; }
[ "$(sha256sum $NET | cut -c1-64)" = "$NET_SHA" ] || { echo "== STOP: network sha256"; exit 2; }
. $JOBDIR/ildg_env.sh
NCPU=${SLURM_CPUS_PER_TASK:-8}; NW=${ILDG_MAXPAR:-6}
T=$(( NCPU / NW )); [ $T -ge 1 ] || T=1
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
export XLA_FLAGS="$XLA_FLAGS --xla_cpu_multi_thread_eigen=false"
echo "== threads per worker $T (CPUs $NCPU, workers $NW); XLA_FLAGS=$XLA_FLAGS"
[ -n "$OMP_NUM_THREADS" ] && [ $(( OMP_NUM_THREADS * NW )) -le $NCPU ] || { echo "== STOP: thread cap $OMP_NUM_THREADS x $NW workers > $NCPU CPUs"; exit 2; }
mkdir -p $RUN/log
if [ ! -f $RUN/PINS.txt ]; then printf "HH_COMMIT %s\nNET %s %s\nCONFIG %s %s\n" $HH_COMMIT $NET $NET_SHA $CONFIG "$(sha256sum $CONFIG | cut -c1-64)" > $RUN/PINS.txt; fi
grep -q "^HH_COMMIT $HH_COMMIT$" $RUN/PINS.txt || { echo "== STOP: RUN pinned to other code"; exit 2; }
trap 'echo "== USR1 $(date): requeue"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $RUN/log/gpu.txt
CARD_GB=${ILDG_CARD_GB:-$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%.1f", $1/1000}')}
echo "== card $CARD_GB GB, max parallel ${ILDG_MAXPAR:-6}"
ONLY=""; for s in ${ILDG_ONLY:-}; do ONLY="$ONLY --only $s"; done
cd $HH_ROOT
if [ ! -f $RUN/EQUIV_OK ]; then
  # phase 0 (14 Dec, coordinator: the lab-norm fix changes stop decisions, so label_equiv is re-proven on this tree): the stored
  # rows of smoke_config.yaml label_equiv (1-D; 2-D and 3-D Newton + Picard-stored), dk 1e-11, e 5e-11; a miss -> RUN/FAILED, exit 4
  $ILDG equiv --config $JOBDIR/smoke_config.yaml --config-dir $HH_ROOT/configs --out-dir $RUN/equiv >> $RUN/log/equiv.log 2>&1
  grep -h "^label_equiv" $RUN/log/equiv.log
  $PY - $RUN/equiv/label_equiv.json <<'PYEOF' || { echo "== PHASE0 FAILED: label_equiv $(date)"; echo "label_equiv" > $RUN/FAILED; exit 4; }
import json, os, sys
p = sys.argv[1]
j = json.load(open(p)) if os.path.exists(p) else {}
rs = j.get("records") or []
dim = lambda c: 1 if c.startswith("oned/") else (2 if c.startswith("twod/") else 3)
st = lambda x: str(x.get("label_rule_stored", ""))
need = [("dims", {dim(x["case"]) for x in rs} == {1, 2, 3}),
        ("2-D newton", any(dim(x["case"]) == 2 and st(x).startswith("newton") for x in rs)),
        ("3-D newton", any(dim(x["case"]) == 3 and st(x).startswith("newton") for x in rs)),
        ("2-D picard", any(dim(x["case"]) == 2 and st(x).startswith("picard") for x in rs)),
        ("all ok", bool(rs) and all(x["ok"] for x in rs) and bool(j.get("ok")))]
for x in rs:
    print("phase0 %dd %s stored %s dk/u %.3e e/u %.3e ok %s" % (dim(x["case"]), x["case"], st(x), x["dk_over_u"], x.get("e_over_u", float("nan")), x["ok"]))
bad = [k for k, v in need if not v]
print("PHASE0", "FAIL " + ", ".join(bad) if bad else "OK")
sys.exit(1 if bad else 0)
PYEOF
  touch $RUN/EQUIV_OK
fi
[ -f $RUN/manifest.json ] || $ILDG plan --config $CONFIG --config-dir $HH_ROOT/configs --out-dir $RUN --network $NET $ONLY --retrain-manifest /orcd/scratch/orcd/010/sanaamz/hermes_retrain/run_1/manifest.csv >> $RUN/log/plan.log 2>&1 || { echo "== STOP: plan"; exit 3; }
for x in records tmp quarantine; do [ -L $RUN/$x ] && readlink $RUN/$x | grep -q "^/orcd/pool/\|^/orcd/scratch/" || { echo "== STOP: $RUN/$x is not a link to the pool output"; exit 2; }; done
$PY -B $JOBDIR/lpt_order.py $RUN || { echo "== STOP: LPT order"; exit 3; }
[ -f $RUN/peaks.json ] || $PY -c "import json;json.dump(json.load(open('$JOBDIR/seed_peaks.json'))['peaks'],open('$RUN/peaks.json','w'),indent=1)" || { echo "== STOP: peak seed"; exit 3; }
echo "== peaks (share = 1.3 x peak, refused below):"; cat $RUN/peaks.json
$ILDG space --out-dir $RUN --quota-file $HOME/orcd/.quota --space ${ILDG_SPACE:-POOL} --factor 1.2 >> $RUN/log/space.log 2>&1 || { echo "== STOP: space"; tail -1 $RUN/log/space.log; exit 3; }
tail -1 $RUN/log/space.log
$ILDG starts --out-dir $RUN $ONLY --anchor-map $JOBDIR/anchor_map.json --starts-map $JOBDIR/lab_starts_map.json >> $RUN/log/starts.log 2>&1 || \
$PY -B $JOBDIR/anchor_scope.py $RUN "${ILDG_ONLY:-}" || { echo "== STOP: starts"; grep -h "^anchor \|FAILED" $RUN/log/starts.log; exit 3; }
echo "== starts done $(date)"; grep -h "^start \|^anchor " $RUN/log/starts.log | tail -40
if [ "${ILDG_FAILFAST:-0}" = 1 ] && [ ! -f $RUN/FAILFAST_OK ]; then
  # fail-fast (3-D, 14 Dec): the 2 shortest 3-D runs of the plan, census + label in their own out-dir (records -> pool), 12 steps
  # each, before any long work; a run with no label, label not ok, 0 records or a nonzero exit -> RUN/FAILED, exit 4 (no requeue)
  FF=$RUN/failfast
  FFR=$($PY -c "import json;rs=[r for r in json.load(open('$RUN/manifest.json'))['runs'] if r['d']==3];rs.sort(key=lambda r:(r['N'] or 10**9,r['run']));print(' '.join(r['run'] for r in rs[:2]))")
  echo "== failfast runs: $FFR $(date)"
  FO=""; for r in $FFR; do FO="$FO --only $r"; done
  ffail() { echo "== FAILFAST FAILED: $1 $(date)"; echo "$1" > $RUN/FAILED; exit 4; }
  [ -f $FF/manifest.json ] || $ILDG plan --config $CONFIG --config-dir $HH_ROOT/configs --out-dir $FF --network $NET $FO --retrain-manifest /orcd/scratch/orcd/010/sanaamz/hermes_retrain/run_1/manifest.csv >> $RUN/log/ff_plan.log 2>&1 || ffail "plan"
  $ILDG starts --out-dir $FF $FO --anchor-map $JOBDIR/anchor_map.json --starts-map $JOBDIR/lab_starts_map.json >> $FF/ff_starts.log 2>&1 || { mkdir -p $FF/log; cp $FF/ff_starts.log $FF/log/starts.log; $PY -B $JOBDIR/anchor_scope.py $FF "$FFR"; } || ffail "starts"
  for r in $FFR; do
    $ILDG census --out-dir $FF --network $NET --run $r --max-steps 12 --starts-map $JOBDIR/lab_starts_map.json >> $RUN/log/ff_census.log 2>&1 || ffail "census $r"
  done
  $ILDG select --out-dir $FF >> $RUN/log/ff_select.log 2>&1 || ffail "select"
  for r in $FFR; do
    $ILDG label --out-dir $FF --network $NET --run $r --max-steps 12 --starts-map $JOBDIR/lab_starts_map.json >> $RUN/log/ff_label.log 2>&1 || ffail "label $r (exit)"
    $PY -c "import json,sys;j=json.load(open('$FF/label/$r.json'));print('failfast label',j['run']['run'],j['status'],'ok',j['ok'],'records',j['n_records'],'refused',j['n_refused']);sys.exit(0 if j['ok'] and j['n_records']>0 and j['n_refused']==0 else 1)" || ffail "label $r (not ok / no records)"
  done
  date > $RUN/FAILFAST_OK; echo "== failfast OK $(date)"
fi
B="--budget-s ${ILDG_BUDGET_S:-18000}"
$ILDG sched --phase census --out-dir $RUN --network $NET --card-gb $CARD_GB --max-parallel ${ILDG_MAXPAR:-6} $B $ONLY --starts-map $JOBDIR/lab_starts_map.json >> $RUN/log/sched_census.log 2>&1 & wait $!
rc=$?; echo "== census sched rc $rc $(date)"; [ $rc = 6 ] && { scontrol requeue $SLURM_JOB_ID; exit 0; }
$ILDG select --out-dir $RUN >> $RUN/log/select.log 2>&1 || { echo "== STOP: select"; exit 3; }
$ILDG sched --phase label --out-dir $RUN --network $NET --card-gb $CARD_GB --max-parallel ${ILDG_MAXPAR:-6} $B $ONLY --starts-map $JOBDIR/lab_starts_map.json >> $RUN/log/sched_label.log 2>&1 & wait $!
rc=$?; echo "== label sched rc $rc $(date)"; [ $rc = 6 ] && { scontrol requeue $SLURM_JOB_ID; exit 0; }
$ILDG index --out-dir $RUN >> $RUN/log/index.log 2>&1
$ILDG report --out-dir $RUN >> $RUN/log/report.log 2>&1
$PY -B $JOBDIR/failed_tasks.py $RUN; frc=$?
echo "== ildg END $(date) failed-tasks rc $frc"
exit $frc
