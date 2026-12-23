#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=05:50:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# ptm_job.slurm -- ONE job = the 2-D price-table job + the TGV training-case comparator job (Sanaa 23 Dec).  ADDITIVE:
# both jobs run UNCHANGED, each from its own deployed tree, as child bash processes of this script:
#   [1] pp  PP_ROOT/.../paa_price_tables_20261222/pp_job.slurm  OUT=PP_OUT  PP_TREE  -- FIRST, ALONE on the card
#   [2] tc  TC_ROOT/.../tgv_train_cmp_20261222/tc_job.slurm     OUT=TC_OUT  TC_TREE  -- its own phases + markers
# Their #SBATCH lines are comments here; THIS header rules: mit_normal_gpu max is 6:00, so 5:50 segments + requeue
# (USR1 600 s before the limit).  Resume: [1] is skipped when its own outputs say done (ptm_state.py pp-decide:
# 7/7 tables complete + check ok + TABLES_SHA256.txt) or when it failed once (M_OUT/done/pp_phase.json, final);
# inside a rerun pp_table.py skips every complete table, so a finished case is never timed again.  [2] always runs
# (tc_job.py skips its done phases and finished run records).  [1] always precedes [2] in a segment, so nothing else
# of this job is on the card while a table is timed (pp_table.py also checks nvidia-smi before jax and at the end).
# Signals: USR1/TERM in [1] -> the pp process group TERMed (a cut case wrote nothing), requeue; in [2] -> forwarded
# to tc_job.slurm, whose own stop_requeue stops tc_job.py and requeues.
# Env (submit_ptm.sh, --export=ALL, no commas): M_OUT M_ROOT M_TREE  PP_OUT PP_ROOT PP_TREE  TC_OUT TC_ROOT TC_TREE.
# PTM_PLAN_ONLY=1: gates + the phase order and every skip decision printed, nothing run, nothing written (laptop test).
set -u
echo "== ptm_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${M_OUT:?}" "${M_ROOT:?}" "${M_TREE:?}" "${PP_OUT:?}" "${PP_ROOT:?}" "${PP_TREE:?}" "${TC_OUT:?}" "${TC_ROOT:?}" "${TC_TREE:?}"
SCR=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm
D=experiments/S5_3d
MK=$M_ROOT/$D/pp_tc_merged_20261223
PPJ=$PP_ROOT/$D/paa_price_tables_20261222/pp_job.slurm
TCJ=$TC_ROOT/$D/tgv_train_cmp_20261222/tc_job.slurm
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
PLAN=${PTM_PLAN_ONLY:-0}
[ "$PLAN" = 1 ] && PY=${PTM_PY:-$PY}
# ---- gate 1: output roots = the two separate jobs' own (submit_pp.sh / submit_tc.sh), never the pool
if [ "$PLAN" != 1 ]; then
  [ "$PP_OUT" = "$SCR/paa_price_tables_1" ] || { echo "== STOP: PP_OUT $PP_OUT != $SCR/paa_price_tables_1"; exit 2; }
  [ "$TC_OUT" = "$SCR/tgv_train_cmp_1" ] || { echo "== STOP: TC_OUT $TC_OUT != $SCR/tgv_train_cmp_1"; exit 2; }
  case "$M_OUT" in "$SCR"/pp_tc_merged_?*) ;; *) echo "== STOP: M_OUT not $SCR/pp_tc_merged_*"; exit 2 ;; esac
fi
# ---- gate 2: the three tree stamps, the forbidden trees, the drivers
for t in "$M_TREE" "$PP_TREE" "$TC_TREE"; do
  case "${t:0:8}" in f1d3ff06|51c6b5e8|b0392e78|61729164|3f3fd734) echo "== STOP: tree $t is on the never-submit list"; exit 2 ;; esac
done
[ "$(head -1 "$M_ROOT/COMMIT.txt")" = "commit $M_TREE" ] || { echo "== STOP: $M_ROOT/COMMIT.txt != commit $M_TREE"; exit 2; }
[ "$(head -1 "$PP_ROOT/COMMIT.txt")" = "commit $PP_TREE" ] || { echo "== STOP: $PP_ROOT/COMMIT.txt != commit $PP_TREE"; exit 2; }
[ "$(head -1 "$TC_ROOT/COMMIT.txt")" = "commit $TC_TREE" ] || { echo "== STOP: $TC_ROOT/COMMIT.txt != commit $TC_TREE"; exit 2; }
[ -f "$PPJ" ] && [ -f "$TCJ" ] && [ -f "$MK/ptm_state.py" ] || { echo "== STOP: a driver is missing"; exit 2; }
if [ "$PLAN" = 1 ]; then
  echo "== PLAN MODE: gates passed; trees m $M_TREE pp $PP_TREE tc $TC_TREE"
  echo "== [1] pp: env OUT=$PP_OUT S5_CODE_ROOT=$PP_ROOT PP_TREE bash $PPJ  (setsid; stdout >> $PP_OUT/slurm-<job>.out)"
  echo "== [2] tc: env OUT=$TC_OUT S5_CODE_ROOT=$TC_ROOT TC_TREE bash $TCJ  (stdout >> $TC_OUT/slurm-<job>.out)"
  $PY -B "$MK/ptm_state.py" plan --m-out "$M_OUT" --pp-out "$PP_OUT" --tc-out "$TC_OUT"; exit $?
fi
mkdir -p "$M_OUT/log" "$M_OUT/done" "$PP_OUT" "$TC_OUT" || { echo "== STOP: mkdir"; exit 2; }
# ---- provenance: first segment writes both tree shas + the sha256 of every file of the 3 folders; later ones check
$PY -B "$MK/ptm_state.py" stamp --m-out "$M_OUT" --root-m "$M_ROOT" --root-pp "$PP_ROOT" --root-tc "$TC_ROOT" \
    --tree-m "$M_TREE" --tree-pp "$PP_TREE" --tree-tc "$TC_TREE" || { echo "== STOP: provenance stamp"; exit 2; }
echo "ptm job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date -u +%FT%TZ) m $M_TREE pp $PP_TREE tc $TC_TREE" >> "$M_OUT/log/provenance.txt"
J=${SLURM_JOB_ID:-x}
PH=""; CH=""
requeue_exit() {
  scontrol requeue "${SLURM_JOB_ID:-x}" 2>/dev/null || echo "== requeue refused (already requeued?)"
  exit 0
}
on_sig() {
  echo "== $1 $(date) in phase '${PH:-none}'"; trap "" USR1 TERM
  if [ "$PH" = pp ] && [ -n "$CH" ]; then
    kill -TERM -- -"$CH" 2>/dev/null || kill -TERM "$CH" 2>/dev/null
    for i in $(seq 90); do kill -0 "$CH" 2>/dev/null || break; sleep 1; done
    kill -KILL -- -"$CH" 2>/dev/null
    echo "== pp stopped after ${i}s: the case being timed wrote nothing and is timed again next segment"
    requeue_exit
  elif [ "$PH" = tc ] && [ -n "$CH" ]; then
    kill -"$1" "$CH" 2>/dev/null                       # tc_job.slurm's own trap: stop tc_job.py, scontrol requeue
    for i in $(seq 150); do kill -0 "$CH" 2>/dev/null || break; sleep 1; done
    echo "== tc_job.slurm ended after ${i}s"
    requeue_exit
  fi
  requeue_exit
}
trap "on_sig USR1" USR1
trap "on_sig TERM" TERM
# ---- [1] price tables, ALONE, first
cd "$PP_ROOT"
$PY -B "$MK/ptm_state.py" pp-decide --m-out "$M_OUT" --pp-out "$PP_OUT"; d=$?
if [ $d = 10 ]; then
  echo "== [1] pp START $(date)"
  setsid env -u TC_TREE OUT="$PP_OUT" S5_CODE_ROOT="$PP_ROOT" PP_TREE="$PP_TREE" bash "$PPJ" >> "$PP_OUT/slurm-$J.out" 2>&1 &
  CH=$!; PH=pp; wait $CH; rc=$?; PH=""
  kill -TERM -- -"$CH" 2>/dev/null; CH=""                # stragglers of the pp group (its nvidia-smi monitor)
  echo "== [1] pp END rc $rc $(date) ($PP_OUT/slurm-$J.out)"
  $PY -B "$MK/ptm_state.py" pp-mark --m-out "$M_OUT" --pp-out "$PP_OUT" --rc $rc
elif [ $d != 0 ]; then
  echo "== STOP: pp-decide rc $d"; exit 2
fi
# ---- [2] TGV comparator (tc_job.slurm resumes from its own markers)
cd "$TC_ROOT"
echo "== [2] tc START $(date)"
env -u PP_TREE OUT="$TC_OUT" S5_CODE_ROOT="$TC_ROOT" TC_TREE="$TC_TREE" bash "$TCJ" >> "$TC_OUT/slurm-$J.out" 2>&1 &
CH=$!; PH=tc; wait $CH; rc=$?; PH=""; CH=""
echo "== [2] tc END rc $rc $(date) ($TC_OUT/slurm-$J.out)"
$PY -B "$MK/ptm_state.py" plan --m-out "$M_OUT" --pp-out "$PP_OUT" --tc-out "$TC_OUT"
echo "== ptm_job END rc $rc $(date)"
exit $rc
