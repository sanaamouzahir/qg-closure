#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# pa_cut_job.sh -- Sanaa's cut (9 Dec ~23:00): the 2-D cases other than C0 stop at t = PA_CUT_T (4, the spec's early error
# time).  The pinned campaign trees end every task at pa_spec.T_END = 8 and refuse a test end time inside a job, so this
# wrapper leaves the pinned code untouched: it starts a watcher, then execs the pinned pa_job.slurm (same PID, so the
# USR1 / TERM self-requeue traps are unchanged; a requeue reruns this wrapper and so restarts the watcher).
# Watcher, every 30 s, for every task folder RUN/runs/<case>/<task> of the cases in PA_CASES: once state_t<PA_CUT_T>.npy
# exists (pa_run.save_state: tmp + os.replace, atomic) and there is no end.json, write end.json (status "cut", rc 0:
# pa_run's pool and child skip a task that has end.json) and send TERM to that task's child (pa_run child: rolling
# checkpoint, segment records, rc 75; the pool does not relaunch it in this segment, and later segments skip it).
# Env: as pa_job.slurm (RUN, S5_CODE_ROOT, PA_TREE, PA_PART, PA_PHASES, PA_CASES) + PA_CUT_T.
set -u
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${PA_CASES:?}" "${PA_CUT_T:?}"
TN=$(printf "%g" "$PA_CUT_T" | tr . p)
WL=$RUN/log/cut_watch_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.log
echo "cut watcher start $(date) job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} cases $PA_CASES t_cut $PA_CUT_T" >> $WL
(
  while true; do
    for c in ${PA_CASES//,/ }; do
      for d in $RUN/runs/$c/*/; do
        d=${d%/}; [ -d "$d" ] || continue
        [ -f $d/end.json ] && continue
        [ -f $d/state_t$TN.npy ] || continue
        b=$(basename $d)
        case $b in rung[0-9]) t="herm:$c:${b#rung}" ;; ref_h|ref_h2) t="ref:$c:${b#ref_}" ;; *) continue ;; esac
        u=$(date -u +%FT%TZ)
        printf '{"rc": 0, "status": "cut", "t_cut": %s, "why": "Sanaa ruling 9 Dec ~23:00: cases other than C0 stop at t = %s (spec early error time)", "by": "pa_cut_job.sh watcher", "job": "%s", "seg": "%s", "utc": "%s"}\n' \
          "$PA_CUT_T" "$PA_CUT_T" "${SLURM_JOB_ID:-x}" "${SLURM_RESTART_COUNT:-0}" "$u" > $d/end.json.tmp && mv $d/end.json.tmp $d/end.json
        pkill -TERM -f "pa_run.py child --task $t --out" && r=TERM || r=no_process
        echo "$u $t state_t$TN present -> end.json (cut) + $r" >> $WL
      done
    done
    sleep 30
  done
) &
exec bash $S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206/pa_job.slurm
