#!/bin/bash
# pack_parts.sh -- sourced by ../pack.slurm after its own gates (DRY, MAIN, RUN, TABLE set there; HOME = the trees' base).
# Runs the parts of TABLE (pack_parts.tsv) in order, each by calling the part's OWN job script (its gates + its stages
# script: nothing copied or re-implemented).  No python heredocs (L017).
#   0 verify   every row: tree pinned, DEPLOY_MANIFEST.sha256 sha = the pin, DEPLOY_COMMIT.txt = the commit, every file
#              of the manifest re-checked in place, the entry script listed in the manifest.  Any mismatch, a PENDING
#              row, a CR byte in the table: STOP (exit 4), no part runs.
#   1..n run   a part whose marker $RUN/status/<name>.end exists is SKIPPED (it ended in an earlier run of this job:
#              requeue); otherwise its entry runs in the background (output appended to its usual log) and is waited on.
#              rc 0 -> <name>.end (ok).  rc 4 (a sha-gate STOP: deterministic) -> <name>.end (FAILED, not retried).
#              Any other nonzero rc -> FAILED, logged; the first time it writes <name>.fail.1 and is retried ONCE on the
#              next requeue (transient faults: no GPU, a preemption the part turned into rc 1/5/7); a second failure
#              -> <name>.end.  rc >= 128 (killed by a signal): no marker.  In every case the next part runs.
#              The part resumes inside by its own done markers (finished cells / stages / items are skipped).
# Self-requeue: USR1 (pack.slurm --signal=B:USR1@900) -> scontrol requeue; the parts' own USR1 traps never fire (B: =
# the batch shell only), so exactly one requeue is issued.  TERM (preemption): exit 143 without marking the running part
# (review 1: a part's python may die of the TERM first and the part exit 1 / 7: after a nonzero rc the wrapper waits up
# to 10 s, interruptibly, so a pending TERM is taken before any marker is written).
set -u
SI_NAME=Stable_implicit_ML_augmented_time_integration_scheme
TERMING=""
trap 'echo "== PACK time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none} (ended parts are skipped, the running one resumes)"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
trap 'TERMING=1; echo "== PACK terminated ($(date)): the running part is not marked and resumes on requeue"; exit 143' TERM
# the parts' OUT / input overrides never leak from the submit shell (review 3): each part writes its default run dir,
# which is the table's outdir.  Supervisor trims (N2RT_ARMS, COND3D_SKIP_*) pass through and are printed.
unset FBS_OUT FBS_OLD COND3D_OUT N2RT_OUT
echo "== pass-through switches: N2RT_ARMS=${N2RT_ARMS:-<default>} COND3D_SKIP_CELLS=${COND3D_SKIP_CELLS:-<none>} COND3D_SKIP_NEWTON=${COND3D_SKIP_NEWTON:-<none>}"
ST=$RUN/status
rc=0
NAMES=()
declare -A P_TREE=() P_ENTRY=() P_LOGDIR=() P_LOGNAME=() P_OUT=() P_ENV=()

stop() { echo "== STOP $*"; exit 4; }

verify_tree() {   # name tree commit mansha entry
  local n=$1 tree=$2 commit=$3 msha=$4 entry=$5 t got
  [[ "$commit" =~ ^[0-9a-f]{40}$ ]] || stop "part $n: commit not pinned ($commit)"
  [[ "$msha" =~ ^[0-9a-f]{64}$ ]] || stop "part $n: manifest sha not pinned ($msha)"
  t=$HOME/$tree/$SI_NAME
  [ -f "$t/DEPLOY_MANIFEST.sha256" ] || stop "part $n: $t/DEPLOY_MANIFEST.sha256 missing"
  got=$(sha256sum < "$t/DEPLOY_MANIFEST.sha256" | cut -c1-64)
  [ "$got" = "$msha" ] || stop "part $n: $t/DEPLOY_MANIFEST.sha256 is $got, not $msha"
  [ "$(head -1 "$t/DEPLOY_COMMIT.txt" 2>/dev/null)" = "commit $commit" ] || stop "part $n: $t/DEPLOY_COMMIT.txt is not commit $commit"
  (cd "$t" && sha256sum -c --quiet DEPLOY_MANIFEST.sha256) || stop "part $n: files of $t differ from its manifest"
  cut -c67- "$t/DEPLOY_MANIFEST.sha256" | grep -Fqx -- "$entry" || stop "part $n: $entry is not in $t's manifest"
  echo "== tree ok  $n  $t  commit $commit  manifest $msha  ($(wc -l < "$t/DEPLOY_MANIFEST.sha256") files)"
}

# ---- 0 verify (all rows before any part runs)
[ -f "$TABLE" ] || stop "part table $TABLE missing"
[ "$(LC_ALL=C tr -dc '\r' < "$TABLE" | wc -c)" -eq 0 ] || stop "part table $TABLE has CR bytes (CRLF)"
while read -r name tree commit msha entry logdir logname outdir envs extra || [ -n "${name:-}" ]; do
  case "$name" in ''|'#'*) continue ;; esac
  [ -n "$envs" ] && [ -z "${extra:-}" ] || stop "table row '$name': expected 9 fields"
  [ -z "${P_TREE[$name]:-}" ] || stop "table row '$name': duplicate part name"
  verify_tree "$name" "$tree" "$commit" "$msha" "$entry"
  NAMES+=("$name")
  P_TREE[$name]=$HOME/$tree/$SI_NAME; P_ENTRY[$name]=$entry; P_LOGDIR[$name]=$MAIN/$logdir; P_LOGNAME[$name]=$logname
  P_OUT[$name]=$MAIN/$outdir; P_ENV[$name]=$envs
done < "$TABLE"
[ ${#NAMES[@]} -gt 0 ] || stop "part table $TABLE has no rows"
echo "== parts in order: ${NAMES[*]}"
[ -n "$DRY" ] || mkdir -p "$ST"

# ---- 1..n run
for name in "${NAMES[@]}"; do
  echo "== PART $name  $(date)  out ${P_OUT[$name]}"
  if [ -f "$ST/$name.end" ]; then
    echo "== PART $name: ended in an earlier run (marker $ST/$name.end: $(cat "$ST/$name.end")): skipped"
    continue
  fi
  nfail=$(ls "$ST/$name".fail.* 2>/dev/null | wc -l)
  [ "$nfail" -eq 0 ] || echo "== PART $name: failed in an earlier run ($(cat "$ST/$name".fail.*)): the one retry"
  t=${P_TREE[$name]}
  ENVV=("S5_CODE_ROOT=$t")
  if [ "${P_ENV[$name]}" != "-" ]; then IFS=, read -r -a X < <(printf '%s\n' "${P_ENV[$name]}"); ENVV+=("${X[@]}"); fi
  dir=$(dirname "$t/${P_ENTRY[$name]}")
  if [ -n "$DRY" ]; then
    echo "== PART $name: DRY RUN of (cd $dir && env ${ENVV[*]} bash $t/${P_ENTRY[$name]})  [log would be ${P_LOGDIR[$name]}/${P_LOGNAME[$name]}.<job>.log]"
    (cd "$dir" && env "${ENVV[@]}" bash "$t/${P_ENTRY[$name]}")
    prc=$?
    echo "== PART $name: dry rc=$prc"
    [ $prc -eq 0 ] || rc=1
    continue
  fi
  mkdir -p "${P_LOGDIR[$name]}"
  logf=${P_LOGDIR[$name]}/${P_LOGNAME[$name]}.${SLURM_JOB_ID:-none}.log
  echo "== PART $name: (cd $dir && env ${ENVV[*]} bash $t/${P_ENTRY[$name]}) >> $logf"
  echo "== PACK part $name start $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}" >> "$logf"
  (cd "$dir" && exec env "${ENVV[@]}" bash "$t/${P_ENTRY[$name]}") >> "$logf" 2>&1 &
  p=$!
  wait $p
  prc=$?
  if [ $prc -ne 0 ]; then sleep "${PACK_TERM_GRACE:-10}" & wait $!; fi     # a pending TERM fires here (review 1)
  [ -z "$TERMING" ] || exit 143
  if [ $prc -ge 128 ]; then
    echo "== PART $name: killed by a signal (rc $prc) $(date): NOT marked (resumes on requeue by its own markers); next part runs"
    rc=1
    continue
  fi
  rec="{\"part\": \"$name\", \"rc\": $prc, \"job\": \"${SLURM_JOB_ID:-none}\", \"restarts\": \"${SLURM_RESTART_COUNT:-0}\", \"time\": \"$(date)\"}"
  if [ $prc -eq 0 ]; then echo "$rec" > "$ST/$name.end"; echo "== PART $name: ok $(date)"; continue; fi
  rc=1
  if [ $prc -ne 4 ] && [ "$nfail" -eq 0 ]; then
    echo "$rec" > "$ST/$name.fail.1"
    echo "== PART $name: FAILED rc=$prc $(date) (see $logf): retried once on the next requeue; next part runs"
  else
    echo "$rec" > "$ST/$name.end"
    echo "== PART $name: FAILED rc=$prc $(date) (see $logf; $([ $prc -eq 4 ] && echo 'sha-gate STOP' || echo 'second failure'): not retried -- delete $ST/$name.end to rerun); next part runs"
  fi
done
echo "== pack parts rc=$rc  $(date)"
