#!/bin/bash
# test_pack.sh -- laptop toy harness for pack_parts.sh (no GPU, no ssh, no Slurm): fake trees (manifest + commit stamp) with
# fake two-stage entry scripts, a fake scontrol.  Proves: bash -n, table/gate stamp, order, independence on failure
# (rc 1 and gate-style rc 4), resume across requeue (ended parts skipped, the interrupted part resumes its own stages),
# the USR1 self-requeue, tree verification STOPs (tampered file, manifest pin, commit, unpinned row), dry run writes nothing.
#   bash test_pack.sh [scratch dir]          exit 0 = all pass
set -u
CODE=$(cd "$(dirname "$0")" && pwd)
PARTS=$CODE/pack_parts.sh
W=${1:-$(mktemp -d)}
NPASS=0; NFAIL=0
ok() { NPASS=$((NPASS + 1)); echo "PASS $1"; }
bad() { NFAIL=$((NFAIL + 1)); echo "FAIL $1"; }
expect() { if eval "$2"; then ok "$1"; else bad "$1  [$2]"; fi; }

for f in "$CODE/pack_parts.sh" "$CODE/../pack.slurm" "$0"; do
  bash -n "$f" && ok "bash -n $(basename "$f")" || bad "bash -n $f"
done
PY=$(command -v python || command -v python3)
"$PY" -B "$CODE/pack_stamp.py" --check >/dev/null && ok "pack.slurm gate lines = files" || bad "pack_stamp --check"

C1=1111111111111111111111111111111111111111; C2=2222222222222222222222222222222222222222; C3=3333333333333333333333333333333333333333
SI=Stable_implicit_ML_augmented_time_integration_scheme

setup() {   # fresh HOME with three fake trees + table
  rm -rf "$W/h" "$W/state" "$W/bin"; mkdir -p "$W/h" "$W/state" "$W/bin"
  H=$W/h; MAIN=$H/$SI; RUN=$MAIN/experiments/S5_3d/pack_fbs_n2rt/run_20261101; ORDER=$W/order.txt; : > "$ORDER"
  printf '%s\n' '#!/bin/bash' 'echo "scontrol $*" >> "$ORDER"' > "$W/bin/scontrol"; chmod +x "$W/bin/scontrol"
  TABLE=$W/table.tsv; : > "$TABLE"; echo "# test table" >> "$TABLE"
  for pc in "fbs $C1" "cond3d $C2" "n2rt $C3"; do
    set -- $pc; n=$1; c=$2; t=$H/s5_trees/${c:0:8}/$SI; mkdir -p "$t/experiments/$n"
    printf '%s\n' '#!/bin/bash' \
      'n=$(basename "$(dirname "$0")"); v=MODE_$n; m=${!v:-ok}' \
      'echo "$n run root=$S5_CODE_ROOT pwd=$(basename "$(pwd)") dry=${DRYRUN:-} x=${FAKE_X:-} out=${N2RT_OUT:-unset}" >> "$ORDER"' \
      'S=$STATE/$n; mkdir -p "$S"' \
      'if [ -f "$S/s1.ok" ]; then echo "$n s1 skip" >> "$ORDER"; else echo "$n s1" >> "$ORDER"; touch "$S/s1.ok"; fi' \
      'case "$m" in fail) exit 1 ;; gate) exit 4 ;; sig) kill -TERM $$ ;; sleep) sleep 6 ;; childterm) sleep 30 & echo $! > "$STATE/$n.cpid"; wait $! || exit 7 ;; esac' \
      'echo "$n s2" >> "$ORDER"; echo "stdout of $n"; exit 0' > "$t/experiments/$n/fake.slurm"
    printf 'commit %s\nbuilt_utc x\nfiles 1\n' "$c" > "$t/DEPLOY_COMMIT.txt"
    (cd "$t" && sha256sum experiments/$n/fake.slurm DEPLOY_COMMIT.txt > DEPLOY_MANIFEST.sha256)
    ms=$(sha256sum < "$t/DEPLOY_MANIFEST.sha256" | cut -c1-64)
    envc=-; [ "$n" = cond3d ] && envc=FAKE_X=7,FAKE_Y=8
    echo "$n s5_trees/${c:0:8} $c $ms experiments/$n/fake.slurm experiments/$n/log $n experiments/$n/run $envc" >> "$TABLE"
  done
}
drive() {   # run pack_parts.sh as pack.slurm sources it; extra env as args
  env HOME="$H" MAIN="$MAIN" RUN="$RUN" TABLE="$TABLE" DRY="${DRYV:-}" DRYRUN="${DRYV:-}" ORDER="$ORDER" STATE="$W/state" \
      SLURM_JOB_ID=4242 PACK_TERM_GRACE="${GRACE:-0}" PIDF="$W/pid" PATH="$W/bin:$PATH" "$@" bash -c 'echo $$ > "$PIDF"; source "$1"; exit $rc' _ "$PARTS" > "$W/wrap.txt" 2>&1
}
runs() { grep -c " run root=" "$ORDER"; }

# 1 all ok: order, env, cwd, logs, markers
setup; drive; r=$?
expect "all ok: rc 0" "[ $r -eq 0 ]"
expect "order fbs, cond3d, n2rt" "[ \"\$(grep ' run root=' $ORDER | cut -d' ' -f1 | tr '\n' ' ')\" = 'fbs cond3d n2rt ' ]"
expect "S5_CODE_ROOT = each part's tree" "grep -q 'fbs run root=$H/s5_trees/11111111/$SI ' $ORDER && grep -q 'n2rt run root=$H/s5_trees/33333333/$SI ' $ORDER"
expect "run from the entry's dir" "grep -q 'cond3d run .* pwd=cond3d ' $ORDER"
expect "table env reaches its part only" "grep -q 'cond3d run .* x=7' $ORDER && grep -q 'n2rt run .* x= out=' $ORDER"
expect "part log in its usual dir" "grep -q 'stdout of n2rt' $MAIN/experiments/n2rt/log/n2rt.4242.log"
expect "3 end markers, rc 0" "[ \$(cat $RUN/status/*.end | grep -c '\"rc\": 0') -eq 3 ]"

# 2 failure in part 1 (rc 1: retried once) and part 2 (gate STOP rc 4: final): the others still run
setup; drive MODE_fbs=fail MODE_cond3d=gate; r=$?
expect "failures: wrapper rc 1" "[ $r -eq 1 ]"
expect "failures: all 3 parts ran" "[ \$(runs) -eq 3 ] && grep -q 'n2rt s2' $ORDER"
expect "failures: rc 1 -> fail.1 (no end), rc 4 -> end" "grep -q '\"rc\": 1' $RUN/status/fbs.fail.1 && [ ! -f $RUN/status/fbs.end ] && grep -q '\"rc\": 4' $RUN/status/cond3d.end"
expect "failures: logged" "grep -q 'PART fbs: FAILED rc=1' $W/wrap.txt && grep -q 'PART cond3d: FAILED rc=4' $W/wrap.txt"
: > "$ORDER"; drive MODE_fbs=fail; r=$?
expect "requeue: the rc-1 part retried once, the others skipped" "[ \"\$(grep ' run root=' $ORDER | cut -d' ' -f1)\" = fbs ] && grep -q 'the one retry' $W/wrap.txt"
expect "second failure -> end marker" "[ -f $RUN/status/fbs.end ] && grep -q 'second failure' $W/wrap.txt"
: > "$ORDER"; drive; r=$?
expect "requeue after ended parts: nothing reruns" "[ \$(runs) -eq 0 ] && [ $r -eq 0 ]"

# 2b a part retried once that then succeeds: end rc 0
setup; drive MODE_n2rt=fail; drive; r=$?
expect "retry heals: n2rt end rc 0" "grep -q '\"rc\": 0' $RUN/status/n2rt.end && [ $r -eq 0 ]"

# 2c preemption race (review 1): the part's child dies of TERM first, the part exits 7, then the wrapper gets TERM
setup; GRACE=5 drive MODE_n2rt=childterm & dp=$!
for i in $(seq 1 50); do [ -f "$W/state/n2rt.cpid" ] && break; sleep 0.2; done
CP=$(cat "$W/state/n2rt.cpid"); WP=$(cat "$W/pid"); kill -TERM "$CP"; sleep 1; kill -TERM "$WP"; wait $dp; r=$?
expect "race: wrapper exits 143" "[ $r -eq 143 ]"
expect "race: the preempted part is NOT marked (no end, no fail)" "[ ! -f $RUN/status/n2rt.end ] && ! ls $RUN/status/n2rt.fail.* >/dev/null 2>&1"

# 2d table robustness and env leak
setup; sed -i 's/$/\r/' "$TABLE"; drive; r=$?
expect "CRLF table: STOP 4, nothing ran" "[ $r -eq 4 ] && [ \$(runs) -eq 0 ] && grep -q 'CR bytes' $W/wrap.txt"
setup; printf '%s' "$(cat "$TABLE")" > "$TABLE.x"; mv "$TABLE.x" "$TABLE"; drive; r=$?
expect "no final newline: last row still runs" "[ $r -eq 0 ] && grep -q 'n2rt s2' $ORDER"
setup; drive N2RT_OUT=/leak; r=$?
expect "submit-shell OUT override does not reach a part" "! grep -q 'out=/leak' $ORDER && grep -q 'n2rt run .* out=unset' $ORDER"

# 3 resume across requeue: part 2 killed by a signal mid-run (not marked), next part runs; requeue resumes part 2 only
setup; drive MODE_cond3d=sig; r=$?
expect "signal: cond3d not marked, n2rt ran" "[ ! -f $RUN/status/cond3d.end ] && [ -f $RUN/status/n2rt.end ] && grep -q 'n2rt s2' $ORDER"
expect "signal: logged as killed" "grep -q 'PART cond3d: killed by a signal' $W/wrap.txt"
: > "$ORDER"; drive; r=$?
expect "requeue: only cond3d reruns" "[ \"\$(grep ' run root=' $ORDER | cut -d' ' -f1)\" = cond3d ] && [ $r -eq 0 ]"
expect "requeue: cond3d resumes (stage 1 skipped, stage 2 done)" "grep -q 'cond3d s1 skip' $ORDER && grep -q 'cond3d s2' $ORDER"
expect "requeue: ended parts skipped and logged" "grep -q 'PART fbs: ended in an earlier run' $W/wrap.txt"

# 4 USR1 (15 min before the limit): one scontrol requeue, exit 0, the running part not marked
setup
drive MODE_n2rt=sleep & dp=$!
for i in $(seq 1 50); do grep -q 'n2rt s1' "$ORDER" && break; sleep 0.2; done
WP=$(cat "$W/pid"); kill -USR1 "$WP"; wait $dp; r=$?
sleep 7
expect "USR1: rc 0" "[ $r -eq 0 ]"
expect "USR1: exactly one 'scontrol requeue 4242'" "[ \"\$(grep -c '^scontrol requeue 4242\$' $ORDER)\" = 1 ]"
expect "USR1: n2rt not marked, fbs/cond3d marked" "[ ! -f $RUN/status/n2rt.end ] && [ -f $RUN/status/cond3d.end ]"

# 5 tree verification STOPs before any part runs
setup; echo tamper >> "$H/s5_trees/22222222/$SI/experiments/cond3d/fake.slurm"; drive; r=$?
expect "tampered tree file: STOP 4, nothing ran" "[ $r -eq 4 ] && [ \$(runs) -eq 0 ] && grep -q 'differ from its manifest' $W/wrap.txt"
setup; echo "x  y" >> "$H/s5_trees/33333333/$SI/DEPLOY_MANIFEST.sha256"; drive; r=$?
expect "manifest pin mismatch: STOP 4" "[ $r -eq 4 ] && [ \$(runs) -eq 0 ]"
setup; sed -i "s/$C1/$C2/" "$TABLE"; drive; r=$?
expect "wrong commit: STOP 4" "[ $r -eq 4 ] && [ \$(runs) -eq 0 ]"
setup; sed -i "s/^cond3d .*/cond3d s5_trees\/PENDING PENDING PENDING experiments\/c\/x.slurm experiments\/c\/log cond3d experiments\/c\/run -/" "$TABLE"; drive; r=$?
expect "unpinned row: STOP 4" "[ $r -eq 4 ] && [ \$(runs) -eq 0 ] && grep -q 'not pinned' $W/wrap.txt"
expect "real table: every row pinned (no PENDING)" "! grep -v '^#' $CODE/pack_parts.tsv | grep -q PENDING && [ \$(grep -cE '^(fbs|cond3d|n2rt) ' $CODE/pack_parts.tsv) -eq 3 ]"

# 6 dry run: every part's own dry run, no writes
setup; DRYV=1 drive; r=$?; rm -rf "$W/state"
expect "dry: rc 0, parts got DRYRUN=1" "[ $r -eq 0 ] && [ \$(grep -c 'dry=1' $ORDER) -eq 3 ]"
expect "dry: no status / log dirs written" "[ ! -e $RUN ] && [ ! -e $MAIN/experiments/n2rt/log ]"

echo "== $NPASS passed, $NFAIL failed  (scratch $W)"
[ $NFAIL -eq 0 ]
