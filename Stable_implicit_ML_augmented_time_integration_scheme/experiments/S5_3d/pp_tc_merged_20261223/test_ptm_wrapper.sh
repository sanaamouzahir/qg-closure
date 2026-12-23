#!/bin/bash
# test_ptm_wrapper.sh -- laptop (WSL) test of ptm_job.slurm's real path with FAKE drivers (no simulation, no GPU):
# sequencing, pp skip-if-done, failure marker, USR1 in pp (group killed, no marker), USR1 in tc (forwarded).
# The only change to the wrapper copy: SCR -> a temp dir (the path gate), PY -> python3.
# Run (WSL / Linux, from anywhere):  bash test_ptm_wrapper.sh <this folder>
set -u
SRC=$1
F=$(mktemp -d /tmp/ptm_sig_XXXX)
A=$(printf 'a%.0s' {1..40}); B=$(printf 'b%.0s' {1..40}); C=$(printf 'c%.0s' {1..40})
SCR=$F/scr; mkdir -p $SCR
for k in m pp tc; do mkdir -p $F/tree_$k; done
echo "commit $A" > $F/tree_m/COMMIT.txt; echo "commit $B" > $F/tree_pp/COMMIT.txt; echo "commit $C" > $F/tree_tc/COMMIT.txt
MK=$F/tree_m/experiments/S5_3d/pp_tc_merged_20261223; PK=$F/tree_pp/experiments/S5_3d/paa_price_tables_20261222
TK=$F/tree_tc/experiments/S5_3d/tgv_train_cmp_20261222; mkdir -p $MK $PK $TK
cp $SRC/ptm_state.py $MK/
sed -e "s#^SCR=.*#SCR=$SCR#" -e 's#^PY=.*#PY=python3#' $SRC/ptm_job.slurm > $MK/ptm_job.slurm
# fake pp_job.slurm: a background "monitor", then per case: skip if complete else sleep PP_SLEEP and write the table
cat > $PK/pp_job.slurm <<'EOF'
#!/bin/bash
echo "fake pp START OUT=$OUT tree=$PP_TREE tc_tree=${TC_TREE:-unset}"
( while true; do sleep 1; done ) & MONP=$!
echo $MONP > $OUT/monitor.pid
mkdir -p $OUT/tables $OUT/checks
for c in C4 C5 C2 C3 V1 C1 C0; do
  if grep -q '"complete": true' $OUT/tables/${c}__main.json 2>/dev/null; then echo "skip $c"; continue; fi
  sleep ${PP_SLEEP:-0}; echo "timed $c" >> $OUT/timed.log
  echo '{"complete": true, "dry": false}' > $OUT/tables/${c}__main.json
done
[ "${PP_RC:-0}" = 0 ] || { kill $MONP; exit $PP_RC; }
echo '{"ok": true, "cases": {}}' > $OUT/checks/check.json; echo x > $OUT/TABLES_SHA256.txt
kill $MONP; echo "fake pp END"
EOF
cat > $TK/tc_job.slurm <<'EOF'
#!/bin/bash
echo "fake tc START OUT=$OUT tree=$TC_TREE pp_tree=${PP_TREE:-unset} pp_done=$(ls $PP_OUT/TABLES_SHA256.txt 2>/dev/null)"
trap 'echo "fake tc got USR1"; echo usr1 > $OUT/got_usr1; exit 0' USR1
trap 'echo "fake tc got TERM"; echo term > $OUT/got_term; exit 0' TERM
sleep ${TC_SLEEP:-0} & wait $!
echo "fake tc END"
EOF
chmod +x $PK/pp_job.slurm $TK/tc_job.slurm
export M_ROOT=$F/tree_m M_TREE=$A PP_ROOT=$F/tree_pp PP_TREE=$B TC_ROOT=$F/tree_tc TC_TREE=$C
n=0
newouts() { n=$((n+1)); export M_OUT=$SCR/pp_tc_merged_$n PP_OUT=$SCR/paa_price_tables_1 TC_OUT=$SCR/tgv_train_cmp_1; }
fresh() { mv $SCR $F/old_$n 2>/dev/null; mkdir -p $SCR; newouts; }
ok=0; bad=0
t() { if eval "$2"; then echo "PASS $1"; ok=$((ok+1)); else echo "FAIL $1"; bad=$((bad+1)); fi; }
W() { bash $MK/ptm_job.slurm > $F/w.log 2>&1; }

echo "### 1: full pass, then rerun skips pp"
fresh; W; rc=$?
t "1 rc 0" "[ $rc = 0 ]"
t "1 7 cases timed once" "[ \$(wc -l < $PP_OUT/timed.log) = 7 ]"
t "1 pp marked done" "grep -q '\"status\": \"done\"' $M_OUT/done/pp_phase.json"
t "1 tc ran after pp done" "grep -q 'pp_done=.*TABLES_SHA256' $TC_OUT/slurm-x.out"
t "1 TC_TREE unset in pp, PP_TREE unset in tc" "grep -q 'tc_tree=unset' $PP_OUT/slurm-x.out && grep -q 'pp_tree=unset' $TC_OUT/slurm-x.out"
t "1 provenance written" "[ -f $M_OUT/PROVENANCE.json ] && [ \$(wc -l < $M_OUT/CODE_SHA256_merged.txt) -ge 4 ]"
W; rc=$?
t "1b rerun rc 0, pp skipped, nothing re-timed" "[ $rc = 0 ] && grep -q 'SKIP (done' $F/w.log && [ \$(wc -l < $PP_OUT/timed.log) = 7 ]"
t "1b stamp verified" "grep -q 'stamp verified' $F/w.log"

echo "### 2: USR1 during pp -> pp group killed, no marker; next segment times only the rest"
fresh; PP_SLEEP=2 bash $MK/ptm_job.slurm > $F/w.log 2>&1 & WP=$!
sleep 5; kill -USR1 $WP; wait $WP; rc=$?
t "2 rc 0 after USR1" "[ $rc = 0 ]"
t "2 no pp marker" "[ ! -f $M_OUT/done/pp_phase.json ]"
t "2 tc never started" "[ ! -f $TC_OUT/slurm-x.out ]"
sleep 1
t "2 pp monitor killed with the group" "! kill -0 \$(cat $PP_OUT/monitor.pid) 2>/dev/null"
k=$(wc -l < $PP_OUT/timed.log)
t "2 some but not all cases timed ($k)" "[ $k -ge 1 ] && [ $k -lt 7 ]"
W; rc=$?
t "2b resume: total timed = 7 (no finished case re-timed)" "[ $rc = 0 ] && [ \$(wc -l < $PP_OUT/timed.log) = 7 ] && [ \$(sort $PP_OUT/timed.log | uniq -d | wc -l) = 0 ]"

echo "### 3: USR1 during tc -> forwarded to tc_job.slurm"
fresh; TC_SLEEP=30 bash $MK/ptm_job.slurm > $F/w.log 2>&1 & WP=$!
for i in $(seq 40); do grep -q "tc START" $F/w.log 2>/dev/null && break; sleep 0.5; done; sleep 1
kill -USR1 $WP; wait $WP; rc=$?
t "3 rc 0, tc got USR1" "[ $rc = 0 ] && [ -f $TC_OUT/got_usr1 ]"
t "3 pp done before tc" "grep -q '\"status\": \"done\"' $M_OUT/done/pp_phase.json"

echo "### 4: pp fails (rc 4) -> marked failed, tc still runs; next segment does not retry pp"
fresh; PP_RC=4 bash $MK/ptm_job.slurm > $F/w.log 2>&1; rc=$?
t "4 marked failed rc 4" "grep -q '\"status\": \"failed\"' $M_OUT/done/pp_phase.json && grep -q '\"rc\": 4' $M_OUT/done/pp_phase.json"
t "4 tc ran" "grep -q 'fake tc END' $TC_OUT/slurm-x.out"
W
t "4b pp not retried" "grep -q 'FAILED, final' $F/w.log && ! grep -q 'pp START' $F/w.log"

echo "### 5: changed code between segments -> STOP"
fresh; W; echo "# x" >> $MK/ptm_state.py; W; rc=$?
t "5 stamp mismatch stops (rc 2)" "[ $rc = 2 ] && grep -q 'STAMP MISMATCH' $F/w.log"
echo "RESULT: $ok pass, $bad fail ($F)"
[ $bad = 0 ]
