#!/bin/bash
# nzm_task.sh -- Lock 2 check run (Sanaa 11 Nov, late), task (e). A NEW copy of nof_task.sh's logic (6ee867e7, a5a4c6ce)
# with three differences, everything else verbatim (env, reference, preflight, arms, compare):
#   1. FIRST step: the zero-mean-marked net is made with the branch's own tool, nzm.stamp_dir(N2D3_NET_SRC, ZM_NET_DIR),
#      in a NEW folder (the source folder is only read). Checks (any failure = rc 2, no run): source weights sha =
#      N2D3_NET_SRC_SHA256; manifest net_zero_mean true; manifest weights_sha256 = the stamped file's sha; parent sha =
#      the source's; nzm.is_stamped. On a rerun an existing ZM_NET_DIR is re-verified, never re-stamped.
#      N2D3_NET / N2D3_NET_SHA256 are then set to the stamped dir and its own sha (nof re-hashes it at load).
#   2. the arms run through nzm_nof_rec.py (job dir) = the branch entry nzm_nof.py (projection switched on inside its
#      own process) + record-only per-net-call means of c and per-step field means (checks 2 and 3).
#   3. compare through nzm_nof.py (passes through to nof.py compare).
set -u
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
OUT=${NOF_OUT:?NOF_OUT must be set (a fresh output folder)}
JD=${NN2DIAG_JOBDIR:?NN2DIAG_JOBDIR must be set}
PY=${NOF_PY:-$MAIN/env/bin/python}
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=2
POOLR=/orcd/pool/005/sanaamz/S5_3d
export G10P_SRC_OUT=${G10P_SRC_OUT:-$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2}            # READ ONLY
export G10P_SRC_WORK=${G10P_SRC_WORK:-$POOLR/lean_two_jobs/work/run_ltj2}                      # READ ONLY
export G10P_PRICE_ROOT=${G10P_PRICE_ROOT:-$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d}
export NOF_G10_ROWS=${NOF_G10_ROWS:-$G10P_SRC_OUT/json/halves_fullT_vs_ark3_3d/runs}
export NOF_G10S_ROWS=${NOF_G10S_ROWS:-$MAIN/experiments/S5_3d/nn2_smoothflux_retrain/run_n2sf/json/halves_fullT_vs_ark3_3d/runs}
export N2D3_V3_NET_STOP_READS=D                                                                 # Sanaa 11 Nov (settled)
export NOF_OUT=$OUT
C=$D/experiments/S5_3d/nn2_netonoff/code
L=$D/experiments/S5_3d/nn2_lock2/code
mkdir -p "$OUT/log" "$OUT/rc" "$OUT/stamp"
echo "== nzm (task e, lock 2 check) tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  $(date)"
( cd "$D" && sha256sum integrators/scheme/rhem3.py experiments/S5_3d/nn2_netonoff/code/*.py experiments/S5_3d/nn2_netonoff/code/*.sh \
    experiments/S5_3d/nn2_lock2/code/*.py; cd "$JD" && sha256sum nzm_task.sh nzm_nof_rec.py ) > "$OUT/log/code_sha_${SLURM_JOB_ID:-nojob}.txt"

# ---- 1. the zero-mean-marked net (branch tool), new folder; verified
SRC=${N2D3_NET_SRC:?N2D3_NET_SRC}; SRCSHA=${N2D3_NET_SRC_SHA256:?N2D3_NET_SRC_SHA256}; ZM=${ZM_NET_DIR:?ZM_NET_DIR}
fail() { echo "== STOP (stamp): $*"; echo 2 > "$OUT/rc/task_c.rc"; exit 2; }
[ "$(sha256sum "$SRC/weights.pkl" | cut -d' ' -f1)" = "$SRCSHA" ] || fail "source weights sha != $SRCSHA"
if [ -e "$ZM" ]; then echo "== stamp: $ZM exists (rerun): verify only"; else
  ( cd "$D" && "$PY" -B -c "import sys; sys.path.insert(0, '$L'); import nzm; print('stamped', nzm.stamp_dir('$SRC', '$ZM'))" ) \
    > "$OUT/stamp/stamp.log" 2>&1 || { cat "$OUT/stamp/stamp.log"; fail "nzm.stamp_dir failed"; }
fi
ZSHA=$(sha256sum "$ZM/weights.pkl" | cut -d' ' -f1)
( cd "$D" && "$PY" -B - "$L" "$ZM" "$ZSHA" "$SRCSHA" "$SRC" > "$OUT/stamp/STAMP.json" 2> "$OUT/stamp/verify.err" ) <<'PYEOF' || { cat "$OUT/stamp/verify.err"; fail "verification failed"; }
import json, pickle, sys
L, zm, zsha, psha, src = sys.argv[1:6]
sys.path.insert(0, L)
import nzm
import numpy as np
m = json.load(open(zm + "/manifest.json"))
a = pickle.load(open(src + "/weights.pkl", "rb"))["params"]
b = pickle.load(open(zm + "/weights.pkl", "rb"))
same = pickle.dumps(a, protocol=4) == pickle.dumps(b["params"], protocol=4)
r = dict(dir=zm, weights_sha256=zsha, manifest_net_zero_mean=m.get("net_zero_mean"), manifest_weights_sha256=m.get("weights_sha256"),
         parent=m.get("zero_mean_parent"), framework=m.get("framework"), is_stamped=nzm.is_stamped(zm),
         params_bit_identical_to_parent=bool(same), pickle_stamp_keys=sorted(k for k in b if k != "params"),
         laptop_predicted_sha256="532d65afb3a27ba3ca1e6c5376349089a1375c13f89a28ac0ee33078914a4406")
r["laptop_prediction_matches"] = zsha == r["laptop_predicted_sha256"]
ok = (m.get("net_zero_mean") is True and m.get("weights_sha256") == zsha and (m.get("zero_mean_parent") or {}).get("weights_sha256") == psha
      and r["is_stamped"] and same and zsha != psha)
r["ok"] = bool(ok)
print(json.dumps(r, indent=1, sort_keys=True))
sys.exit(0 if ok else 1)
PYEOF
export N2D3_NET=$ZM N2D3_NET_SHA256=$ZSHA
echo "== net (stamped, zero-mean) $N2D3_NET sha $N2D3_NET_SHA256 (parent $SRCSHA) stop reads $N2D3_V3_NET_STOP_READS"
cat "$OUT/stamp/STAMP.json"

X=""; [ -n "${NOF_SMOKE_STEPS:-}" ] && X="$X --max-steps $NOF_SMOKE_STEPS"; [ "${NOF_TOY16:-0}" = 1 ] && X="$X --toy16"
cd "$D"
# preflight: test_nof (6ee867e7, unchanged); test_nzm / test_nzm_entries need git (not a git checkout here): laptop
"$PY" -B "$C/test_nof.py" > "$OUT/log/test_nof.log" 2>&1; trc=$?
echo "== preflight test_nof rc $trc: $(tail -1 "$OUT/log/test_nof.log")"
if [ $trc -ne 0 ]; then echo 5 > "$OUT/rc/task_c.rc"; echo "== STOP: test_nof failed (log/test_nof.log)"; exit 5; fi
PIDS=""; TAGS=""
on_term() { echo "== TERM/USR1 $(date): stopping the arms (resumable: finished arms are kept)"
            [ -n "$PIDS" ] && kill -TERM $PIDS 2>/dev/null; wait; echo 124 > "$OUT/rc/task_c.rc"; exit 124; }
trap on_term TERM INT USR1
for cn in ${NOF_CASES:-KHr_64:80 TGVL_64:65}; do
  c=${cn%%:*}; n=${cn##*:}
  for arm in plain net; do
    tag=nof_${c}_N${n}_${arm}
    "$PY" -B "$JD/nzm_nof_rec.py" run --case "$c" --N "$n" --arm "$arm" $X > "$OUT/log/$tag.log" 2>&1 &
    p=$!
    eval "PID_$tag=$p"
    PIDS="$PIDS $p"
    if [ "${NOF_PARALLEL:-1}" != 1 ]; then wait $p; echo $? > "$OUT/rc/$tag.rc"; fi
    TAGS="$TAGS $tag"
  done
done
if [ "${NOF_PARALLEL:-1}" = 1 ]; then
  for t in $TAGS; do eval "p=\$PID_$t"; wait $p; echo $? > "$OUT/rc/$t.rc"; done
fi
w=0
for t in $TAGS; do r=$(cat "$OUT/rc/$t.rc" 2>/dev/null || echo 9); echo "== $t rc $r"; [ "$r" -gt "$w" ] && w=$r; tail -3 "$OUT/log/$t.log"; done
if [ -z "${NOF_SMOKE_STEPS:-}" ] && [ "${NOF_TOY16:-0}" != 1 ]; then
  "$PY" -B "$L/nzm_nof.py" compare > "$OUT/log/nof_compare.log" 2>&1; rc_=$?
  echo "== compare rc $rc_ (md/NOF_NET_ON_OFF.md)"; [ $rc_ -gt $w ] && w=$rc_
fi
echo "$w" > "$OUT/rc/task_c.rc"
echo "== task e worst rc $w  $(date)"
exit $w
