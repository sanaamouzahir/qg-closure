#!/bin/bash
# nof_task.sh -- task (c) of the combined NN2 diagnostic job (11 Nov 2026): NET ON / NET OFF g10p full-window runs.
# Run (not sourced) by the combined job script with S5_CODE_ROOT=<deployed tree> and NOF_OUT=<fresh output folder>.
#   0. environment = the in-loop generator's numerics settings (nn2_data_v3/code/n2d3_body.sh) verbatim: deterministic
#      XLA ops, no preallocation, no memory fraction, S5_SOLVE_TOL 1e-12, S5_PIECE_FLOOR 1e-9, LTJ_JOB 2, run_ltj2's
#      reference (read only).  N2V2_DETERMINISTIC is the trainer's switch; no trainer runs here (not set).
#   1. every (case, N) x arm (plain, net) as its own process (nnj: one case per process); NOF_PARALLEL=1 (default) runs
#      them concurrently on the one GPU, 0 one after the other; each writes log/nof_<case>_N<N>_<arm>.log and
#      rc/nof_<case>_N<N>_<arm>.rc; a finished arm (summary.json complete) is skipped on a rerun (resumable)
#   2. compare (no jax): md/NOF_NET_ON_OFF.md + md/nof_side_by_side.csv (+ the stored g10_plain cross-check)
# Job inputs: S5_CODE_ROOT, NOF_OUT (required); NOF_CASES (default "KHr_64:80 TGVL_64:65"); N2D3_NET / N2D3_NET_SHA256
# (default = the spec's pinned n2v2_out; nof.py re-hashes weights.pkl and refuses a mismatch); NOF_SMOKE_STEPS (smoke
# only: --max-steps); NOF_TOY16=1 (CPU dry run on the 16^3 wiring case); NOF_PARALLEL (1).
# Exit: the worst rc of the arms and the compare (0 ok, 1 broke / error, 2 refused, 3 finite guard, 5 smoke check).
set -u
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
OUT=${NOF_OUT:?NOF_OUT must be set (a fresh output folder)}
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
export N2D3_NET=${N2D3_NET:-$POOLR/nn2_retrain_v2/run_v22_out/pool/models/n2v2_out}
export N2D3_NET_SHA256=${N2D3_NET_SHA256:-f7cb49b1f0f94ee9fd5020657bac7592673e6277db9335246f4bdf2393848d03}
export N2D3_V3_NET_STOP_READS=D                                                                 # Sanaa 11 Nov (settled)
export NOF_OUT=$OUT
C=$D/experiments/S5_3d/nn2_netonoff/code
mkdir -p "$OUT/log" "$OUT/rc"
echo "== nof (task c) tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  $(date)"
echo "== net $N2D3_NET sha $N2D3_NET_SHA256 stop reads $N2D3_V3_NET_STOP_READS"
( cd "$D" && sha256sum integrators/scheme/rhem3.py experiments/S5_3d/nn2_netonoff/code/*.py experiments/S5_3d/nn2_netonoff/code/*.sh ) \
  > "$OUT/log/code_sha_${SLURM_JOB_ID:-nojob}.txt"
X=""; [ -n "${NOF_SMOKE_STEPS:-}" ] && X="$X --max-steps $NOF_SMOKE_STEPS"; [ "${NOF_TOY16:-0}" = 1 ] && X="$X --toy16"
cd "$D"
PIDS=""; TAGS=""
for cn in ${NOF_CASES:-KHr_64:80 TGVL_64:65}; do
  c=${cn%%:*}; n=${cn##*:}
  for arm in plain net; do
    tag=nof_${c}_N${n}_${arm}
    ( "$PY" -B "$C/nof.py" run --case "$c" --N "$n" --arm "$arm" $X > "$OUT/log/$tag.log" 2>&1; echo $? > "$OUT/rc/$tag.rc" ) &
    p=$!
    if [ "${NOF_PARALLEL:-1}" = 1 ]; then PIDS="$PIDS $p"; else wait $p; fi
    TAGS="$TAGS $tag"
  done
done
for p in $PIDS; do wait $p; done
w=0
for t in $TAGS; do r=$(cat "$OUT/rc/$t.rc" 2>/dev/null || echo 9); echo "== $t rc $r"; [ "$r" -gt "$w" ] && w=$r; tail -3 "$OUT/log/$t.log"; done
if [ -z "${NOF_SMOKE_STEPS:-}" ] && [ "${NOF_TOY16:-0}" != 1 ]; then
  "$PY" -B "$C/nof.py" compare > "$OUT/log/nof_compare.log" 2>&1; rc_=$?
  echo "== compare rc $rc_ (md/NOF_NET_ON_OFF.md)"; [ $rc_ -gt $w ] && w=$rc_
fi
echo "$w" > "$OUT/rc/task_c.rc"
echo "== task c worst rc $w  $(date)"
exit $w
