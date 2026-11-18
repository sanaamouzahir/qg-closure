#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J cs16_R6
#SBATCH --open-mode=append
# cs12.slurm = the HERMES RERUN with another net (Sanaa 17 Nov: round-6 b16x64 epoch 20), HERM reused: cs12.py
# fixed|probe -> cs12.py runs in RUN/$CS_TAG -> cs_report5c / wp_report6 / cs_runtable / cs_optcheck on RUN/$CS_TAG.
# CS_NET_DIR and CS_NET_SHA256 REQUIRED (no default net); CS_TAG required; watchdog OFF (= cs10.slurm); stamps _$CS_TAG.
# Submit only after the floor-only and the Eref jobs have ended (no afterok chain).
# cs10.slurm = cs9.slurm with the periodic all-thread faulthandler watchdog OFF (IL_FAULT_LOG unset after il2_env.sh;
# the pool-guard sitecustomize arms faulthandler.dump_traceback_later only when IL_FAULT_LOG is set): two rc -11 crashes on
# 17 Nov (HERM KH N1280 in 29456263, HERMES-long HT4 in 29385643) happened within seconds of a watchdog dump that was cut
# off mid-write.  Real fatal signals still dump (PYTHONFAULTHANDLER=1, to the task log).  Stamps _s10.
# cs9.slurm = cs8.slurm with cs9.py (packing check vs the card total, OOM retry, Eref arms ON HOLD unless CS_EREF_GO=1)
# and cs_report5c.py (rc 6 = pricing-only failure counted completed, flag arith_price_failed); stamps _s9.
# cs8.slurm = STAGE 2, ALL 4 ARMS, ONE job on mit_normal_gpu (Sanaa 17 Nov): cs8.py gate (the Eref smoke: off == base bit
# for bit, else no Eref arms) -> cs8.py runs (604 runs, one pool) -> cs8.py tables -> reports (floor tree, Eref tree, 4 arms).
# Header / stop path (TERM + USR1, no bare wait) / environment = cs6.slurm; stamps _s8.
# cs6.slurm = STAGE 2 (Sanaa GO 17 Nov): cs3.slurm's header, stop path (TERM + USR1, no bare wait) and environment;
# phases s2_runs (cs6.py runs) -> s2_tables (cs6.py tables) -> report (wp_report5b, wp_report6, cs_runtable, cs_optcheck,
# cs_report).  The HERMES net from CS_NET_DIR / CS_NET_SHA256 (default: the round-5 champion); CS_ARMS (default
# "HERM HERMES"); own stamp files (the _s2 ones).
# cs3.slurm = cs2.slurm with cs3.py (spin-up override + high-k guard, 17 Nov) and CS_SPIN_OVERRIDE = RUN/spinup_override.json.
# cs2.slurm = cs.slurm + a TERM trap (preemption), Sanaa 16 Nov.  CONDUCTION-STRENGTH SWEEP (16 Nov; coord/cs_build_spec.md + Sanaa's rulings): HERM (g10p) vs HERMES (round-5
# champion) on fixed-kappa0 twins of TGVL / KHr.  One job, resumable phases (done markers; USR1 -> requeue):
#   B  cs.py build    case builds -> references + locked-style prices -> q probe (CS_QSTEPS steps per candidate rung)
#                     -> report/qprobe.csv / .md        (CS_MODE=build stops here: the ladder is fixed from the q table)
#   H  cs.py runs     every (arm, case, N) of RUN/ladder.json, CS_NPROC packed processes, longest first
#   T  cs.py tables   per case ALONE: V2 component table at 3 HERM dts (+ per-rung when the fits disagree)
#   P  wp_report5b.py + wp_report6.py (this run's plan) + cs_report.py (kappa0 tables, endpoints joined)
# CS_MODE: dry (every task type on CS_DRY_CASES, short) | build | runs (H T P; needs ladder.json) | all (B, then H T P
# with RUN/ladder.json present).  Env (sbatch --export): RUN (-D), S5_CODE_ROOT (the stamped tree), CS_MODE.
set -u
echo "== cs16 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} mode ${CS_MODE:-all}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${CS_NET_DIR:?}" "${CS_NET_SHA256:?}" "${CS_TAG:?}"
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/cs16
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/work $RUN/report
ok() { [ -f $RUN/done/phase_$1 ]; }
mark() { date > $RUN/done/phase_$1; }
CH=""
stop_requeue() {   # USR1 (time limit) or TERM (preemption / scancel): children stopped, finished tasks keep their rc files,
                   # running tasks resume from their own checkpoints (spin-up 5000 steps, reference 600 s); requeue once
  # TERM (preemption): Slurm's KillWait (~30 s) follows -> the whole path is bounded to ~15 s.  Nothing is saved here:
  # the tasks' own checkpoints are periodic (spin-up 5000 steps, reference 600 s); finished tasks keep rc / outputs.
  # cs.py (the recorded PID in CH) TERMs its own task processes.
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 15); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE_$CS_TAG.txt)" ] || { echo "== STOP: tree != TREE_$CS_TAG.txt"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
( cd $RUN/inputs && sha256sum -c --quiet $RUN/RUN_INPUTS_SHA256.txt ) || { echo "== STOP: run inputs sha"; exit 2; }
( cd $C && sha256sum -c --quiet $RUN/CODE_SHA256_$CS_TAG.txt ) || { echo "== STOP: cs16 code sha ($CS_TAG)"; exit 2; }
. $R2/il2_env.sh
# this sweep's own roots (il2_env.sh points G10P_SRC_* at run_ltj2: overridden here)
export LTJ_CASE_ROOT=$RUN/cases G10P_SRC_OUT=$RUN/ref_out G10P_SRC_WORK=$RUN/ref_work G10P_PRICE_ROOT=$RUN/prices
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export CS_SPIN_OVERRIDE=$RUN/spinup_override.json
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY                          # watchdog OFF (17 Nov incident); PYTHONFAULTHANDLER=1 below
export WP_NET_ZM=${CS_NET_DIR:-$IL2_ROOT/stage/champ_r5_b8x64/model_zm}
export WP_NET_ZM_SHA256=${CS_NET_SHA256:-6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364}
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
export PYTHONFAULTHANDLER=1
echo "net $WP_NET_ZM sha $WP_NET_ZM_SHA256 arms ${CS_ARMS:-HERM HERMES} job ${SLURM_JOB_ID:-x} $(date)" >> $RUN/log/net_s2.txt
export CS_PROBE=${CS_PROBE:-/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/probe_2}
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
step() {   # name, then the command
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
[ -f $RUN/ladder.json ] || { echo "== STOP: no ladder.json"; kill $MONP; exit 2; }
if ! ok ${CS_TAG}_pack; then step ${CS_TAG}_pack $PY -B $C/cs12.py ${CS_PACK_MODE:-fixed} --out $RUN --tag $CS_TAG && mark ${CS_TAG}_pack; fi
ok ${CS_TAG}_pack || { echo "== STOP: no packing"; kill $MONP; exit 2; }
if ! ok ${CS_TAG}_runs; then step ${CS_TAG}_runs $PY -B $C/cs12.py runs --out $RUN --tag $CS_TAG; mark ${CS_TAG}_runs; fi
export JAX_PLATFORMS=cpu
E=$RUN/$CS_TAG
step ${CS_TAG}_report5c $PY -B $C/cs_report5c.py report --plan $E/plan.json --out $E --census $RUN/inputs/empty_census.csv
step ${CS_TAG}_report6 $PY -B $W/wp_report6.py --out $E
step ${CS_TAG}_runtable $PY -B $C/cs_runtable.py --out $E
step ${CS_TAG}_optcheck $PY -B $C/cs_optcheck.py --out $E
kill $MONP 2>/dev/null
echo "== cs16 HERMES rerun ($CS_TAG) END $(date)"
