#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J cs16_K
#SBATCH --open-mode=append
# cs5.slurm = cs4.slurm running cs5.py (KH tables only after the main job CS_MAIN_JOB ended).
# cs4.slurm = cs3.slurm running cs4.py (the KH re-build in the main run folder; own markers kh2_*, phase build_kh2).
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
: "${RUN:?}" "${S5_CODE_ROOT:?}"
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
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE_kh2.txt)" ] || { echo "== STOP: tree != TREE_kh2.txt"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
( cd $RUN/inputs && sha256sum -c --quiet $RUN/RUN_INPUTS_SHA256.txt ) || { echo "== STOP: run inputs sha"; exit 2; }
( cd $C && sha256sum -c --quiet $RUN/CODE_SHA256_kh2.txt ) || { echo "== STOP: cs16 code sha (kh2)"; exit 2; }
. $R2/il2_env.sh
# this sweep's own roots (il2_env.sh points G10P_SRC_* at run_ltj2: overridden here)
export LTJ_CASE_ROOT=$RUN/cases G10P_SRC_OUT=$RUN/ref_out G10P_SRC_WORK=$RUN/ref_work G10P_PRICE_ROOT=$RUN/prices
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export CS_SPIN_OVERRIDE=$RUN/spinup_override.json
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache IL_FAULT_LOG=$RUN/log/faulthandler RCS_NO_POOL=1
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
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
MODE=${CS_MODE:-all}
step() {   # name, then the command
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
if [ $MODE = dry ]; then
  step dry $PY -B $C/cs3.py dry --out $RUN --cases ${CS_DRY_CASES:?}
  kill $MONP 2>/dev/null; echo "== cs16 END (dry) $(date)"; exit 0
fi
if [ $MODE = build ] || [ $MODE = all ]; then
  if ! ok build_kh2; then step build_kh2 $PY -B $C/cs5.py build --out $RUN && mark build_kh2; fi
  JAX_PLATFORMS=cpu $PY -B $C/cs_ladder.py --out $RUN > $RUN/log/ladder.log 2>&1; echo "== ladder draft rc $?"
  [ $MODE = build ] && { kill $MONP 2>/dev/null; echo "== cs16 END (build) $(date)"; exit 0; }
fi
[ -f $RUN/ladder.json ] || { echo "== STOP: no ladder.json (fix the ladders from report/qprobe.md first)"; kill $MONP; exit 0; }
if ! ok runs; then step runs $PY -B $C/cs3.py runs --out $RUN; mark runs; fi
if ! ok tables; then step tables $PY -B $C/cs3.py tables --out $RUN && mark tables; fi
export JAX_PLATFORMS=cpu
step report5b $PY -B $W/wp_report5b.py report --plan $RUN/plan.json --out $RUN --census $RUN/inputs/empty_census.csv
step report6 $PY -B $W/wp_report6.py --out $RUN
step report_kappa $PY -B $C/cs_report.py --out $RUN
kill $MONP 2>/dev/null
echo "== cs16 END $(date)"
