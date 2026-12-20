#!/bin/bash
# [nowd] copy of submit_kh2d.sh; the only change: sbatch runs hm_kh2d_nowd.slurm (watchdog OFF + no core files, incident 20 Dec 2026).
# submit_kh2d.sh smoke|main lab|run -- submit hm_kh2d_nowd.slurm (ORCD login node; sbatch only, no compute).
#   smoke: "Step probe", H200 preemptable, 2:00, gate (G1 also on the 8f8838b7 tree) + 8 tasks (4 arms x rungs 0 and 4) to
#          t 0.012, post.  main: "HERMES 2-D test", H200 preemptable, 12 h self-requeued segments, all C0 tasks.
# 3rd argument: preemptable (default, H200) | l40s (mit_normal_gpu, 1 L40S, -c 16, 96G; smoke 2:30 no requeue; main 5:50
# self-requeued segments into RUN run_l40s_1).
# Refuses when the preemptable cap (<= 2 jobs of sanaamz incl. pending) is reached.
set -u
MODE=${1:?smoke|main}; REUSE=${2:?lab|run}; PART=${3:-preemptable}
case $PART in preemptable|l40s) ;; *) echo "partition must be preemptable or l40s"; exit 2;; esac
case $REUSE in lab|run) ;; *) echo "reuse must be lab or run"; exit 2;; esac
SC=/orcd/scratch/orcd/010/sanaamz
# this lab tree = the deployed tree that holds this script (its COMMIT.txt names the commit)
export S5_CODE_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export HM_TREE=$(head -1 $S5_CODE_ROOT/COMMIT.txt | cut -d" " -f2)
[ ${#HM_TREE} = 40 ] || { echo "== REFUSED: no commit in $S5_CODE_ROOT/COMMIT.txt"; exit 2; }
export HH_COMMIT=9d8b7901101506440a5fb27a7873788f7db02ecd HH_ROOT=$HOME/hh_trees/9d8b7901/herm_hermes
export LAB_ROOT=$HOME/s5_trees/c74a35ca/Stable_implicit_ML_augmented_time_integration_scheme
export NET=$SC/hermes_inloop_retrain/run_1/champion_params_final.pkl
export NET_SHA=5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b
export HERM_RUN=$SC/paper_anchored_herm/campaign_2d_2 HM_HERM_REUSE=$REUSE HM_PHASES=all
if [ "$PART" = preemptable ]; then
  n=$(squeue -u sanaamz -h -p mit_preemptable | wc -l)
  [ "$n" -lt 2 ] || { echo "== REFUSED: $n preemptable jobs already (cap 2)"; squeue -u sanaamz -p mit_preemptable; exit 3; }
  SB="-p mit_preemptable --gres=gpu:h200:1 -c 32 --mem=160G"
else
  # mit_normal_gpu: <= 3 jobs, QOS 2 GPUs / 32 CPUs; smoke (no requeue) or main (MaxTime 6:00 -> 5:50 self-requeued
  # segments; 46 GB card at the 12 GB share = 3 processes, 5 threads each)
  n=$(squeue -u sanaamz -h -p mit_normal_gpu | wc -l)
  g=$(squeue -u sanaamz -h -p mit_normal_gpu -o "%b" | grep -c gpu)
  c=$(squeue -u sanaamz -h -p mit_normal_gpu -o "%C" | awk '{s+=$1} END {print s+0}')
  [ "$n" -lt 3 ] && [ "$g" -lt 2 ] && [ $((c + 16)) -le 32 ] || { echo "== REFUSED: mit_normal_gpu cap (jobs $n gpus $g cpus $c)"; exit 3; }
  SB="-p mit_normal_gpu --gres=gpu:l40s:1 -c 16 --mem=96G"
  [ "$MODE" = smoke ] && SB="$SB --no-requeue"
fi
K=$S5_CODE_ROOT/experiments/S5_3d/hermes_c0_20261210
EXC=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
if [ "$MODE" = smoke ]; then
  export RUN=$SC/hermes_kh2d_test/smoke_$(date +%Y%m%d_%H%M) HM_SMOKE=1 HM_TEST_TEND=0.012 HM_G_STEPS=40
  export HM_TASKS="HL:0,4;RL:0,4;HX:0,4;RX:0,4" HM_G1_ROOTS=$HOME/hh_trees/8f8838b7/herm_hermes
  NAME="Step probe"; TIME=02:00:00; [ "$PART" = l40s ] && TIME=02:30:00
else
  export RUN=$SC/hermes_kh2d_test/run_1
  [ "$PART" = l40s ] && export RUN=$SC/hermes_kh2d_test/run_l40s_1
  unset HM_SMOKE HM_TEST_TEND HM_G_STEPS HM_TASKS HM_G1_ROOTS
  NAME="HERMES 2-D test"; TIME=12:00:00; [ "$PART" = l40s ] && TIME=05:50:00
fi
[ -e $RUN ] && [ "$MODE" = smoke ] && { echo "== REFUSED: $RUN exists"; exit 2; }
mkdir -p $RUN/log
sbatch $SB --time=$TIME -J "$NAME" --exclude=$EXC \
  -o $RUN/log/slurm_%j.out --export=ALL $K/hm_kh2d_nowd.slurm
echo "RUN $RUN reuse $REUSE mode $MODE partition $PART"
