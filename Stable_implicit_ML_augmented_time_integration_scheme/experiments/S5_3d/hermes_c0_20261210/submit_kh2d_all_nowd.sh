#!/bin/bash
# [nowd] copy of submit_kh2d_all.sh; the only change: sbatch runs hm_kh2d_all_nowd.slurm (watchdog OFF + no core files, incident 20 Dec 2026).
# submit_kh2d_all.sh -- submit hm_kh2d_all_nowd.slurm, "HERMES 2-D test" all-cases job (ORCD login node; sbatch only, no
# compute): mit_normal_gpu, 1 L40S, -c 16, --mem 96G, 5:50 self-requeued segments, RUN hermes_kh2d_test/allcases_1.
# Cap (18 Dec order): mit_normal_gpu may hold <= 3 of our jobs incl. pending; this job is the 3rd, so it refuses unless
# exactly the two expected jobs (EXPECT="<id> <id>", required) are there and nothing else of ours.
set -u
EXPECT=${EXPECT:?the two job ids that must be on mit_normal_gpu}
SC=/orcd/scratch/orcd/010/sanaamz
export S5_CODE_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export HM_TREE=$(head -1 $S5_CODE_ROOT/COMMIT.txt | cut -d" " -f2)
[ ${#HM_TREE} = 40 ] || { echo "== REFUSED: no commit in $S5_CODE_ROOT/COMMIT.txt"; exit 2; }
export HH_COMMIT=9d8b7901101506440a5fb27a7873788f7db02ecd HH_ROOT=$HOME/hh_trees/9d8b7901/herm_hermes
export LAB_ROOT=$HOME/s5_trees/c74a35ca/Stable_implicit_ML_augmented_time_integration_scheme
export NET=$SC/hermes_inloop_retrain/run_1/champion_params_final.pkl
export NET_SHA=5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b
have=$(squeue -u sanaamz -h -p mit_normal_gpu -o "%i" | sort | tr '\n' ' ' | sed 's/ $//')
want=$(echo $EXPECT | tr ' ' '\n' | sort | tr '\n' ' ' | sed 's/ $//')
[ "$have" = "$want" ] || { echo "== REFUSED: mit_normal_gpu holds [$have], expected [$want]"; exit 3; }
export RUN=$SC/hermes_kh2d_test/${ALL_RUN:-allcases_1}          # fresh folder per attempt (ALL_RUN=allcases_2 ...)
[ -e $RUN/PINS.txt ] && { echo "== REFUSED: $RUN already pinned"; exit 2; }
mkdir -p $RUN/log
K=$S5_CODE_ROOT/experiments/S5_3d/hermes_c0_20261210
EXC=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
sbatch -p mit_normal_gpu --gres=gpu:l40s:1 -c 16 --mem=96G --time=05:50:00 -J "HERMES 2-D test" --exclude=$EXC \
  -o $RUN/log/slurm_%j.out --export=ALL $K/hm_kh2d_all_nowd.slurm
echo "RUN $RUN tree $HM_TREE"
