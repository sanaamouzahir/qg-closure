# submit_il_train.sh -- the in-loop retrain (lab r2_train, tree 41f6947c, warm W_s2), the moment both datagen RUNs are done.
# Usage: [IL_EXTRA_RUNS="run_1c run_1d" IL_PART=mit_normal_gpu IL_CPUS=16] bash submit_il_train.sh <hh_commit>   (refuses unless run_1a and run_1b each have report output and a record_index.csv)
set -e
C=${1:?herm_hermes commit of the datagen}
S=/orcd/scratch/orcd/010/sanaamz
D=$S/hermes_inloop_datagen
RUNS="run_1a run_1b ${IL_EXTRA_RUNS:-}"
for r in $RUNS; do
  [ -f $D/$r/record_index.csv ] || { echo "$r: no record_index.csv, refusing"; exit 1; }
  grep -q "== ildg END" $D/$r/log/slurm_*.out || { echo "$r: not finished, refusing"; exit 1; }
done
RUN=$S/hermes_inloop_retrain/run_1
[ -e $RUN ] && { echo "$RUN exists, refusing"; exit 1; }
mkdir -p $(dirname $RUN)
TD=$HOME/hh_trees/${C:0:8}/il_train
R2T=${IL_R2_TREE:-41f6947c866a14afc4218a883f978ecae873b375}
ILR=""; for r in $RUNS; do ILR="$ILR $D/$r"; done; ILR=${ILR# }
sbatch -p ${IL_PART:-mit_preemptable} -c ${IL_CPUS:-8} --gres=gpu:l40s:1 --time=06:00:00 -J "Step probe" -o $(dirname $RUN)/$(basename $RUN)_slurm_%j.out \
  --export=ALL,RUN=$RUN,S5_CODE_ROOT=$HOME/s5_trees/${R2T:0:8}/Stable_implicit_ML_augmented_time_integration_scheme,R2_TREE=$R2T,SOURCES=$RUN/../sources_run_1.json,MODE=full,R2_LR0=${IL_LR0:-2.0e-3},LEVELS=$S/hermes_retrain/run_1/levels.json,IL_RUNS="$ILR",XLA_FLAGS="${XLA_FLAGS:-} --xla_cpu_multi_thread_eigen=false",IL_JOBDIR=$HOME/hh_trees/${C:0:8}/ildg_job,IL_HH=$HOME/hh_trees/${C:0:8}/herm_hermes,HH_ROOT=$HOME/hh_trees/${C:0:8}/herm_hermes,IL_TRAIN_DIR=$TD \
  $TD/il_train.slurm
