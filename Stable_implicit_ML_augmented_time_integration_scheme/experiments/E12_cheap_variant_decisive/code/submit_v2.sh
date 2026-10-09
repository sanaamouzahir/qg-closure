set -e
E12=~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E12_cheap_variant_decisive
cd $E12/code
sha256sum e12_gpu.py e12_chain.slurm e12_smoke.slurm
S=$(sbatch --parsable e12_smoke.slurm); echo "SMOKE2 $S"; echo "$S smoke2 $(date)" >> $E12/results/CHAIN_JOBS
for c in Q1a_128 H1_128 TGVr_128 TGVr_64 B2_64 B2_128; do
  j=$(sbatch --parsable -J e12_$c --export=ALL,E12_CASE=$c --dependency=afterok:$S e12_chain.slurm); echo "CHAIN $c $j"; echo "$j $c gen 1 $(date)" >> $E12/results/CHAIN_JOBS
done
squeue -u $USER -o "%.10i %.20j %.8T %.10M %R"
