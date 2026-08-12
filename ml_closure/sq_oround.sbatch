#!/bin/bash
#SBATCH -J sq_oround
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /home/sanaamz/qg-closure/ml_closure/slurm_logs/sq_oround_%j.out
# FPSq-chirp delivery, ORCD leg -- the sub6_mround.sbatch pattern verbatim
# with sq constants: t_shed 3.712797236995479 (the arms' shared
# mean_shed_period), family ckpt nr_fpc_v4 (pull_fdns_masks MEMBERS row:
# the square prism sits in the FPC slot -- domain centre, charter-D scale
# -- so the FPC family model is the OOD-geometry evaluation; FLAGGED for
# Sanaa's ratification in the delivery record), --run-dir OOD construction
# identical to the cape M4 / sub6 N2 runs.  The sq07 lockstep bundle was
# already produced by Slurm 20308318 and is NOT re-pulled here.
set -e
cd /home/sanaamz/qg-closure/ml_closure
PY=$HOME/qg-env-piff/bin/python
M=$HOME/qg-data/SGS_closure_ensemble_noreflection/FPSq-chirp

echo "=== payload hashes (L017)"
md5sum pull_fdns_masks.py nr_apriori_bundle.py extract_pi_cospectra.py

echo "=== 1. pull_fdns_masks FPSq-chirp (m_train from nr_fpc_v4)"
$PY pull_fdns_masks.py FPSq-chirp

echo "=== 2. a-priori bundle, family ckpt nr_fpc_v4 on the OOD member"
mkdir -p apriori_bundles
$PY nr_apriori_bundle.py --ckpt runs_piff/nr_fpc_v4/best.pt \
    --member FPSq-chirp --case FPSq-chirp --device cpu \
    --run-dir $M \
    --out apriori_bundles/apriori_FPSq-chirp.npz

echo "=== 3. B8 truth-side budget/co-spectra stage on the new m_train"
mkdir -p fp_stage_out
$PY extract_pi_cospectra.py --member $M \
    --masks $HOME/pull_fdns/mask_populations_FPSq-chirp.npz \
    --t-shed 3.712797236995479 \
    --out fp_stage_out
echo DONE
