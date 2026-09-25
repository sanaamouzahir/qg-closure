#!/bin/bash
#SBATCH -J p2_Q10_128_run
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane Q10_128: ONE segment of the restart chain (the same script for every segment; run_pilot.py reads
# results_128/chain_state.json: segment 1 from the IC, segment k>1 restarts from the LAST h5 written).
# Wall-budget guard 5.5 h (19800 s) of the 6 h slot, checked before every step.  Chain with
# sbatch --dependency=afterany:<previous>.  Post-steps (conversion, t_f) run when t_end = 1.1 is reached.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/Q10_128
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum ../../E1_ad_rung_cost/e1_wrapper.py
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
echo "== case_Q10_128.json vs ../Q10/case_Q10_128.json:"; diff case_Q10_128.json ../Q10/case_Q10_128.json
$PY run_pilot.py --N 128 --ntimed 10 --tf-time 0.5 --wall-budget-s 19800
r=$?
echo "== run_pilot exit $r  $(date)"
exit $r
