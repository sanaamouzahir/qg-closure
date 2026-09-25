#!/bin/bash
#SBATCH -J p2_Q10_128_run
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 lane Q10_128: ONE segment of the restart chain (the same script for every segment; run_pilot.py reads
# ../setup/chain_state.json (layout v2): segment 1 from the IC, segment k>1 restarts from the LAST h5 written).
# Wall-budget guard 5.5 h (19800 s) of the 6 h slot, checked before every step.  Chain with
# sbatch --dependency=afterany:<previous>.  Post-steps (conversion, t_f) run when t_end = 1.1 is reached.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E="${SLURM_SUBMIT_DIR:?sbatch this file from its run code/ folder}"   # 2026-09-25 fix: this run's code/ = the submit dir
# (no absolute archive path: a scratch copy of <run>/{code,setup} is self-contained and never touches the archive)
[ "$(basename "$E")" = code ] && [ -d "$E/../setup" ] || { echo "== FATAL submit dir $E is not a <run>/code folder"; exit 2; }
EXP=$E; while [ "$(basename "$EXP")" != experiments ]; do [ "$EXP" = / ] && { echo "== FATAL no experiments/ above $E"; exit 2; }; EXP=$(dirname "$EXP"); done   # same walk-up as the python E1_CODE
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $EXP/E1_ad_rung_cost/code/e1_wrapper.py
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
Q10S=$EXP/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2/runs/N64_t1.2/setup   # lane Q10 (64^3) setup, layout v2
echo "== case_Q10_128.json vs lane Q10 (N64_t1.2/setup):"; diff ../setup/case_Q10_128.json $Q10S/case_Q10_128.json
$PY run_pilot.py --N 128 --ntimed 10 --tf-time 0.5 --wall-budget-s 19800
r=$?
echo "== run_pilot exit $r  $(date)"
exit $r
