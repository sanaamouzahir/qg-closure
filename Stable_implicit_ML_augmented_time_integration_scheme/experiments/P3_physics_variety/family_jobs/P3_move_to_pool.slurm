#!/bin/bash
#SBATCH -J p3_move_to_pool
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x.%j.log
# log directory: family_jobs/logs.  Submit FROM family_jobs/: sbatch P3_move_to_pool.slurm
# Coordinator order 2026-09-26 (Sanaa's standing authorization for this project: MOVES ONLY, never deletes; HOME quota
# 192/200 GB stopped the 256^3 chain).  (1) check_plots on the four moved N128 runs BEFORE; (2) move_to_pool.py:
# output/ + snapshots/ of the 8 finished P3 N64/N128 runs -> /orcd/pool/005/sanaamz/P3/<case>__<run>/ (copy -> sha256 of
# every file both sides + npy/h5 headers -> remove source -> symlink back); the 256^3 run's setup/ tables/ logs/ ->
# /orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6/ (same procedure); (3) check_plots AFTER through the links, diagnostics
# readback of one run into a POOL scratch out-root, compared with its archived summary.json; (4) HOME usage before/after.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
F="${SLURM_SUBMIT_DIR:?sbatch this file from family_jobs/}"
[ "$(basename "$F")" = family_jobs ] || { echo "== FATAL submit dir $F is not family_jobs/"; exit 2; }
P3=$(dirname "$F")
POOL=/orcd/pool/005/sanaamz/P3
PY=$D/env/bin/python
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum $F/P3_move_to_pool.slurm $F/move_to_pool.py $F/diag_readback_cmp.py
echo "== HOME quota file BEFORE (updated periodically by ORCD):"; cat ~/orcd/.quota
echo "== du of the P3 cases tree BEFORE:"; du -sh $P3/cases
C=$P3/cases
N128=(
  "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N128_t4.5"
  "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N128_t2.0"
  "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N128_t0.72"
  "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N128_t1.0"
)
N64=(
  "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5"
  "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0"
  "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72"
  "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N64_t1.0"
)
BUSY=$(squeue -u $USER -h -t R -o "%Z" | tr '\n' ':')
echo "== working dirs of running jobs: $BUSY"
cd $D
source $D/tools/runplots/tools/plotenv.sh
echo "== check_plots BEFORE"
for r in "${N128[@]}"; do python tools/runplots/tools/check_plots.py $C/$r 2>&1 | head -1; done
deactivate 2>/dev/null || true
cd $F
$PY move_to_pool.py --cases-root $C --pool $POOL --busy "$BUSY" --runs "${N64[@]}" "${N128[@]}"
r1=$?
echo "== move (N64/N128 output+snapshots) exit $r1  $(date)"
$PY move_to_pool.py --cases-root $C --pool $POOL --busy "$BUSY" --name BLOBc_k1_N256_t0.6 --subs setup tables logs \
    --runs "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N256_t0.6"
r2=$?
echo "== move (N256 setup+tables+logs) exit $r2  $(date)"
ls -la $C/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N256_t0.6/
cd $D
source $D/tools/runplots/tools/plotenv.sh
echo "== check_plots AFTER (through the symlinks)"
for r in "${N128[@]}"; do python tools/runplots/tools/check_plots.py $C/$r 2>&1 | head -1; done
deactivate 2>/dev/null || true
RB=$POOL/diag_readback_${SLURM_JOB_ID}
mkdir -p $RB
cd $C/${N128[1]}/code
$PY diagnostics.py --run-dir .. --out-root $RB > $RB/diag.log 2>&1
echo "== diagnostics readback (KH_k2 N128) exit $? -> $RB"
$PY $F/diag_readback_cmp.py ../tables/summary.json $RB/tables/summary.json ../tables/diagnostics.csv $RB/tables/diagnostics.csv
r3=$?
echo "== readback compare exit $r3"
echo "== du of the P3 cases tree AFTER:"; du -sh $C
echo "== POOL usage:"; du -sh $POOL
cat ~/orcd/.quota
[ $r1 -ne 0 ] && exit $r1
[ $r2 -ne 0 ] && exit $r2
exit $r3
