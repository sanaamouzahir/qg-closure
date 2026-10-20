#!/bin/bash
# ML-3 data lane (ML round 2, 19 Oct): the ndot records = the production generation of a split (same settings, same
# generator rHEM3, same leak audit) with --ndot, into its OWN data root $HOI_ROOT/data_ndot. Every run folder gets the
# production records.npz + meta.json (bit-identical runs: the pass record is uncounted) and ndot.npz (one row per pass:
# u^(k), f, L f, J f, f_t, kappa, t, h, dx, e_prev, theta, Lfresh, istep, k). SUBMIT mode only (bash on the login node,
# from the repo root); it sets NDOT=1, HOI_DATA=$HOI_ROOT/data_ndot, TIME_SMALL (default 04:00:00) and hands over to
# scripts/orcd_generate.sbatch (same chunk plan: <= 400 tasks per array, 4G / 8G, THROTTLE, RETRY_FAILED):
#     SPLIT=val   bash scripts/orcd_generate_ndot.sbatch              # plan only
#     SPLIT=val   CHUNK=all bash scripts/orcd_generate_ndot.sbatch    # submit (val: 24 settings, 1 chunk)
#     SPLIT=train CHUNK=0   bash scripts/orcd_generate_ndot.sbatch    # train: chunks 0..9, the next when the previous drained
# Then: HOI_DATA=$HOI_ROOT/data_ndot python -m HighOrderIntegration.ml.training.datasets qc val   (and train)
#       HOI_DATA=$HOI_ROOT/data_ndot python -m HighOrderIntegration.ml.validation.leak_audit --on-disk
set -e
[ -z "${SLURM_JOB_ID:-}" ] || { echo "ERROR: submit mode only (run with bash, not sbatch)" >&2; exit 2; }
export HOI_ROOT="${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}"
export HOI_DATA="$HOI_ROOT/data_ndot" NDOT=1 TIME_SMALL="${TIME_SMALL:-04:00:00}"
mkdir -p "$HOI_DATA"
exec bash "$(dirname "$0")/orcd_generate.sbatch"
