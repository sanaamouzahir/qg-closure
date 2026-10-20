#!/bin/bash
# stop_bound='exact' regeneration (Sanaa, 20 Oct): the production generation of a split (same settings, same generator rHEM3,
# same leak audit and QC) with the correction stop test q/(1-q) ||du_k|| <= theta e_prev (rate capped at 0.9; the same rate
# q as before, first pass included; nothing else changes) instead of q ||du_k||, into its OWN data root $HOI_ROOT/data_qexact
# (the production records under $HOI_ROOT/data are never touched). SUBMIT mode only (bash on the login node, from the repo
# root); sets HOI_DATA, HOI_STOP_BOUND=exact and PACK (default 200 tasks) and hands over to scripts/orcd_generate.sbatch:
#     SPLIT=val   PACK=24  bash scripts/orcd_generate_qexact.sbatch              # plan only
#     SPLIT=val   PACK=24  CHUNK=all bash scripts/orcd_generate_qexact.sbatch    # submit
#     SPLIT=train PACK=200 CHUNK=all bash scripts/orcd_generate_qexact.sbatch
# Then (through Slurm): HOI_DATA=$HOI_ROOT/data_qexact python -m HighOrderIntegration.ml.training.datasets qc train   (and val)
#                       HOI_DATA=$HOI_ROOT/data_qexact python -m HighOrderIntegration.ml.validation.leak_audit --on-disk
set -e
[ -z "${SLURM_JOB_ID:-}" ] || { echo "ERROR: submit mode only (run with bash, not sbatch)" >&2; exit 2; }
export HOI_ROOT="${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}"
export HOI_DATA="$HOI_ROOT/data_qexact" HOI_STOP_BOUND=exact PACK="${PACK:-200}"
mkdir -p "$HOI_DATA"
exec bash "$(dirname "$0")/orcd_generate.sbatch"
