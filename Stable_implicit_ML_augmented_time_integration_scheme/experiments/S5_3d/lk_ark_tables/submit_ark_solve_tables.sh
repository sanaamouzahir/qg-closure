#!/bin/bash
# submit_ark_solve_tables.sh -- submits lk_ark_tables.slurm ("Step probe", mit_normal_gpu, 1 L40S, 1 h) ONLY when fewer
# than 3 of our jobs (pending included) are on mit_normal / mit_normal_gpu, and the deployed folder carries DEPLOY_OK.
# Run on the ORCD login node from anywhere:  bash <this file>        (nothing else runs on the login node)
set -u
LKARK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S5_CODE_ROOT=/home/sanaamz/s5_trees/f7081a36/Stable_implicit_ML_augmented_time_integration_scheme
NEW=/orcd/scratch/orcd/010/sanaamz/lecoanet_kh2d/ark_solve_tables_1
[ -f "$LKARK/DEPLOY_OK" ] || { echo "REFUSED: no DEPLOY_OK in $LKARK"; exit 2; }
( cd "$LKARK" && sha256sum -c --quiet MANIFEST.sha256 ) || { echo "REFUSED: driver sha"; exit 2; }
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || { echo "REFUSED: squeue failed"; exit 3; }
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) echo "REFUSED: job count '$n' unreadable"; exit 3 ;; esac
[ "$n" -lt 3 ] || { echo "REFUSED: $n of our jobs on mit_normal(_gpu) (cap 3, pending included)"; squeue -u "$U" -o "%i %P %j %T"; exit 3; }
mkdir -p "$NEW" && sbatch -o "$NEW/slurm-%j.out" --export=ALL,NEW="$NEW",S5_CODE_ROOT="$S5_CODE_ROOT",LKARK="$LKARK" "$LKARK/lk_ark_tables.slurm"
