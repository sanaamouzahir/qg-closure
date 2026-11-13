#!/bin/bash
# 13 Nov 2026 (Sanaa via main): (1) compact spectra per run (compact_spectra.py: spectra.npz without the slice planes +
#   shell spectra CSV; element-wise equality check; E_u recomputed from the t = 0 field for 3 runs) into
#   S5_3d_truth_split/spectra_compact/; (2) field_orders.py: field comparisons at EVERY stored full-field time + observed
#   orders into S5_3d_truth_split/post_truth_merged_v2/.  Both new folders; nothing existing is written.  Then both are
#   copied to truth_keep (rsync, no delete) with sha256 lists.  CPU only, reads scratch only.
#   sbatch -D <scratch> --export=ALL,GS_CODE=<code dir> v2_extras.slurm
#SBATCH -p mit_preemptable
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205
#SBATCH -J truth_v2_extras
#SBATCH -o /home/%u/logs/%x.%j.log
set -uo pipefail
: "${GS_CODE:?GS_CODE}"
C=$GS_CODE
eval "$(sed -n "/^export XLA_PYTHON_CLIENT_PREALLOCATE/,/^: \"\${GS_CODE/p" $C/truth_split.slurm | grep -v "^: ")"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8
PY=${GS_PY:-$MAIN/env/bin/python}
S=/orcd/scratch/orcd/010/sanaamz/S5_3d_truth_split
K=/orcd/pool/005/sanaamz/S5_3d/grid_study/truth_keep
echo "== $(date) host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0}"
( cd "$C" && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 ) && echo MANIFEST_OK || { echo "STOP: manifest"; exit 4; }
cd "$C"
RUNS="$S/split_big/truth_runs/KH_N256_dtx1 $S/split_small/truth_runs/TGV_N128_dtx1 $S/split_small/truth_runs/TGC_N64_dtx1"
for d in $(find "$S/split_small/truth_runs" "$S/split_big/truth_runs" -name spectra.npz -printf "%h\n" | grep -v TGC_N256 | sort); do
  case " $RUNS " in *" $d "*) ;; *) RUNS="$RUNS $d" ;; esac
done
"$PY" -B compact_spectra.py --base "$S" --out "$S/spectra_compact" --recompute 3 $RUNS
R1=$?; echo "== compact_spectra rc $R1"
"$PY" -B field_orders.py --root "$S/merged_root" --out "$S/post_truth_merged_v2" --cases KH,TGV
R2=$?; echo "== field_orders rc $R2"
for d in spectra_compact post_truth_merged_v2; do
  ( cd "$S/$d" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$S/$d.sha256"
  mkdir -p "$K/$d"; rsync -a --backup --suffix=".prev_$(date +%Y%m%d%H%M)" "$S/$d/" "$K/$d/"
  cp "$S/$d.sha256" "$K/$d/SHA256SUMS"
  ( cd "$K/$d" && sha256sum -c --quiet SHA256SUMS ) && echo "== $d copied + verified ($(wc -l < $S/$d.sha256) files, $(du -sh $S/$d | cut -f1))" || echo "== $d copy MISMATCH"
done
echo "== JOB EXIT $((R1 || R2)) $(date)"
exit $((R1 || R2))
