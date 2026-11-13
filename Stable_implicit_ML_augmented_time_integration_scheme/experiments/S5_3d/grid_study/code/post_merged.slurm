#!/bin/bash
# MERGED POST-PROCESSING (Sanaa 13 Nov 2026, approved): postprocess.py (unchanged) over 64^3 + 128^3 + 256^3 together, via
#   post_merged.py (a merged root of links; the 256^3 dt/2 runs are the PARTIAL f0.1 windows and are labelled so), into a
#   NEW folder post_truth_merged on scratch, then copied to truth_keep/post_truth_merged (rsync, no delete, old versions
#   kept as .prev_<stamp>).  Then the tables bundle for the laptop (tables_bundle.py: no states, no checkpoints, no PNG).
#   CPU only; reads scratch only (the B1 stored starts are staged on scratch).
#   sbatch -D <scratch> --export=ALL,GS_CODE=<code dir>,GS_CASES=KH,TGV post_merged.slurm
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205
#SBATCH -J truth_post_merged
#SBATCH -o /home/%u/logs/%x.%j.log
set -uo pipefail
: "${GS_CODE:?GS_CODE}"
C=$GS_CODE
eval "$(sed -n "/^export XLA_PYTHON_CLIENT_PREALLOCATE/,/^: \"\${GS_CODE/p" $C/truth_split.slurm | grep -v "^: ")"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=8
PY=${GS_PY:-$MAIN/env/bin/python}
S=${GS_SCRATCH:-/orcd/scratch/orcd/010/sanaamz/S5_3d_truth_split}
K=${GS_KEEP:-/orcd/pool/005/sanaamz/S5_3d/grid_study/truth_keep}
CASES=${GS_CASES:-KH,TGV}
STAMP=$(date +%Y%m%d_%H%M)
O=$S/post_truth_merged
R=$S/merged_root
echo "== $(date) host $(hostname) job ${SLURM_JOB_ID:-none} cases $CASES out $O"
( cd "$C" && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 ) && echo MANIFEST_OK || { echo "STOP: deploy manifest check failed"; exit 4; }
cd "$C"
"$PY" -B post_merged.py --small "$S/split_small/truth_runs" --big "$S/split_big/truth_runs" --root "$R" --out "$O" \
  --cases "$CASES" --stored-start-root "$S/stored_start"
PRC=$?
echo "== post_merged rc $PRC"
mkdir -p "$K/post_truth_merged"
rsync -a --backup --suffix=".prev_$STAMP" "$O/" "$K/post_truth_merged/"; echo "== copy to truth_keep rc $?"
( cd "$O" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$K/post_truth_merged/SHA256SUMS_$STAMP"
( cd "$K/post_truth_merged" && sha256sum -c --quiet "SHA256SUMS_$STAMP" ) && echo "== truth_keep copy verified ($(wc -l < $K/post_truth_merged/SHA256SUMS_$STAMP) files)" || echo "== truth_keep copy MISMATCH"
B=$S/downloads_bundle/$STAMP
"$PY" -B tables_bundle.py --out "$B" --map small_post="$S/split_small/post_truth" --map big_post="$S/split_big/post_truth" \
  --map merged_post="$O" --map runs_small="$S/split_small/truth_runs" --map runs_big="$S/split_big/truth_runs" \
  ${GS_BUNDLE_EXCLUDE:+--exclude "$GS_BUNDLE_EXCLUDE"}
echo "== bundle rc $? -> $B"
echo "== JOB EXIT $PRC $(date)"
exit $PRC
