#!/bin/bash
# KEEP THE STATES (Sanaa 13 Nov 2026, approved): everything the truth jobs' copy-back left on scratch (field_*.npy states,
#   work/ checkpoints, any other excluded file) -> the matching truth_keep folder.  rsync -a, NO --delete; a file that
#   already exists in truth_keep with other content is NOT lost: rsync --backup keeps it as <name>.prev_<STAMP>.
#   Then sha256 of every source file, checked against the copy; the list is the manifest in truth_keep.
#   GS_KEEP_EXCLUDE (space-separated rsync patterns, relative to the split folder) leaves out folders a running job still
#   writes (13 Nov: the two TGC 256^3 run folders and their logs, copied after the rerun).
#   sbatch -D <scratch> --export=ALL,GS_SPLITS="split_small split_big",GS_KEEP_EXCLUDE="...",GS_STAMP=... keep_states.slurm
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205
#SBATCH -J truth_keep_states
#SBATCH -o /home/%u/logs/%x.%j.log
set -uo pipefail
S=${GS_SCRATCH:-/orcd/scratch/orcd/010/sanaamz/S5_3d_truth_split}
K=${GS_KEEP:-/orcd/pool/005/sanaamz/S5_3d/grid_study/truth_keep}
STAMP=${GS_STAMP:-$(date +%Y%m%d_%H%M)}
SPLITS=${GS_SPLITS:-split_small split_big}
read -r -a EXC <<< "${GS_KEEP_EXCLUDE:-}"
echo "== $(date) host $(hostname) job ${SLURM_JOB_ID:-none} splits [$SPLITS] exclude [${EXC[*]:-}] stamp $STAMP"
# quota: what would be copied (an upper bound: the whole split folders) against the pool's free space, 20 % margin
NEED=$(du -sb $(for s in $SPLITS; do echo "$S/$s"; done) | awk '{s+=$1} END{print s}')
AVAIL=$(df -B1 --output=avail "$K" | tail -1)
echo "== need <= $NEED bytes, pool avail $AVAIL bytes"
[ "$AVAIL" -gt $((NEED * 12 / 10)) ] || { echo "STOP: not enough pool space"; exit 5; }
RC=0
for s in $SPLITS; do
  RX=(); FX=()
  for e in "${EXC[@]:-}"; do [ -n "$e" ] && RX+=(--exclude="$e") && FX+=(! -path "./${e%/}" ! -path "./${e%/}/*"); done
  mkdir -p "$K/$s"
  rsync -a --backup --suffix=".prev_$STAMP" "${RX[@]}" "$S/$s/" "$K/$s/"
  r=$?; echo "== rsync $s rc $r"; [ $r -eq 0 ] || RC=6
  M="$K/MANIFEST_scratch_copy_${STAMP}_$s.sha256"
  ( cd "$S/$s" && find . -type f "${FX[@]}" -print0 | sort -z | xargs -0 -P 8 -n 32 sha256sum ) | sort -k2 > "$M.tmp"
  mv "$M.tmp" "$M"
  N=$(wc -l < "$M")
  ( cd "$K/$s" && sha256sum -c --quiet "$M" ) > "$K/VERIFY_${STAMP}_$s.txt" 2>&1
  v=$?
  BAD=$(grep -c "FAILED" "$K/VERIFY_${STAMP}_$s.txt")
  NF=$(grep -c "/field_.*\.npy$" "$M")
  NPREV=$(find "$K/$s" -name "*.prev_$STAMP" | wc -l)
  echo "== $s: $N files hashed ($NF field states), verify rc $v, mismatches $BAD, kept old versions (.prev_$STAMP) $NPREV"
  [ $v -eq 0 ] || RC=7
done
du -sh "$K"
df -h "$K" | tail -1
echo "== JOB EXIT $RC $(date)"
exit $RC
