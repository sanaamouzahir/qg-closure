#!/bin/bash
# r2_mk_sha.sh -- writes r2_code_files.sha256 from the COMMITTED bytes (git show HEAD:<path>), paths relative to the S5
# code root, as r2_train.slurm checks them with sha256sum -c.
set -eu
cd "$(dirname "$0")/../../.."
T=experiments/S5_3d/hermes_retrain_20261208
while read -r f; do
  [ -z "$f" ] && continue
  printf "%s  %s\n" "$(git show HEAD:./$f | sha256sum | cut -d' ' -f1)" "$f"
done < $T/r2_code_files.txt > $T/r2_code_files.sha256
wc -l $T/r2_code_files.sha256
