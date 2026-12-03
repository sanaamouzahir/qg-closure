#!/bin/bash
# b1_mk_sha.sh -- writes b1_code_files.sha256 from the COMMITTED bytes (git show HEAD:<path>), paths relative to the
# S5 code root (Stable_implicit_ML_augmented_time_integration_scheme), as b1_train.slurm checks them with sha256sum -c.
set -eu
cd "$(dirname "$0")/../../.."
T=experiments/S5_3d/hermes_big1_20261203
while read -r f; do
  [ -z "$f" ] && continue
  [ "$f" = "$T/b1_train.slurm" ] || true
  printf "%s  %s\n" "$(git show HEAD:./$f | sha256sum | cut -d' ' -f1)" "$f"
done < $T/b1_code_files.txt > $T/b1_code_files.sha256
wc -l $T/b1_code_files.sha256
