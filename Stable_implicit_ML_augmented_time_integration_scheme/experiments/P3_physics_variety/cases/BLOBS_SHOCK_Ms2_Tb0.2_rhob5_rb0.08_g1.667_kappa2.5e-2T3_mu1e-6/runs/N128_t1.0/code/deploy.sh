#!/bin/bash
# Deploy this run's code/{*.py,*.slurm,PROVENANCE.txt} and ../setup/{case_*.json,numerical_setup.json} (P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/N128_t1.0) to ORCD (copy of the P2 deploy.sh: writes files via one ssh session through the WSL socket; prints
# sha256 on both sides -- compare them).  Payload = a .sh built from the files (heredocs of file bytes, LF).
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
# payload guard (machine check, 2nd occurrence of escape-corrupted edits 2026-09-26; ported from E3 deploy.sh):
# refuse any file with CR bytes, control characters [\x00-\x08\x0b-\x1f] or no trailing LF -> exit 3 before ssh.
guard() {
  if grep -qU $'\r' "$1"; then echo "CR bytes in $1" >&2; exit 3; fi
  if LC_ALL=C grep -qU -P '[\x00-\x08\x0b-\x1f]' "$1"; then echo "control characters in $1 (escape-corrupted edit?)" >&2; exit 3; fi
  [ -n "$(tail -c1 "$1")" ] && { echo "no trailing LF in $1" >&2; exit 3; }
  return 0
}
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P3_physics_variety/cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N128_t1.0/code'
{
  echo "mkdir -p $R $R/../logs $R/../setup && cd $R"
  for f in "$L"/*.py "$L"/*.slurm "$L"/PROVENANCE.txt; do
    guard "$f"; b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  for f in "$L"/../setup/case_*.json "$L"/../setup/numerical_setup.json; do
    guard "$f"; b=$(basename "$f"); echo "cat > ../setup/$b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  echo 'chmod +x *.slurm'
  echo 'sha256sum *.py *.slurm PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.py *.slurm PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json)
if [ "${1:-}" = "--dry-run" ]; then echo "DRY RUN: guard passed for every payload file; payload built, nothing sent"; exit 0; fi
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$L/.deploy_payload.sh")'"
