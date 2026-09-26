#!/bin/bash
# Deploy the P3 family job scripts (family_jobs/*.slurm) to ORCD (copy of the P2 deploy.sh: writes files via one ssh session through the WSL socket; prints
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
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P3_physics_variety/family_jobs'
{
  echo "mkdir -p $R $R/logs && cd $R"
  for f in "$L"/*.slurm "$L"/*.py; do
    guard "$f"; b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  echo 'chmod +x *.slurm'
  echo 'sha256sum *.slurm *.py'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.slurm *.py)
if [ "${1:-}" = "--dry-run" ]; then echo "DRY RUN: guard passed for every payload file; payload built, nothing sent"; exit 0; fi
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$L/.deploy_payload.sh")'"
