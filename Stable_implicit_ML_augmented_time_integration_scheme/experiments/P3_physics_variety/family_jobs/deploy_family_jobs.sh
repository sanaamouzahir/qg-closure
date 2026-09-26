#!/bin/bash
# Deploy the P3 family job scripts (family_jobs/*.slurm) to ORCD (copy of the P2 deploy.sh: writes files via one ssh session through the WSL socket; prints
# sha256 on both sides -- compare them).  Payload = a .sh built from the files (heredocs of file bytes, LF).
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P3_physics_variety/family_jobs'
{
  echo "mkdir -p $R $R/logs && cd $R"
  for f in "$L"/*.slurm; do
    b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  echo 'chmod +x *.slurm'
  echo 'sha256sum *.slurm'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.slurm)
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$L/.deploy_payload.sh")'"
