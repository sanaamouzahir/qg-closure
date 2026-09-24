#!/bin/bash
# Deploy experiments/P1_thermal_wave_pilot/10k0/{*.py,*.slurm,*.json,PROVENANCE.txt} to ORCD
# (copy of E1's deploy.sh: writes files via one ssh session; prints sha256 both sides).
set -e
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P1_thermal_wave_pilot/10k0'
{
  echo "mkdir -p $R/logs && cd $R"
  for f in "$L"/*.py "$L"/*.slurm "$L"/*.json "$L"/PROVENANCE.txt; do
    b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  echo 'chmod +x *.slurm; sha256sum *.py *.slurm *.json PROVENANCE.txt'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.py *.slurm *.json PROVENANCE.txt)
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(echo "$L/.deploy_payload.sh" | sed 's#^/c/#/mnt/c/#')'"
