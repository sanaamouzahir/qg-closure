#!/bin/bash
# Deploy experiments/P1_thermal_wave_pilot/k0/{*.py,*.slurm,*.json,*.txt,*.md} to ORCD (one ssh session; sha256 both sides).
# Adapted from experiments/E1_ad_rung_cost/deploy.sh: same mechanism, lane target path, JSONs travel with the lane
# (built locally by build_case.py from the 819edcd clone; preflight.py re-checks numerical_setup.json against the
# remote clone's TGV file).
set -e
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P1_thermal_wave_pilot/k0'
{
  echo "mkdir -p $R/logs && cd $R"
  for f in "$L"/*.py "$L"/*.slurm "$L"/*.json "$L"/*.txt "$L"/*.md; do
    b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; [ -n "$(tail -c1 "$f")" ] && echo; echo "__EOF_$b"
  done
  echo 'sha256sum *.py *.slurm *.json *.txt *.md'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.py *.slurm *.json *.txt *.md)
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(echo "$L/.deploy_payload.sh" | sed 's#^/c/#/mnt/c/#')'"
