#!/bin/bash
# Deploy experiments/E1_ad_rung_cost/*.py,*.slurm,*.txt (config lists) to ORCD (writes files via one ssh session; prints sha256 both sides).
set -e
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost'
{
  echo "mkdir -p $R/logs && cd $R"
  for f in "$L"/*.py "$L"/*.slurm "$L"/*.txt; do
    b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  echo 'J=../../JAXFLUIDS/examples/examples_3D'
  echo 'cp $J/02_hit/HIT_decay.json case_hit.json; cp $J/01_tgv/numerical_setup.json num_weno.json; cp $J/02_hit/numerical_setup.json num_aldm.json'
  echo 'sha256sum *.py *.slurm *.txt *.json'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.py *.slurm *.txt)
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(echo "$L/.deploy_payload.sh" | sed 's#^/c/#/mnt/c/#')'"
