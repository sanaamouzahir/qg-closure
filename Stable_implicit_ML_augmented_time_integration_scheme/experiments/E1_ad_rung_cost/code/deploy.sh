#!/bin/bash
# Deploy experiments/E1_ad_rung_cost/code/*.py,*.slurm,*.txt (config lists, PROVENANCE.txt) to ORCD (writes files via one ssh
# session; prints sha256 both sides).  Layout (restructure 2026-09-25): code -> E1_ad_rung_cost/code/; the three base setups are
# copied from the JAXFLUIDS examples into E1_ad_rung_cost/setup/; run outputs go to E1_ad_rung_cost/results/<run>/.
set -e
L="$(cd "$(dirname "$0")" && pwd)"
D='~/Stable_implicit_ML_augmented_time_integration_scheme'
R="$D/experiments/E1_ad_rung_cost/code"
{
  echo "mkdir -p $R $R/../setup $R/../results && cd $R"
  for f in "$L"/*.py "$L"/*.slurm "$L"/*.txt; do
    b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  echo "J=$D/JAXFLUIDS/examples/examples_3D"
  echo 'cp $J/02_hit/HIT_decay.json ../setup/case_hit.json; cp $J/01_tgv/numerical_setup.json ../setup/num_weno.json; cp $J/02_hit/numerical_setup.json ../setup/num_aldm.json'
  echo 'sha256sum *.py *.slurm *.txt ../setup/*.json'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.py *.slurm *.txt)
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(echo "$L/.deploy_payload.sh" | sed 's#^/c/#/mnt/c/#')'"
