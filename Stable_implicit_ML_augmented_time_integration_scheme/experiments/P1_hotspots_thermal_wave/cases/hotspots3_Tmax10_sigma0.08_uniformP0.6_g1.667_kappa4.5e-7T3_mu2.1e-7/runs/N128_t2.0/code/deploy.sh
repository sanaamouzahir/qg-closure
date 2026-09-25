#!/bin/bash
# Deploy this run's code/{*.py,*.slurm,PROVENANCE.txt} and ../setup/{case_*.json,numerical_setup.json} to ORCD (one ssh session; sha256 both sides).
# (layout v2, 2026-09-25: experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7/runs/N128_t2.0/code; old lane k0).
# Adapted from experiments/E1_ad_rung_cost/code/deploy.sh: same mechanism, lane target path, JSONs travel with the lane
# (built locally by build_case.py from the 819edcd clone; preflight.py re-checks numerical_setup.json against the
# remote clone's TGV file).
set -e
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7/runs/N128_t2.0/code'
{
  echo "mkdir -p $R $R/../logs $R/../setup && cd $R"
  for f in "$L"/*.py "$L"/*.slurm "$L"/*.txt; do
    b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; [ -n "$(tail -c1 "$f")" ] && echo; echo "__EOF_$b"
  done
  for f in "$L"/../setup/case_*.json "$L"/../setup/numerical_setup.json; do
    b=$(basename "$f"); echo "cat > ../setup/$b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  echo 'sha256sum *.py *.slurm *.txt ../setup/case_*.json ../setup/numerical_setup.json'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.py *.slurm *.txt ../setup/case_*.json ../setup/numerical_setup.json)
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(echo "$L/.deploy_payload.sh" | sed 's#^/c/#/mnt/c/#')'"
