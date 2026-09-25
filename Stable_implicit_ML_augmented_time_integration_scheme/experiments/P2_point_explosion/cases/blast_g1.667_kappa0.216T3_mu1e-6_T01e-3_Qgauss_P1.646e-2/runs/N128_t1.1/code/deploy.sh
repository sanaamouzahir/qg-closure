#!/bin/bash
# Deploy this run's code/{*.py,*.slurm,PROVENANCE.txt} and ../setup/{case_*.json,numerical_setup.json} to ORCD
# (layout v2, 2026-09-25: experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2/runs/N128_t1.1/code; old lane Q10_128).
# (copy of E1's deploy.sh: writes files via one ssh session; prints sha256 both sides).
set -e
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2/runs/N128_t1.1/code'
{
  echo "mkdir -p $R $R/../logs $R/../setup && cd $R"
  for f in "$L"/*.py "$L"/*.slurm "$L"/PROVENANCE.txt; do
    b=$(basename "$f"); echo "cat > $b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  for f in "$L"/../setup/case_*.json "$L"/../setup/numerical_setup.json; do
    b=$(basename "$f"); echo "cat > ../setup/$b <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"
  done
  echo 'chmod +x *.slurm; sha256sum *.py *.slurm PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json'
} > "$L/.deploy_payload.sh"
echo "local:"; (cd "$L" && sha256sum *.py *.slurm PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json)
echo "remote:"
wsl.exe -e bash -c "ssh orcdw bash -s < '$(echo "$L/.deploy_payload.sh" | sed 's#^/c/#/mnt/c/#')'"
