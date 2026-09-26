#!/bin/bash
# Deploy this run's code/{*.py,*.slurm,PROVENANCE.txt} and ../setup/{case_*.json,numerical_setup.json} to ORCD
# (layout v2, 2026-09-25: experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/code; old lane 10k0).
# (copy of E1's deploy.sh: writes files via one ssh session; prints sha256 both sides).
set -e
# Windows/MSYS path -> WSL path: accepts C:/x, C:\x, /c/x (Git Bash) and /mnt/c/x (already WSL); cygpath -u if present.
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/code'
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
wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$L/.deploy_payload.sh")'"
