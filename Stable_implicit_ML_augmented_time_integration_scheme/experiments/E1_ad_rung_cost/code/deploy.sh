#!/bin/bash
# Deploy experiments/E1_ad_rung_cost/code/*.py,*.slurm,*.txt (config lists, PROVENANCE.txt) to ORCD (writes files via one ssh
# session; prints sha256 both sides).  Layout (restructure 2026-09-25): code -> E1_ad_rung_cost/code/; the three base setups are
# copied from the JAXFLUIDS examples into E1_ad_rung_cost/setup/; run outputs go to E1_ad_rung_cost/results/<run>/.
set -e
# Windows/MSYS path -> WSL path: accepts C:/x, C:\x, /c/x (Git Bash) and /mnt/c/x (already WSL); cygpath -u if present.
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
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
wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$L/.deploy_payload.sh")'"
