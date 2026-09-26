#!/bin/bash
# Deploy E3 files laptop -> ORCD by sha256-checked transfer (LF only).  Usage (from anywhere):
#   bash deploy.sh                 # all code/*.py *.slurm *.sh PROVENANCE.txt + spec/*.md
# (setup/<case>/ is generated ON ORCD by e3_plan.py from the archived runs, never deployed)
#   bash deploy.sh a.py b.py       # only these code/ files
# Refuses files with CR bytes.  Sends heredocs through the WSL socket (orcdw), compares remote vs local sha256 of
# every sent file, exits 1 on mismatch.  Never touches anything outside
# ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E3_step_size_resolution/.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E3_step_size_resolution'
cd "$E"
if [ $# -gt 0 ]; then FILES=(); for f in "$@"; do FILES+=("code/$f"); done
else FILES=(code/*.py code/*.slurm code/*.sh code/PROVENANCE.txt spec/*.md); fi
P="$L/.deploy_payload.sh"
{
  echo "set -e; mkdir -p $R/code $R/spec $R/setup $R/runs $R/results $R/plots/png $R/plots/pdf $R/plots/json $R/report $R/logs/slurm && cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi   # -U: Git Bash grep strips CR in text mode
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f (escape-corrupted edit?)" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    echo "mkdir -p $(dirname "$f"); cat > $f <<'__EOF_E3__'"; cat "$f"; echo "__EOF_E3__"
  done
  echo "chmod +x code/*.sh code/*.slurm 2>/dev/null || true"
  echo "sha256sum ${FILES[*]}"
} > "$P"
LOCAL=$(sha256sum "${FILES[@]}" | sed 's# [*]#  #' | sort)
WP=$(to_wsl_path "$P")
REMOTE=$(wsl.exe -e bash -c "ssh orcdw bash -s < '$WP'" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi
