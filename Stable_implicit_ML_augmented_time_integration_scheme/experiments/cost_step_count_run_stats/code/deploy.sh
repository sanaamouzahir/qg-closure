#!/bin/bash
# Deploy E2 files laptop -> ORCD by sha256-checked transfer (LF only).  Usage (from anywhere):
#   bash deploy.sh                 # all code/*.py *.slurm *.sh + spec/*.md
#   bash deploy.sh a.py b.py       # only these code/ files
# Refuses files with CR bytes.  Sends heredocs through the WSL socket (orcdw), then compares the remote sha256
# of every sent file with the local one and exits 1 on any mismatch.  Never touches anything outside
# ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/.
set -e
# Windows/MSYS path -> WSL path: accepts C:/x, C:\x, /c/x (Git Bash) and /mnt/c/x (already WSL); cygpath -u if present.
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
S="$(cd "$L/../spec" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats'
CODE_SUB=${E2_CODE_SUBDIR:-code}   # E2_CODE_SUBDIR=code_staging deploys a staging copy (tests off the live chain)
cd "$L"
if [ $# -gt 0 ]; then FILES=("$@"); SPECS=(); else FILES=(*.py *.slurm *.sh); SPECS=("$S"/*.md); fi
P="$L/.deploy_payload.sh"
{
  echo "set -e; mkdir -p $R/code $R/spec $R/logs/slurm/workers $R/results $R/states $R/report && cd $R/$CODE_SUB"
  for f in "${FILES[@]}"; do
    if grep -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    b=$(basename "$f"); echo "cat > $b <<'__EOF_E2_$b'"; cat "$f"; echo "__EOF_E2_$b"
  done
  for f in "${SPECS[@]}"; do
    if grep -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    b=$(basename "$f"); echo "cat > ../spec/$b <<'__EOF_E2_$b'"; cat "$f"; echo "__EOF_E2_$b"
  done
  echo "chmod +x *.sh *.slurm 2>/dev/null || true"
  echo "sha256sum ${FILES[*]}"
  for f in "${SPECS[@]}"; do echo "sha256sum ../spec/$(basename "$f") | sed 's#../spec/##'"; done
} > "$P"
LOCAL=$( (sha256sum "${FILES[@]}"; for f in "${SPECS[@]}"; do (cd "$S" && sha256sum "$(basename "$f")"); done) | sed 's# [*]#  #' | sort)
WP=$(to_wsl_path "$P")
REMOTE=$(wsl.exe -e bash -c "ssh orcdw bash -s < '$WP'" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"; echo "$LOCAL"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi
