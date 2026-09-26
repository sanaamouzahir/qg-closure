#!/bin/bash
# Deploy the runplots package (tools/runplots: *.py, README.md, tests/*.py, tools/*.py, tools/*.slurm, tools/*.sh) to ORCD
# with an sha256 check (modelled on the P2 run deploy.sh: one ssh session through the WSL socket orcdw, payload written to
# a file first).  Every file is sent LF-normalized (CR stripped) and base64-encoded, so the remote bytes equal the local
# LF bytes exactly (no heredoc newline/quoting hazards); the local LF sha256 and the remote sha256 of every file are
# compared and the script exits 1 on any mismatch.  Files are written in place; remote files not in the payload are left
# untouched (nothing is deleted).
#   usage: bash tools/runplots/tools/deploy_runplots.sh [<remote package dir>]
#   default remote dir: ~/Stable_implicit_ML_augmented_time_integration_scheme/tools/runplots
#   (a staging copy for tests, e.g. ~/runplots_p3test/new/tools/runplots, is given as the argument)
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
PKG="$(cd "$(dirname "$0")/.." && pwd)"                        # tools/runplots
R="${1:-~/Stable_implicit_ML_augmented_time_integration_scheme/tools/runplots}"
cd "$PKG"
FILES=$(ls *.py README.md tests/*.py tools/*.py tools/*.slurm tools/*.sh 2>/dev/null | tr '\n' ' ')
PAY="$PKG/tools/.deploy_runplots_payload.sh"
LOC="$PKG/tools/.deploy_runplots_local.sha"
{
  echo "set -e; mkdir -p $R/tests $R/tools && cd $R"
  for f in $FILES; do
    echo "printf '%s' '$(tr -d '\r' < "$f" | base64 -w0)' | base64 -d > '$f'"
  done
  echo "chmod +x tools/*.slurm tools/*.sh; sha256sum $FILES"
} > "$PAY"
for f in $FILES; do printf '%s  %s\n' "$(tr -d '\r' < "$f" | sha256sum | cut -d' ' -f1)" "$f"; done > "$LOC"
echo "local (LF) -> $R:"; cat "$LOC"
REM=$(wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$PAY")'" | tr -d '\r')
echo "remote:"; echo "$REM"
if diff <(sort -k2 "$LOC") <(echo "$REM" | sort -k2) >/dev/null; then
  echo "SHA CHECK: MATCH ($(wc -l < "$LOC") files)"; rm -f "$PAY" "$LOC"
else
  echo "SHA CHECK: MISMATCH"; diff <(sort -k2 "$LOC") <(echo "$REM" | sort -k2); exit 1
fi
