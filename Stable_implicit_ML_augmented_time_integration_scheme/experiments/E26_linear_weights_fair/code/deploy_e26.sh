#!/bin/bash
# Deploy E26 files laptop -> ORCD by sha256-checked transfer (copy of E24 deploy_e24.sh with the names changed and the ssh call in the ORCD-rule form; results on the pool).  Usage (from anywhere):
#   bash deploy_e26.sh                 # the default payload
#   bash deploy_e26.sh a.py b.py       # only these code/ files
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place
# (atomic).  Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/
# E26_linear_weights_fair/ and /orcd/pool/005/sanaamz/E26.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E26_linear_weights_fair'
cd "$E"
if [ $# -gt 0 ]; then FILES=(); for f in "$@"; do FILES+=("code/$f"); done
else FILES=(code/e26_gpu.py code/e26_guard.py code/test_e26_guard.py code/e26_job.slurm code/e26_end.slurm code/e26_tables.py code/submit_e26.sh code/deploy_e26.sh code/test_chain_rules.sh spec/SPEC.md LOG.md); fi
P="$L/.deploy_payload.sh"
MARK='__EOF_E26__'
{
  echo "set -e; mkdir -p $R/code $R/spec $R/logs $R/report; mkdir -p /orcd/pool/005/sanaamz/E26/results; [ -e $R/results ] || ln -s /orcd/pool/005/sanaamz/E26/results $R/results; [ -L $R/results ] || { echo results-not-a-symlink >&2; exit 4; }; cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'mkdir -p %s; cat > %s.deploytmp <<%s\n' "$(dirname "$f")" "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x code/*.sh code/*.slurm 2>/dev/null || true"
  echo "sha256sum ${FILES[*]}"
} > "$P"
LOCAL=$(sha256sum "${FILES[@]}" | sed 's# [*]#  #' | sort)
# ORCD rule (2026-10-09 brief): the one sanctioned call form, timeout 60, ConnectTimeout 15, never retried by this script
REMOTE=$(timeout 60 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw 'bash -s' < "$P" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi
