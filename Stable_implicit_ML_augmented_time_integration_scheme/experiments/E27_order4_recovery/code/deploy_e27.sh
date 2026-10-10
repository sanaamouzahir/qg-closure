#!/bin/bash
# Deploy E27 files laptop -> ORCD by sha256-checked transfer (copy of E26 deploy_e26.sh with the names changed).  Usage (from anywhere):
#   bash deploy_e27.sh                 # the default payload
#   bash deploy_e27.sh a.py b.py       # only these code/ files
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place
# (atomic).  Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/
# E27_order4_recovery/ and /orcd/pool/005/sanaamz/E27.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery'
cd "$E"
if [ $# -gt 0 ]; then FILES=(); for f in "$@"; do FILES+=("code/$f"); done
else FILES=(code/e27_gpu.py code/e27_krylov.py code/e27_a4_tables.py code/e27_job.slurm code/e27_end.slurm code/test_chain_rules.sh code/deploy_e27.sh spec/E27_spec.md LOG.md); fi
P="$L/.deploy_payload.sh"
MARK='__EOF_E27__'
{
  echo "set -e; mkdir -p $R/code $R/spec $R/logs $R/report; mkdir -p /orcd/pool/005/sanaamz/E27/results /orcd/pool/005/sanaamz/E27/ckpt; [ -e $R/results ] || ln -s /orcd/pool/005/sanaamz/E27/results $R/results; [ -L $R/results ] || { echo results-not-a-symlink >&2; exit 4; }; cd $R"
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
# via O1's single ORCD entry point (refuses on an ORCD_DOWN marker; writes it on an auth failure; no retries)
REMOTE=$(bash "$L/orcd_call.sh" < "$P" | tr -d '\r' | sort); rc0=${PIPESTATUS[0]}
{ [ "$rc0" = "97" ] || [ "$rc0" = "98" ]; } && { echo "DEPLOY REFUSED / AUTH FAILURE (orcd_call rc $rc0)"; exit 1; }
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi
