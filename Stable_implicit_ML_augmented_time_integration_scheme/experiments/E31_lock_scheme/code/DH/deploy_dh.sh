#!/bin/bash
# Deploy E31 lane DH files laptop -> ORCD by sha256-checked transfer (copy of E27 code/deploy_o1.sh with E31 paths).
# Usage: bash deploy_dh.sh code/DH/e31_dh.py ... (paths relative to E31).  Refuses CR bytes / control characters / missing trailing LF; one ssh call, never retried.
set -e
_D="$(cd "$(dirname "$0")" && pwd)"; for _m in "$_D/../../../E27_order4_recovery/results/ORCD_DOWN" "$_D/../../../E11_overnight_autonomy/ORCD_DOWN"; do [ -e "$_m" ] && { echo "ORCD_DOWN marker present ($_m): refusing" >&2; exit 97; }; done
L="$(cd "$(dirname "$0")" && pwd)"
timeout 20 wsl ssh -O check orcdw </dev/null >/dev/null 2>&1 || { echo "NO MASTER SOCKET: no login attempted" >&2; exit 98; }
E="$(cd "$L/../.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme'
bash "$L/../../../E27_order4_recovery/code/check_orcd_calls.sh" "$L" >/dev/null || exit 5
cd "$E"
[ $# -gt 0 ] || { echo "usage: deploy_dh.sh <paths relative to E31>" >&2; exit 2; }
FILES=("$@")
P="$L/.deploy_payload_dh.sh"
MARK='__EOF_E31DH__'
{
  echo "set -e; cd $R; mkdir -p results/DH logs/DH"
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
REMOTE=$(timeout 60 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw 'bash -s' < "$P" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi
