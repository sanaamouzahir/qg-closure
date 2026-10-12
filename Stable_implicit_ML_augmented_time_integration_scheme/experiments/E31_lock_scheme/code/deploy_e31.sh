#!/bin/bash
# Deploy E31 lane R / shared runner files laptop -> ORCD by sha256-checked transfer (copy of E27 code/deploy_o1.sh with E31 paths).
# Usage: bash deploy_e31.sh code/e31_run.py ... (paths relative to E31).  Refuses CR bytes / control characters / missing trailing LF; one ssh call, never retried.
set -e
_D="$(cd "$(dirname "$0")" && pwd)"; for _m in "$_D/../../E27_order4_recovery/results/ORCD_DOWN" "$_D/../../E11_overnight_autonomy/ORCD_DOWN"; do [ -e "$_m" ] && { echo "ORCD_DOWN marker present ($_m): refusing" >&2; exit 97; }; done
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme'
bash "$L/../../E27_order4_recovery/code/check_orcd_calls.sh" "$L" >/dev/null || exit 5
cd "$E"
[ $# -gt 0 ] || { echo "usage: deploy_e31.sh <paths relative to E31>" >&2; exit 2; }
FILES=("$@")
P="$L/.deploy_payload_e31.sh"
MARK='__EOF_E31R__'
{
  echo "set -e; cd $R; [ -L results ] || { echo results-not-a-symlink >&2; exit 4; }"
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
REMOTE=$(bash "$L/../../E27_order4_recovery/code/orcd_call.sh" < "$P" | tr -d '\r' | sort); rc0=${PIPESTATUS[0]}
{ [ "$rc0" = "97" ] || [ "$rc0" = "98" ]; } && { echo "DEPLOY REFUSED / AUTH FAILURE (orcd_call rc $rc0)"; exit 1; }
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi
