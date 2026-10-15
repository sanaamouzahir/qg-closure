#!/bin/bash
# Deploy the two gm3_fix files laptop -> ORCD, sha256-compared (pattern of deploy_e27.sh). ONE orcd_call (ORCD_LANE=VID).
set -e
L="$(cd "$(dirname "$0")" && pwd)"
O="$L/../../E27_order4_recovery/code/orcd_call.sh"
cd "$L/.."
FILES=(code/gm3_fix.py code/gm3_fix.slurm)
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v3'
P="$L/.deploy_payload_gm3fix.sh"
MARK='__EOF_GM3FIX__'
{
  echo "set -e; mkdir -p $R/code $R/logs; cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    printf 'cat > %s.deploytmp <<%s\n' "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x code/gm3_fix.slurm"
  echo "sha256sum ${FILES[*]}"
} > "$P"
LOCAL=$(sha256sum "${FILES[@]}" | sed 's# [*]#  #' | sort)
REMOTE=$(ORCD_LANE=VID bash "$O" < "$P" | tr -d '\r' | sort); rc0=${PIPESTATUS[0]}
[ "$rc0" != "0" ] && { echo "orcd_call rc $rc0"; exit $rc0; }
if [ "$LOCAL" == "$REMOTE" ]; then echo "DEPLOY OK sha equal"; echo "$LOCAL"; else echo "SHA MISMATCH"; echo "$LOCAL"; echo ---; echo "$REMOTE"; exit 1; fi
