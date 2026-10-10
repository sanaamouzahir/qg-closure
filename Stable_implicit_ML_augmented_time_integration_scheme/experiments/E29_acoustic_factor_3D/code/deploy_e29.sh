#!/bin/bash
# Deploy E29 (and the E28 weight module it imports) laptop -> ORCD by sha256-checked transfer (deploy_o1.sh logic).
# Paths are RELATIVE TO experiments/ and must start with E29_acoustic_factor_3D/ or be E28_acoustic_factor_F123/code/e28_weights.py.
# Refuses CR bytes / control characters / missing trailing LF; ONE ssh call (timeout 60, never retried); refuses while an
# ORCD_DOWN marker exists.  Remote logic goes through 'bash -s' on stdin (check_orcd_calls rule).
set -e
L="$(cd "$(dirname "$0")" && pwd)"; X="$(cd "$L/../.." && pwd)"
for _m in "$X/E27_order4_recovery/results/ORCD_DOWN" "$X/E11_overnight_autonomy/ORCD_DOWN"; do [ -e "$_m" ] && { echo "ORCD_DOWN marker present ($_m): refusing" >&2; exit 97; }; done
bash "$X/E27_order4_recovery/code/check_orcd_calls.sh" "$L" >/dev/null || { bash "$X/E27_order4_recovery/code/check_orcd_calls.sh" "$L"; exit 5; }
cd "$X"
[ $# -gt 0 ] || { echo "usage: deploy_e29.sh <paths relative to experiments/>" >&2; exit 2; }
for f in "$@"; do case "$f" in E29_acoustic_factor_3D/*|E28_acoustic_factor_F123/code/e28_weights.py) ;; *) echo "refused path $f" >&2; exit 2;; esac; done
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments'
P="$L/.deploy_payload_e29.sh"; MARK='__EOF_E29__'
{
  echo "set -e; cd $R; mkdir -p E29_acoustic_factor_3D/code E29_acoustic_factor_3D/logs; mkdir -p /orcd/pool/005/sanaamz/E29/results; [ -e E29_acoustic_factor_3D/results ] || ln -s /orcd/pool/005/sanaamz/E29/results E29_acoustic_factor_3D/results"
  for f in "$@"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'mkdir -p %s; cat > %s.deploytmp <<%s\n' "$(dirname "$f")" "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x E29_acoustic_factor_3D/code/*.sh E29_acoustic_factor_3D/code/*.slurm 2>/dev/null || true"
  echo "sha256sum $*"
} > "$P"
LOCAL=$(sha256sum "$@" | sed 's# [*]#  #' | sort)
REMOTE=$(timeout 60 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw 'bash -s' < "$P" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1; fi
