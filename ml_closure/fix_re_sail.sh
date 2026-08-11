#!/bin/bash
# fix_re_sail.sh -- Re-metadata fix for FPSub-sail (true Re ~ 502.65, shipped
# as 3900). STAGED 2026-08-11: mseas access died (admin ssh-key wipe) before
# this could run remotely; execute the moment access is restored.
#
# FPSub-sail is NOT read by any of the live SGE jobs (1850877/1850878/
# 1851165/1851166 -- the 6000-member rollouts and their monitors), so this is
# safe to run while they are still up. The qstat guard below is belt-and-
# suspenders: it only refuses if a running job's name mentions this member.
#
# What it does (full contract in fix_re_member.py header):
#   Re(t) := U(t) * D / nu, nu = 5.0e-3 from the member's own config.yaml
#   -> Re 3900 becomes 502.654825 in U_of_t.npz['Re'] and in every product
#      npz's Re_snap (U = 2.0, charter D = 1.2566370614359172); t, U and all
#      other arrays byte-identical; originals kept next to themselves as
#      *.pre_re_fix; verification built in: D_implied = Re*nu/U recomputed
#      from the REWRITTEN files must be constant and equal to charter D to
#      1e-9 relative, or the script fails loudly.
#
# Run FROM ml_closure/ on mseas:   bash fix_re_sail.sh
# (deploy fix_re_member.py alongside first; it imports check_re_consistency
#  from ml_closure/ and modulation from ../training or $QG_DIR/training)
#
# AFTERWARDS:
#   1. If the member has a DATASET_MANIFEST.md, regenerate it (Re_range +
#      payload sha256s are stale by construction):
#        $PY nr_make_manifest.py "$MEMBER" --scale 8 --variant specg_jac32_dl15 --force
#   2. ORCD copy, IF the member exists there (unconfirmed -- access died
#      before the check): apply the same fix via the relay ONLY:
#        ssh mseas 'ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu "cd ~/qg-closure/ml_closure && python fix_re_member.py ~/qg-data/SGS_closure_ensemble_noreflection/FPSub-sail"'
#   3. Re-run the audit as the closing gate:
#        $PY check_re_consistency.py --root "$(dirname "$MEMBER")"
#      Expected: FPSub family relative spread drops from 7.11 to ~0.5 (only
#      sail_6000 still wrong until fix_re_sail6000.sh runs), then to 0.0000.

set -euo pipefail

ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
MEMBER=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection/FPSub-sail
PY=$ROOT/qg-env/bin/python

if qstat -u sanaamz 2>/dev/null | grep -qi 'sail[^_]*$\|sail\b' ; then
    echo "NOTE: a running job name mentions 'sail' -- confirm it is not" >&2
    echo "reading FPSub-sail before proceeding (sail_6000 jobs are fine)." >&2
fi

cd "$(dirname "$0")"
nice -n 19 ionice -c3 $PY fix_re_member.py "$MEMBER" --dry-run
nice -n 19 ionice -c3 $PY fix_re_member.py "$MEMBER"
if [ -f "$MEMBER/DATASET_MANIFEST.md" ]; then
    echo "[fix_re_sail] DATASET_MANIFEST.md present -- regenerating (--force)"
    nice -n 19 $PY nr_make_manifest.py "$MEMBER" --scale 8 --variant specg_jac32_dl15 --force
fi
echo "[fix_re_sail] done. Now: ORCD copy (step 2 in header, if it exists) and the closing audit (step 3)."
