#!/bin/bash
# fix_re_sail6000.sh -- STAGED Re-metadata fix for FPSub-sail_6000.
#
# DO NOT RUN while SGE job 1850877 (LES-CNN rollout reading FPSub-sail_6000)
# is alive. The guard below refuses if the job is still in qstat.
#
# What it does (see fix_re_member.py header for the full contract):
#   Re(t) := U(t) * D / nu with the member's own config nu = 4.18867e-4
#   -> Re 3900 becomes ~6000.2 in U_of_t.npz['Re'] and every product npz's
#      Re_snap; t, U and all other arrays byte-identical; originals kept as
#      *.pre_re_fix; verification (D_implied == 1.2566370614 charter D,
#      constant) built into the script -- it fails loudly otherwise.
#
# Run FROM ml_closure/ on mseas:   bash fix_re_sail6000.sh
#
# AFTERWARDS (not automated here):
#   1. If the member has a DATASET_MANIFEST.md, regenerate it:
#        python nr_make_manifest.py "$MEMBER" --scale 8 --variant specg_jac32_dl15 --force
#      (its physics.Re_range and sha256 records are stale by construction).
#   2. The ORCD copy (~/qg-data/SGS_closure_ensemble_noreflection/FPSub-sail_6000)
#      carries the same defect in U_of_t.npz + product Re_snap, and its fresh
#      DATASET_MANIFEST.md records Re_range [3900, 3900] + the old payload
#      sha256s. Apply the same fix there via the relay ONLY:
#        ssh mseas 'ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu "cd <orcd repo>/ml_closure && python fix_re_member.py ~/qg-data/SGS_closure_ensemble_noreflection/FPSub-sail_6000 && python nr_make_manifest.py ~/qg-data/SGS_closure_ensemble_noreflection/FPSub-sail_6000 --scale 8 --variant specg_jac32_dl15 --force"'
#      -- but first confirm no ORCD job is reading that member either.
#   3. Any consumer that cached zeta = (Re_snap-3900)/1700 = 0 for this member
#      must be re-evaluated (the R5 audit list); the fixed label gives
#      zeta = 1.2354.

set -euo pipefail

ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
MEMBER=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection/FPSub-sail_6000
PY=$ROOT/qg-env/bin/python
BLOCKING_JOB=1850877

if qstat -j $BLOCKING_JOB >/dev/null 2>&1; then
    echo "REFUSING: SGE job $BLOCKING_JOB is still present in qstat and it" >&2
    echo "reads FPSub-sail_6000. Wait for the rollout to finish." >&2
    exit 1
fi

cd "$(dirname "$0")"
nice -n 19 ionice -c3 $PY fix_re_member.py "$MEMBER" --dry-run
nice -n 19 ionice -c3 $PY fix_re_member.py "$MEMBER"
if [ -f "$MEMBER/DATASET_MANIFEST.md" ]; then
    echo "[fix_re_sail6000] DATASET_MANIFEST.md present -- regenerating (--force)"
    nice -n 19 $PY nr_make_manifest.py "$MEMBER" --scale 8 --variant specg_jac32_dl15 --force
fi
echo "[fix_re_sail6000] mseas copy fixed. Now do the AFTERWARDS steps in the header (ORCD copy + manifest via relay; closing audit: $PY check_re_consistency.py --root $(dirname "$MEMBER"))."
