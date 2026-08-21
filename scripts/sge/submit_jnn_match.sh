#!/bin/bash
# submit_jnn_match.sh -- I18 three-job unit for the jnnmatch arm (a12t).
#
# Fixes the 2026-08-21 sweep FAIL: jnn_match_a12_job.sh was a BARE trainer
# submission (no LIVE/FINALIZE monitors, no NaN sidecar, no digest, no logs
# routing, no -m/-M) -- a violation of the 2026-07-19 NaN policy. This
# wrapper follows the submit_w31_p3_certv2.sh pattern: trainer (ibgpu.q) +
# LIVE monitor (all.q, no hold) + FINALIZE monitor (all.q, -hold_jid,
# QG_MONITOR_FINALIZE=1), T2 baseline card, branch logs/.
# The monitors carry the 2026-08-21 fixes: ep0 train=inf no longer false-
# EXPLODEs, the finalize stale-marker suppression is closed, and the new
# STAB-REGRESSION trigger watches fb_s*/n_blown_val.
# Acceptance after landing: eval_deriv_by_root (--grad-kernel from ckpt) ->
# accept_ft_gate (now Ndot+Nddot by default) via the p2_final_eval_job path.
# Usage: submit_jnn_match.sh [--go]   (dry-run default)

set -euo pipefail

QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
W="$QG_ROOT/qg-wiener-conditioning"
LOGS="$W/logs"
CARD="$W/diagnostics/baseline_cards/T2_rollout.json"

D=data/ensemble_N5_7lag
CK="$D/training_runs/deriv7_cond_local_w31/best.pt"
BASECSV="$D/training_runs/deriv7_cond_local_w31/eval_by_root_val.csv"
RN="jnn_match_a12t"

GO=0
while [ $# -gt 0 ]; do
    case "$1" in
        --go) GO=1 ;;
        *) echo "ERROR: unknown arg '$1' (only --go accepted)" >&2; exit 2 ;;
    esac
    shift
done
cd "$W"
[ -e "training/$CK" ] || { echo "MISSING warm ckpt training/$CK" >&2; exit 1; }
[ -e "training/$BASECSV" ] || { echo "MISSING baseline table training/$BASECSV (trust anchor source)" >&2; exit 1; }
[ -e "$CARD" ] || { echo "MISSING baseline card $CARD" >&2; exit 1; }
[ -d "training/$D/training_runs/$RN" ] && { echo "EXISTS: $RN" >&2; exit 1; }
echo "[preflight] warm=w31 ep32 + trust baselines + T2 card OK"
echo "[preflight] jnnmatch lam 10 + rho-hinge 1.0 + probe-iters 3 + premise guard; trust anchor 1.2/10%; equal-care score"
if [ "$GO" -ne 1 ]; then echo "DRY RUN (1 unit, est 6-9 GPU-h)"; exit 0; fi
mkdir -p "$LOGS"

TRAIN=$(qsub -terse -N "jnnA12t_TRN" -j y \
        -m ea -M "${QG_NOTIFY_EMAIL:-sanaamz@mit.edu}" \
        -o "$LOGS/jnnA12t_TRN.\$JOB_ID.log" \
        scripts/sge/jnn_match_a12_job.sh)
LIVE=$(qsub -terse -q all.q -N "jnnA12t_L" -j y \
       -o "$LOGS/jnnA12t_L.\$JOB_ID.log" \
       scripts/sge/monitor_training_job.sh \
       "training/$D/training_runs/$RN" wiener "$TRAIN" \
       "$CARD" "$LOGS/jnnA12t_TRN.$TRAIN.log")
FINAL=$(qsub -terse -q all.q -N "jnnA12t_F" -hold_jid "$TRAIN" \
        -v QG_MONITOR_FINALIZE=1 -j y \
        -o "$LOGS/jnnA12t_F.\$JOB_ID.log" \
        scripts/sge/monitor_training_job.sh \
        "training/$D/training_runs/$RN" wiener "$TRAIN" \
        "$CARD" "$LOGS/jnnA12t_TRN.$TRAIN.log")
echo "I18 unit $RN (jnnmatch hardened: premise guard + rho hinge + trust anchor + equal-care score): trainer $TRAIN live $LIVE final $FINAL"
