#!/bin/bash
# ORDER R submit chain — a-posteriori rollout, spatial closure.
# Usage: ./submit_rollout_piff.sh <member_run_dir> <ckpt> [t0 ...]
#   Phase R2 (default): fires ONLY arms none + true_closure from t0=100 —
#     the truth-injection gate. NN arms are NOT submitted until the R2
#     verdict is read (acceptance: true tracks fDNS visibly longer than
#     none; else the coupling is wrong — STOP).
#   Phase R3: R3=1 ./submit_rollout_piff.sh ... fires all three arms from
#     ICs 100.0 106.7 113.3 (>=3 ICs over the val window) + the metrics job
#     held on the arms.
# SGE rules: -q ibgpu.q -l gpu=1 only; no h_vmem; monitors wired at submit
# time (I23/I24); NaN policy is in-process (rollout_piff exits 9 + marker).
set -euo pipefail
RUN_DIR=$1; CKPT=$2; shift 2 || true
ICS=${*:-"100.0"}
[ "${R3:-0}" = "1" ] && ICS=${*:-"100.0 106.7 113.3"}
MEMBER=$(basename "$RUN_DIR")
STAMP=$(date +%m%d%H%M)
# submit from the BRANCH ROOT (matches submit_cnn.sh): job-script paths
# scripts/sge/... resolve here, -o logs/... lands in branch-root logs/ per
# I23. Tool args (reports/..., runs_piff/...) resolve at RUNTIME under
# ml_closure because piff_tool_job.sh cd's there — producer and consumers
# below use the same relative form, so they stay consistent.
B=$(cd "$(dirname "$0")/../.." && pwd)
cd "$B"
mkdir -p logs

ARMS="none true_closure"
[ "${R3:-0}" = "1" ] && ARMS="none true_closure nn_closure"

# ORDER F: fDNS force extraction + F3 health certificate (mandatory on the
# const member BEFORE any cross-arm comparison) — one job per submit,
# all.q (diagnostics never on GPU)
qsub -q all.q -N "roFdns" -j y -cwd -V \
  -o "logs/force_fdns_${MEMBER}_$STAMP.\$JOB_ID.log" \
  scripts/sge/piff_tool_job.sh force_extraction.py \
  --run-dir "$RUN_DIR" --ckpt "$CKPT" --t-lo 30.0 \
  --outdir "reports/force_fdns_${MEMBER}_$STAMP" >/dev/null
echo "fDNS force extraction submitted (F3 certificate gate)"

for T0 in $ICS; do
  HOLD_IDS=""            # per-IC holds (reviewer note 9)
  for ARM in $ARMS; do
    RN="rollout_${MEMBER}_${ARM}_t${T0/./p}_$STAMP"
    OD="reports/$RN"
    # I23b digest: piff_tool_job's QG_DIGEST_RUN hook emits start/fail
    # events; rollout_piff writes status.md/summary.md itself
    JID=$(qsub -terse -q ibgpu.q -l gpu=1 -N "ro${ARM:0:2}${T0/.*/}" -j y -cwd -V \
      -v QG_DIGEST_RUN="$RN" \
      -o "logs/$RN.\$JOB_ID.log" scripts/sge/piff_tool_job.sh \
      rollout_piff.py --run-dir "$RUN_DIR" --mode "$ARM" --ckpt "$CKPT" \
      --coarse-n 512 --t0 "$T0" --outdir "$OD" | tail -1)
    HOLD_IDS="$HOLD_IDS,$JID"
    echo "submitted $RN job $JID"
    # ORDER F per-arm force extraction (held on the arm; arm eta from the
    # rollout's coarse config — same run_dir config, coarse dt via
    # eta_from_config)
    qsub -q all.q -N "roF$JID" -hold_jid "$JID" -j y -cwd -V \
      -o "logs/force_${RN}.\$JOB_ID.log" \
      scripts/sge/piff_tool_job.sh force_extraction.py \
      --run-dir "$RUN_DIR" --ckpt "$CKPT" --rollout-dir "$OD" \
      --outdir "reports/force_${RN}" >/dev/null
  done
  if [ "${R3:-0}" = "1" ]; then
    T=${T0/./p}
    qsub -q all.q -N "roMET$T" -hold_jid "${HOLD_IDS#,}" -j y -cwd -V \
      -o "logs/rollout_metrics_${MEMBER}_t${T}.\$JOB_ID.log" \
      scripts/sge/piff_tool_job.sh rollout_metrics.py \
      --none-dir "reports/rollout_${MEMBER}_none_t${T}_$STAMP" \
      --true-dir "reports/rollout_${MEMBER}_true_closure_t${T}_$STAMP" \
      --nn-dir "reports/rollout_${MEMBER}_nn_closure_t${T}_$STAMP" \
      --run-dir "$RUN_DIR" --ckpt "$CKPT" \
      --outdir "reports/rollout_${MEMBER}_metrics_t${T}_$STAMP"
    echo "metrics job held on this IC's arms for t0=$T0"
  fi
done
[ "${R3:-0}" = "1" ] || \
  echo "R2 phase: none + true_closure only. Read the R2 verdict before R3=1."
