#!/bin/bash
#SBATCH --job-name=hoi-train
#SBATCH --partition=mit_normal_gpu            # ORCD GPU partition, 6 h cap (specs/reports/S2_launcher.md)
#SBATCH --gres=gpu:l40s:1                     # override on the command line, e.g. sbatch --gres=gpu:1 ...
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:50:00                       # under the 6 h cap; trainers checkpoint the full resume state every epoch (RESUME below)
#SBATCH --output=logs/train_%j.out
#
# Three modes. Run sbatch from the repo root (cd "$SLURM_SUBMIT_DIR").
#
#  MODE=accept  sbatch scripts/orcd_train.sbatch
#     The D.5 acceptance runs on the LEGACY data (HOI_DATA_LEGACY): round-trip test, the FIXED-EPOCH curve check (numpy
#     vs JAX, 50 epochs, same seed and batch order, plus a one-ulp JAX-vs-JAX control; ruling 19 Oct R1: <= 1e-12 before the
#     control's divergence onset, <= 10x the control gap after), the 5-seed numpy and
#     JAX early-stopped runs of both nets, the D.5.2 rule (curves match AND |dmean| <= 2 sigma_numpy), and the seed-0 JAX nets saved as estimator3_jaxlegacy and
#     predictor3_jaxlegacy (for the D.5.3 regression of SANAA5-ML-jaxlegacy). It writes the D5_* reports to $HOI_ROOT/results/training/{json,csv}/D5/ (R7) but
#     NOT the marker: after D.5.3 has passed, run on a CPU node (no JAX needed):
#        python -m HighOrderIntegration.ml.training.acceptance_jax mark --d53 <D.5.3 result json>
#     which writes $HOI_MODELS/D5_ACCEPTED.json only if round-trip, fixed-epoch curves, the D.5.2 rule, D.5.3 and both leak
#     audits pass (a seed outside the band, accepted because the curves match, is recorded in the marker).
#
#  MODE=carry FROM=<old marker>  sbatch --partition=mit_normal --gres=none --cpus-per-task=4 --mem=16G --time=01:00:00 scripts/orcd_train.sbatch
#     R20/R20a carry-forward: acceptance_jax carry --from "$FROM" writes $HOI_MODELS/D5_ACCEPTED.json for THIS deploy from
#     the accepted marker of an earlier deploy (FROM is required, e.g. ~/hoi_v2_673d8444_r2/models/D5_ACCEPTED.json), with
#     no new acceptance run; it refuses unless the data fingerprint is the same and the CARRY_TESTS bit-identity tests pass
#     here (pytest on JAX, so a compute node, never the login node). CPU only: the tests are tiny f64 runs compared bit
#     for bit with golden bytes made on CPU, so JAX_PLATFORMS=cpu is forced (no GPU; override the GPU header as shown).
#     Then check-marker must accept the new marker. Submit from the NEW deploy's root (HOI_MODELS as the trainers use).
#
#  MODE=train NAME=v2  sbatch scripts/orcd_train.sbatch        (default)
#     The ensemble nets estimator3_<NAME>, predictor3_<NAME>. REFUSES to start unless (1) leak_audit --on-disk is green
#     (it fails on an empty data root) and (2) $HOI_MODELS/D5_ACCEPTED.json is valid for THIS code and data (check-marker
#     recomputes the code sha256 / git commit, the data roots and the legacy record counts). The trainers repeat the same
#     gate at startup, so running them by hand is gated too. The marker path is fixed: there is no MARKER override.
#
# Environment (optional):
#   VENV        venv to activate (default: the existing ORCD JAX venv, ruling 3)
#   HOI_ROOT    data/results root (default /home/sanaamz/scratch/HighOrderIntegration; $SCRATCH is unset on ORCD)
#   HOI_DATA_LEGACY  legacy data root (default $HOI_ROOT/data_legacy)
#   HOI_MODELS  where nets are written AND read by the benchmark (default: the repo's models/)
#   MAX_RECORDS (default 100000; 'all' = no subsample), BALANCE (redistribute | equal; default redistribute), SEED (default 0),
#   SIZE (default small), FAMILIES (e.g. F1 or F1,F3; default all), EXCLUDE_M (e.g. 1024: drop that M from train AND val)
#   RESUME (default 1): pass --resume to both trainers. Each trainer writes models/<net>/train_state.pkl at the end of EVERY
#               epoch (params, Adam m/v/t, lr, next epoch, patience counter, best weights, history, Generator state), so
#               a job killed by --time or a maintenance is continued, bit-identically, by resubmitting the SAME command
#               (same NAME and settings; another config or other data is refused). A net whose state is finished and
#               whose manifest is complete is skipped. RESUME=0: no flag (refused if a state exists).
#   FRESH=1     pass --fresh instead: the old state is moved aside and both nets start over.
# Ablations (spec D.4 item 3; each its own NAME, so its own models + manifest):
#   NAME=v2_F1only  FAMILIES=F1      sbatch scripts/orcd_train.sbatch     per-family (does F3 data help F1? also F1,F3)
#   NAME=v2_noM1024 EXCLUDE_M=1024   sbatch scripts/orcd_train.sbatch     resolution transfer
#   NAME=v2_K3e4    MAX_RECORDS=30000 sbatch scripts/orcd_train.sbatch    K = 3e4 (1e5 = the v2 run; MAX_RECORDS=all = every record)
#   NAME=v2_tiny2   SIZE=tiny2       sbatch scripts/orcd_train.sbatch     predictor size
# ML-2b estimator loss (19 Oct; default unset = the v2 MSE loss, unchanged):
#   EST_LOSS=asym (UNDER_WEIGHT, default 3) adds --loss asym --under-weight W to the estimator trainer only;
#   EST_ONLY=1 skips the predictor (the arm reuses predictor3_v2):
#   NAME=v2est2 EST_LOSS=asym UNDER_WEIGHT=3 EST_ONLY=1 sbatch scripts/orcd_train.sbatch   -> estimator3_v2est2 (arm SANAA5-ML-est2)
# ML-1e tight targets (predictor only; the estimator of the arm stays estimator3_v2; needs scripts/orcd_tight.sbatch done):
#   NAME=v2_tight TARGET=u1_tight PRED_ONLY=1 sbatch scripts/orcd_train.sbatch   -> predictor3_v2_tight (arm SANAA5-ML-tight)
#   TARGET (default u1 = the production target, nothing passed), PRED_ONLY=1 skips the estimator, HOI_DATA_TIGHT (default $HOI_ROOT/data_tight)
# ML-1d size sweep (PRED_ONLY=1: train the predictor only; the estimator stays estimator3_v2),
#   one GPU job per size, everything else as the v2 run:
#   NAME=v2_s24 SIZE=s24 PRED_ONLY=1 sbatch scripts/orcd_train.sbatch     (also s8; s180 = predictor3_v2, s60 = predictor3_v2_tiny2: reused)
#   NAME=v2_reg FEATURES=reg PRED_ONLY=1 sbatch scripts/orcd_train.sbatch  ML-1c regime channels (arm SANAA5-ML-reg; predictor
#                                    only: the arm reuses estimator3_v2). FEATURES and PRED_ONLY default off (unchanged run).
# F3 predictor variants (Sanaa 20 Oct; predictor only, the estimator stays estimator3_v2; VARIANT unset = unchanged run):
#   NAME=v2_yscaled VARIANT=yscaled PRED_ONLY=1 sbatch scripts/orcd_train.sbatch   -> predictor3_v2_yscaled (target (u1-u_Q)/e_b,prev)
#   NAME=v2_hinge   VARIANT=hinge   PRED_ONLY=1 sbatch scripts/orcd_train.sbatch   -> predictor3_v2_hinge (hinge in the stop unit
#                                    + HINGE_LAMBDA (default 1.0) x v2 MSE). Both exclude records without a previous record.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
[ -f "$VENV/bin/activate" ] || { echo "VENV=$VENV has no bin/activate"; exit 2; }
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
export HOI_DATA_LEGACY=${HOI_DATA_LEGACY:-$HOI_ROOT/data_legacy}
export HOI_MODELS=${HOI_MODELS:-$SLURM_SUBMIT_DIR/models}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # the numpy seed runs share the 8 cores
MODE=${MODE:-train}; NAME=${NAME:-v2}
[ -z "${MARKER:-}" ] || { echo "MARKER is not an option (the marker is always \$HOI_MODELS/D5_ACCEPTED.json); unset it"; exit 2; }
echo "mode $MODE  host $(hostname)  python $(command -v python)  HOI_ROOT=$HOI_ROOT  HOI_MODELS=$HOI_MODELS  git $(git rev-parse --short HEAD 2>/dev/null || echo untracked)"
ACC="python -m HighOrderIntegration.ml.training.acceptance_jax"
LEG="--train legacy_train_small,legacy_train_small2,legacy_burgers_small --val legacy_val_clean,legacy_burgers_val"

if [ "$MODE" = accept ]; then
    $ACC roundtrip
    $ACC fixed-epoch est  || { echo "ACCEPTANCE FAILED: estimator fixed-epoch curves (see $HOI_ROOT/results/training/csv/D5/D5_fixed_epoch_est.csv)"; exit 1; }
    $ACC fixed-epoch pred || { echo "ACCEPTANCE FAILED: predictor fixed-epoch curves (see $HOI_ROOT/results/training/csv/D5/D5_fixed_epoch_pred.csv); see lockstep_jax.py for a step-by-step diagnosis"; exit 1; }
    $ACC seeds numpy est --workers 5 &  P1=$!          # CPU, in parallel with the GPU runs below
    $ACC seeds numpy pred --workers 5 & P2=$!
    $ACC seeds jax est
    $ACC seeds jax pred
    python -m HighOrderIntegration.ml.training.train_estimator_jax estimator3_jaxlegacy $LEG --seed 0 --numpy-perm --no-gate --fresh
    python -m HighOrderIntegration.ml.training.train_predictor_jax predictor3_jaxlegacy --size small $LEG --seed 0 --no-gate --fresh
    $ACC roundtrip --file "$HOI_MODELS/estimator3_jaxlegacy/weights.pkl" --arch estimator
    $ACC roundtrip --file "$HOI_MODELS/predictor3_jaxlegacy/weights.pkl" --arch small
    wait $P1; wait $P2
    $ACC compare || { echo "ACCEPTANCE FAILED: D.5.2 rule (see $HOI_ROOT/results/training/json/D5/D5_seedspread.json)"; exit 1; }
    echo "acceptance runs passed; next (CPU node): python -m HighOrderIntegration.ml.training.d53, then acceptance_jax mark --d53 <its json>"; exit 0
fi

if [ "$MODE" = carry ]; then
    [ -n "${FROM:-}" ] || { echo "MODE=carry needs FROM=<accepted D5_ACCEPTED.json of the earlier deploy>, e.g. FROM=\$HOME/hoi_v2_673d8444_r2/models/D5_ACCEPTED.json"; exit 2; }
    [ -f "$FROM" ] || { echo "FROM=$FROM is not a file"; exit 2; }
    export JAX_PLATFORMS=cpu                     # CARRY_TESTS compare CPU f64 runs bit for bit with CPU-made golden bytes
    $ACC carry --from "$FROM" || { echo "NOT CARRIED (see above); \$HOI_MODELS/D5_ACCEPTED.json unchanged"; exit 1; }
    $ACC check-marker || { echo "CARRY FAILED: the new marker at $HOI_MODELS/D5_ACCEPTED.json is not valid for this deploy"; exit 1; }
    echo "carried: $HOI_MODELS/D5_ACCEPTED.json (from $FROM)"; exit 0
fi

[ "$MODE" = train ] || { echo "unknown MODE=$MODE (accept | train | carry)"; exit 2; }
python -m HighOrderIntegration.ml.validation.leak_audit --on-disk || { echo "REFUSED: leak audit (definition or on-disk) not green"; exit 3; }
$ACC check-marker || { echo "REFUSED: no valid D.5 marker at $HOI_MODELS/D5_ACCEPTED.json"; exit 3; }
K=${MAX_RECORDS:-100000}; B=${BALANCE:-redistribute}; S=${SEED:-0}
X=(--balance "$B" --seed "$S"); [ "$K" = all ] || X+=(--max-records "$K")
[ -z "${FAMILIES:-}" ] || X+=(--families "$FAMILIES"); [ -z "${EXCLUDE_M:-}" ] || X+=(--exclude-M "$EXCLUDE_M")
if [ "${FRESH:-0}" = 1 ]; then X+=(--fresh); elif [ "${RESUME:-1}" = 1 ]; then X+=(--resume); fi
P=(); [ -z "${FEATURES:-}" ] || P+=(--features "$FEATURES")
[ -z "${VARIANT:-}" ] || P+=(--variant "$VARIANT" --hinge-lambda "${HINGE_LAMBDA:-1.0}")
[ -z "${TARGET:-}" ] || [ "$TARGET" = u1 ] || { export HOI_DATA_TIGHT=${HOI_DATA_TIGHT:-$HOI_ROOT/data_tight}; P+=(--target "$TARGET"); }
XE=(); [ -z "${EST_LOSS:-}" ] || XE+=(--loss "$EST_LOSS" --under-weight "${UNDER_WEIGHT:-3}")
[ "${PRED_ONLY:-0}" = 1 ] && [ "${EST_ONLY:-0}" = 1 ] && { echo "REFUSED: PRED_ONLY=1 and EST_ONLY=1 train nothing"; exit 1; }
echo "train NAME=$NAME SIZE=${SIZE:-small} FEATURES=${FEATURES:-} VARIANT=${VARIANT:-} TARGET=${TARGET:-u1} args: ${X[*]} predictor extra: ${P[*]:-} estimator extra: ${XE[*]:-} pred_only=${PRED_ONLY:-0} est_only=${EST_ONLY:-0}"
[ "${PRED_ONLY:-0}" = 1 ] || python -m HighOrderIntegration.ml.training.train_estimator_jax "estimator3_${NAME}" --train train --val val "${X[@]}" ${XE[@]+"${XE[@]}"}
[ "${EST_ONLY:-0}" = 1 ] && { echo "EST_ONLY=1: predictor not trained"; exit 0; }
python -m HighOrderIntegration.ml.training.train_predictor_jax "predictor3_${NAME}" --size "${SIZE:-small}" --train train --val val "${X[@]}" ${P[@]+"${P[@]}"}
