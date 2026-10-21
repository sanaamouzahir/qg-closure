#!/bin/bash
#SBATCH --job-name=hoi-sA
#SBATCH --output=logs/stageA_%x_%A_%a.out
# Stage A on ORCD (20 Oct, Sanaa's overnight order): step records with Jf1 + per-pass records -> shard pack -> index -> torch
# ML-NP (np3) and ML-N (passnet3). The same code as the mseas package (scripts/submit_stageA.sh there); ONE file, two modes.
#
#  SUBMIT mode (bash, login node, from the deploy root = the folder that holds HighOrderIntegration/):
#     bash scripts/orcd_stageA.sbatch                       # plan + the sbatch lines, nothing submitted
#     SUBMIT=1 bash scripts/orcd_stageA.sbatch              # steps, passes -> pack (afterok both) -> index (afterok) -> np, passnet (afterok)
#     ONLY=pack,index,np,passnet HOLD=<jobid> SUBMIT=1 bash scripts/orcd_stageA.sbatch   # subset; HOLD = extra afterok on every job
#   Arrays: steps / passes 0..NTRAIN+NVAL-1 (pack k of the split = datasets.pack_plan, longest-first), CPU on
#   mit_normal,mit_preemptable with --requeue (a preempted task restarts; finished runs are skipped); pack 0..PTRAIN+PVAL-1; index
#   single; np / passnet one GPU each on mit_normal_gpu (6 h limit: the trainer stops at MAX_HOURS and the job resubmits itself
#   with --resume, at most MAX_RESUBMITS times).
#  TASK mode (inside Slurm; MODE set by the submit mode): steps | passes | pack | index | np | passnet.
#
# Environment (defaults):
#   HOI_ROOT=/home/sanaamz/scratch/HighOrderIntegration -> HOI_DATA=$HOI_ROOT/data/stageA/data_qexact, HOI_STAGEA_PACK=$HOI_ROOT/data/stageA/packed
#   HOI_MODELS=<deploy root>/models_stageA   GEN_VENV (generation + pack, numpy/scipy) = ~/Stable_implicit_ML_augmented_time_integration_scheme/env
#   TRAIN_VENV (torch) = ~/envs/stageA     NTRAIN=36 NVAL=4 PTRAIN=16 PVAL=2 PACK_DTYPE=float32 PACK_KMAX=8 KMAX=8 WORKERS=4
#   TRAIN_DTYPE=float32 MAX_HOURS=5.5 MAX_RESUBMITS=6 FAMILIES= MAX_PER_SETTING= EPOCHS=
#   Generation settings = the qexact records: rHEM3, HOI_STOP_BOUND=exact (picard_rate 0.9 in the code), HOI_DATA_BACKEND=banded, theta 0.1.
set -uo pipefail

ROOTDIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOTDIR"
GEN_VENV="${GEN_VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}"
TRAIN_VENV="${TRAIN_VENV:-/home/sanaamz/envs/stageA}"      # torch cu128 (20 Oct: qg-env-wiener cu130 fails CUDA init on L40S)
export HOI_ROOT="${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}"
case "$HOI_ROOT" in ""|"/"|"//") echo "ERROR: HOI_ROOT='$HOI_ROOT'" >&2; exit 2 ;; esac
export HOI_DATA="$HOI_ROOT/data/stageA/data_qexact" HOI_STAGEA_PACK="$HOI_ROOT/data/stageA/packed"
export HOI_STOP_BOUND=exact HOI_DATA_BACKEND=banded HOI_DATA_LEGACY="${HOI_DATA_LEGACY:-$HOI_ROOT/data_legacy}"
export HOI_MODELS="${HOI_MODELS:-$ROOTDIR/models_stageA}"
unset HOI_NET_MAP
NTRAIN="${NTRAIN:-36}"; NVAL="${NVAL:-4}"; PTRAIN="${PTRAIN:-16}"; PVAL="${PVAL:-2}"
PACK_DTYPE="${PACK_DTYPE:-float32}"; PACK_KMAX="${PACK_KMAX:-8}"; KMAX="${KMAX:-8}"; WORKERS="${WORKERS:-4}"; TRAIN_DTYPE="${TRAIN_DTYPE:-float32}"
MAX_HOURS="${MAX_HOURS:-5.5}"; MAX_RESUBMITS="${MAX_RESUBMITS:-6}"; RESUBMIT_N="${RESUBMIT_N:-0}"; RESUME="${RESUME:-0}"
FAMILIES="${FAMILIES:-}"; MAX_PER_SETTING="${MAX_PER_SETTING:-}"; EPOCHS="${EPOCHS:-}"
DC="$ROOTDIR/../../DEPLOYED_COMMIT.txt"; [ -f "$DC" ] || DC="$ROOTDIR/DEPLOYED_COMMIT.txt"
export HOI_GIT_HASH="${HOI_GIT_HASH:-$( [ -f "$DC" ] && head -1 "$DC" | awk '{print $1}' || echo unknown)}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SELF="$ROOTDIR/scripts/orcd_stageA.sbatch"

if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${MODE:-}" ]; then
  # ================================================================ TASK mode ================================================
  T0=$(date +%s)
  case "$MODE" in np|passnet) VENV="$TRAIN_VENV" ;; *) VENV="$GEN_VENV" ;; esac
  [ -f "$VENV/bin/activate" ] || { echo "ERROR: VENV '$VENV' has no bin/activate" >&2; exit 2; }
  source "$VENV/bin/activate"
  echo "job=$SLURM_JOB_ID array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} node=$(hostname) MODE=$MODE commit=$HOI_GIT_HASH venv=$VENV python=$(command -v python3)"
  echo "HOI_DATA=$HOI_DATA HOI_STAGEA_PACK=$HOI_STAGEA_PACK HOI_MODELS=$HOI_MODELS HOI_DATA_BACKEND=$HOI_DATA_BACKEND HOI_STOP_BOUND=$HOI_STOP_BOUND restart=${SLURM_RESTART_COUNT:-0}"
  split_of() { local k="$1" nt="$2" nv="$3"; if [ "$k" -lt "$nt" ]; then echo "train $k $nt"; elif [ "$k" -lt $(( nt + nv )) ]; then echo "val $(( k - nt )) $nv"; else return 1; fi; }
  RC=0
  case "$MODE" in
    steps|passes)
      x=$(split_of "${SLURM_ARRAY_TASK_ID:?array task}" "$NTRAIN" "$NVAL") || { echo "ERROR: task out of range" >&2; exit 2; }
      read -r SPLIT K N <<< "$x"; mkdir -p "$HOI_DATA/$SPLIT"
      if [ "$MODE" = steps ]; then
        echo "+ python3 -m HighOrderIntegration.ml.training.datasets generate_pack $SPLIT $K $N --retry-failed"
        python3 -m HighOrderIntegration.ml.training.datasets generate_pack "$SPLIT" "$K" "$N" --retry-failed || RC=$?
      else
        export HOI_PASS_STORE_KMAX="$PACK_KMAX"          # pass records k <= PACK_KMAX kept on disk; u* from the full 1e-12 iteration
        echo "+ HOI_PASS_STORE_KMAX=$PACK_KMAX python3 -m HighOrderIntegration.ml.training.passdata generate_pack $SPLIT $K $N --retry-failed"
        python3 -m HighOrderIntegration.ml.training.passdata generate_pack "$SPLIT" "$K" "$N" --retry-failed || RC=$?
      fi
      [ "$RC" = 5 ] && echo "some runs of this pack failed (exit 5): resubmit the array (finished runs are skipped, failed ones retried)"
      ;;
    pack)
      x=$(split_of "${SLURM_ARRAY_TASK_ID:?array task}" "$PTRAIN" "$PVAL") || { echo "ERROR: task out of range" >&2; exit 2; }
      read -r SPLIT K N <<< "$x"
      echo "+ python3 -m HighOrderIntegration.ml.training.stageA_pack pack all $SPLIT $K $N --dtype $PACK_DTYPE --kmax $PACK_KMAX"
      python3 -m HighOrderIntegration.ml.training.stageA_pack pack all "$SPLIT" "$K" "$N" --dtype "$PACK_DTYPE" --kmax "$PACK_KMAX" || RC=$?
      ;;
    index)
      R1=0; R2=0
      python3 -m HighOrderIntegration.ml.training.stageA_pack finalize all train --ntasks "$PTRAIN" || R1=$?
      python3 -m HighOrderIntegration.ml.training.stageA_pack finalize all val --ntasks "$PVAL" || R2=$?
      for lane in np passnet; do for sp in train val; do echo "---- $lane/$sp precision.csv"; head -60 "$HOI_STAGEA_PACK/$lane/$sp/precision.csv" 2>/dev/null || echo "(missing)"; done; done
      for r in $R1 $R2; do case "$r" in 0|4) ;; *) RC=$r ;; esac; done
      if [ "$RC" = 0 ] && { [ "$R1" = 4 ] || [ "$R2" = 4 ]; }; then echo "WARNING: PRECISION or DROP (>0.1 % of a cell) FLAGGED (rc 4): training not blocked; read precision.csv (drop counts per cell)"; fi
      ;;
    np|passnet)
      NET=np3; ARCH=small; [ "$MODE" = passnet ] && { NET=passnet3; ARCH=dil4; }
      python3 -c 'import torch, numpy; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count(), "numpy", numpy.__version__)'
      # GPU gate (coordinator 20 Oct): a GPU job without a working CUDA must not train on the CPU silently
      python3 -c 'import sys, torch; ok = torch.cuda.is_available() and float(torch.zeros(3, device="cuda").sum()) == 0.0; sys.exit(0 if ok else 3)' \
        || { echo "ERROR: torch.cuda is not available on $(hostname) (venv $VENV): exit 3, nothing trained" >&2; exit 3; }
      nvidia-smi -L 2>/dev/null || true
      mkdir -p "$HOI_MODELS"
      if [ "$RESUME" != 1 ] && [ -e "$HOI_MODELS/$NET" ]; then BK="$HOI_MODELS/$NET.prev_$(date -u +%Y%m%dT%H%M%SZ)"; mv "$HOI_MODELS/$NET" "$BK"; echo "previous net moved to $BK"; fi
      OPT=(--arch "$ARCH" --train train --val val --workers "$WORKERS" --dtype "$TRAIN_DTYPE" --max-hours "$MAX_HOURS")
      [ "$MODE" = passnet ] && OPT+=(--kmax "$KMAX")
      [ -n "$FAMILIES" ] && OPT+=(--families "$FAMILIES")
      [ -n "$MAX_PER_SETTING" ] && OPT+=(--max-per-setting "$MAX_PER_SETTING")
      [ -n "$EPOCHS" ] && OPT+=(--epochs "$EPOCHS")
      [ "$RESUME" = 1 ] && OPT+=(--resume)
      echo "+ python3 -m HighOrderIntegration.ml.training.stageA_torch $MODE $NET ${OPT[*]}"
      python3 -m HighOrderIntegration.ml.training.stageA_torch "$MODE" "$NET" "${OPT[@]}" || RC=$?
      if [ "$RC" = 0 ]; then
        SBW=$(python3 -c 'import json, sys; print(int(bool(json.load(open(sys.argv[1])).get("stopped_by_wall"))))' "$HOI_MODELS/$NET/manifest.json" 2>/dev/null || echo 0)
        if [ "$SBW" = 1 ]; then
          if [ "$RESUBMIT_N" -lt "$MAX_RESUBMITS" ]; then
            NID=$(sbatch --parsable --job-name="hoi-sA-$MODE" --partition=mit_normal_gpu --gres=gpu:1 --cpus-per-task=$(( WORKERS + 1 )) --mem=32G --time=06:00:00 ${GPU_EXCLUDE:+--exclude=$GPU_EXCLUDE} \
                  --export=ALL,MODE=$MODE,RESUME=1,RESUBMIT_N=$(( RESUBMIT_N + 1 )) "$SELF")
            echo "stopped by the wall budget: resubmitted with --resume as job $NID (resubmit $(( RESUBMIT_N + 1 )) of $MAX_RESUBMITS)"
          else echo "stopped by the wall budget and MAX_RESUBMITS=$MAX_RESUBMITS reached: best weights so far are exported"; fi
        fi
      fi
      ;;
    *) echo "ERROR: unknown MODE=$MODE" >&2; exit 2 ;;
  esac
  echo "done MODE=$MODE rc=$RC ($(( $(date +%s) - T0 )) s)"
  exit "$RC"
fi

# ================================================================ SUBMIT mode ==================================================
[ -z "${SLURM_JOB_ID:-}" ] || { echo "ERROR: run the submit mode with bash on the login node" >&2; exit 2; }
ONLY="${ONLY:-steps,passes,pack,index,np,passnet}"; HOLD="${HOLD:-}"; SUBMIT="${SUBMIT:-0}"
want() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
for f in HighOrderIntegration/ml/training/stageA_pack.py HighOrderIntegration/ml/training/stageA_torch.py HighOrderIntegration/ml/training/passdata.py; do
  [ -f "$f" ] || { echo "ERROR: $ROOTDIR/$f missing: run from the deploy root" >&2; exit 2; }; done
mkdir -p logs "$HOI_DATA" "$HOI_STAGEA_PACK" "$HOI_MODELS"
NT=$(( NTRAIN + NVAL )); NP=$(( PTRAIN + PVAL ))
EXP="ALL,NTRAIN=$NTRAIN,NVAL=$NVAL,PTRAIN=$PTRAIN,PVAL=$PVAL,PACK_DTYPE=$PACK_DTYPE,PACK_KMAX=$PACK_KMAX,KMAX=$KMAX,WORKERS=$WORKERS,TRAIN_DTYPE=$TRAIN_DTYPE,MAX_HOURS=$MAX_HOURS,MAX_RESUBMITS=$MAX_RESUBMITS,HOI_MODELS=$HOI_MODELS,HOI_ROOT=$HOI_ROOT${GPU_EXCLUDE:+,GPU_EXCLUDE=$GPU_EXCLUDE}"
CPU=(--partition=mit_normal,mit_preemptable --requeue --cpus-per-task=1)
GPU=(--partition=mit_normal_gpu --gres=gpu:1 --cpus-per-task=$(( WORKERS + 1 )) --mem=32G --time=06:00:00 ${GPU_EXCLUDE:+--exclude=$GPU_EXCLUDE})   # GPU_EXCLUDE: nodes whose CUDA init fails (20 Oct: node3006)
dep() { local l="" p; for p in "$@"; do [ "$p" = - ] || l="${l:+$l:}$p"; done; [ -n "$HOLD" ] && l="${l:+$l:}$HOLD"; [ -n "$l" ] && echo "--dependency=afterok:$l"; }
sub() {  # sub <name> <mode> <sbatch args...> -> ID
  local name="$1" mode="$2"; shift 2
  local cmd=(sbatch --parsable --job-name="hoi-sA-$name" "$@" --export="$EXP,MODE=$mode${FAMILIES:+,FAMILIES=$FAMILIES}${MAX_PER_SETTING:+,MAX_PER_SETTING=$MAX_PER_SETTING}${EPOCHS:+,EPOCHS=$EPOCHS}" "$SELF")
  echo "${cmd[*]}"
  if [ "$SUBMIT" != 1 ]; then ID="DRY_$name"; return 0; fi
  ID=$("${cmd[@]}") || { echo "ERROR: sbatch refused $name" >&2; exit 3; }
  ID="${ID%%;*}"; case "$ID" in ''|*[!0-9]*) echo "ERROR: sbatch gave '$ID' for $name" >&2; exit 3 ;; esac
  echo "submitted $name: $ID"
}
echo "Stage A ORCD: root=$ROOTDIR commit=$HOI_GIT_HASH HOI_DATA=$HOI_DATA pack=$HOI_STAGEA_PACK models=$HOI_MODELS gen_venv=$GEN_VENV train_venv=$TRAIN_VENV"
echo "  steps/passes array 0-$(( NT - 1 )) (train $NTRAIN packs, val $NVAL), pack array 0-$(( NP - 1 )) (train $PTRAIN, val $PVAL), dtype $PACK_DTYPE, kmax $PACK_KMAX/$KMAX"
J1=-; J2=-; J3=-; J4=-; J5=-; J6=-
if want steps;   then sub steps steps   "${CPU[@]}" --mem=4G --time=03:00:00 --array=0-$(( NT - 1 )) $(dep);                 J1=$ID; fi
if want passes;  then sub passes passes "${CPU[@]}" --mem=6G --time=06:00:00 --array=0-$(( NT - 1 )) $(dep);                 J2=$ID; fi
if want pack;    then sub pack pack     "${CPU[@]}" --mem=8G --time=03:00:00 --array=0-$(( NP - 1 )) $(dep "$J1" "$J2");      J3=$ID; fi
if want index;   then sub index index   "${CPU[@]}" --mem=8G --time=00:30:00 $(dep "$J3");                                   J4=$ID; fi
if want np;      then sub np np         "${GPU[@]}" $(dep "$J4");                                                            J5=$ID; fi
if want passnet; then sub passnet passnet "${GPU[@]}" $(dep "$J4");                                                          J6=$ID; fi
[ "$SUBMIT" = 1 ] || echo "(plan only: SUBMIT=1 to submit)"
echo "JOBID steps $J1 passes $J2 pack $J3 index $J4 np $J5 passnet $J6"
