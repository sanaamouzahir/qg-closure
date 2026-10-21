#!/bin/bash
#$ -S /bin/bash
# scripts/submit_stageA.sh -- Stage A on SGE (v2, 20 Oct): step records with Jf1, per-pass records, the shard pack, its index, and the
# TORCH trainers (ML-NP np3, ML-N passnet3) on the GPU queue. ONE file: submitter and job (MODE=...).
#
# Usage (from anywhere; the script works from the bundle root):
#   bash scripts/submit_stageA.sh --dry-run               # print the six qsub lines, submit nothing (qsub not needed)
#   bash scripts/submit_stageA.sh                         # data/pack/index jobs to ib.q, training jobs to ibgpu.q -l gpu=1
#   bash scripts/submit_stageA.sh --queue ibcpu.q         # another CPU queue (ibamd.q is refused)
#   bash scripts/submit_stageA.sh --gpu-queue Q           # another GPU queue for the training jobs (ibamd.q is refused)
#   bash scripts/submit_stageA.sh --cpu-train             # training jobs on the CPU queue, no -l gpu=1 (trainer falls back to CPU)
#   bash scripts/submit_stageA.sh --vmem 4G               # also request -l h_vmem=4G on every job (off by default)
#   bash scripts/submit_stageA.sh --only pack,index,np,passnet   # subset of steps,passes,pack,index,np,passnet (default all)
#   bash scripts/submit_stageA.sh --only np --hold 1234567       # extra -hold_jid on every submitted job (chain onto earlier jobs)
#   env passthroughs: VENV NTRAIN(40) NVAL(4) PTRAIN(20) PVAL(2) PACK_DTYPE(float32|float64) PACK_KMAX(8) KMAX(8) WORKERS(2)
#                     TRAIN_DTYPE(float32|float64) TRAIN_THREADS(1; no -pe slots are requested) FAMILIES(F3,F4,F6; off) MAX_PER_SETTING(off) EPOCHS(off = 400)
#                     MAX_HOURS(off; e.g. 10: the trainer stops before that wall time and exports its best weights) RESUME(0|1: continue
#                     from models/<net>.ckpt.pt, written every epoch; with RESUME=1 resubmit only np/passnet: --only np,passnet)
#
# Jobs: 1 hoi_sA_steps (array, datasets generate_pack) and 2 hoi_sA_passes (array, passdata generate_pack), independent
#       -> 3 hoi_sA_pack (array, stageA_pack pack all) -> 4 hoi_sA_index (stageA_pack finalize all train / val)
#       -> 5 hoi_sA_np (stageA_torch np np3) and 6 hoi_sA_passnet (stageA_torch passnet passnet3), both held on 4.
# Data: data/stageA/data_qexact/{train,val}/. Pack: data/stageA/packed/{np,passnet}/{train,val}/. Nets: models/np3/, models/passnet3/.
# Logs: data/stageA/logs/. Rerun one task by hand: MODE=steps SGE_TASK_ID=41 HOI_BUNDLE=<bundle> bash scripts/submit_stageA.sh
set -e

# the 11 Stage A files (fixed order: the overlay hash is over their sha256 lines in this order)
STAGEA_FILES=(HighOrderIntegration/integrators/sanaa/rhem3.py HighOrderIntegration/integrators/registry.py
              HighOrderIntegration/ml/features.py HighOrderIntegration/ml/models.py
              HighOrderIntegration/ml/training/datasets.py HighOrderIntegration/ml/training/passdata.py
              HighOrderIntegration/ml/training/train_np.py HighOrderIntegration/ml/training/train_passnet.py
              HighOrderIntegration/ml/training/stageA_pack.py HighOrderIntegration/ml/training/stageA_torch.py
              tests/test_stageA_torch.py)

sha_of() { if [ -f "$1" ]; then sha256sum "$1" | awk '{print $1}'; else echo MISSING; fi; }
# sha256 lines of the files (one hex digest or MISSING per line, fixed order) -> first 12 hex of their sha256
stagea_sha12() {
  local b="$1" f
  for f in "${STAGEA_FILES[@]}"; do sha_of "$b/$f"; done | sha256sum | awk '{print substr($1, 1, 12)}'
}
stagea_commit() { if [ -f "$1/STAGEA_COMMIT.txt" ]; then head -1 "$1/STAGEA_COMMIT.txt" | awk '{print $1}'; else echo uncommitted; fi; }

# task k of an array -> "split pack npacks"   (split_map <k> <ntrain> <nval>)
split_map() {
  local k="$1" nt="$2" nv="$3"
  if [ "$k" -ge 1 ] && [ "$k" -le "$nt" ]; then echo "train $(( k - 1 )) $nt"
  elif [ "$k" -gt "$nt" ] && [ "$k" -le $(( nt + nv )) ]; then echo "val $(( k - nt - 1 )) $nv"
  else return 1; fi
}

# ===================================================================== job side ===============================================
if [ -n "${MODE:-}" ]; then
  : "${HOI_BUNDLE:?HOI_BUNDLE not set (the submitter passes it)}"
  case "$MODE" in
    np|passnet) THREADS="${TRAIN_THREADS:-1}" ;;      # data loader workers + the CPU fallback
    *)          THREADS=1 ;;
  esac
  source "$HOI_BUNDLE/scripts/env.sh"           # cd's to the bundle, sets $PYTHON, threads, HOI_GIT_HASH, activates $VENV
  export HOI_DATA="$BUNDLE/data/stageA/data_qexact"      # one root: train/ and val/ (basename data_qexact: datasets.py root guard)
  export HOI_STOP_BOUND=exact
  export HOI_DATA_LEGACY="$BUNDLE/data/legacy_unused"    # never written; must differ from HOI_DATA
  export HOI_MODELS="$BUNDLE/models"                     # nets -> models/np3/, models/passnet3/ (weights.pkl + manifest.json)
  export HOI_STAGEA_PACK="$BUNDLE/data/stageA/packed"    # shards -> packed/<lane>/<split>/
  unset HOI_NET_MAP
  NTRAIN="${NTRAIN:-40}"; NVAL="${NVAL:-4}"; PTRAIN="${PTRAIN:-20}"; PVAL="${PVAL:-2}"
  PACK_DTYPE="${PACK_DTYPE:-float32}"; PACK_KMAX="${PACK_KMAX:-8}"; KMAX="${KMAX:-8}"
  WORKERS="${WORKERS:-2}"; TRAIN_DTYPE="${TRAIN_DTYPE:-float32}"
  FAMILIES="${FAMILIES//:/,}"                            # the submitter carries the comma list as F3:F4:F6 through qsub -v
  STAGEA_COMMIT="$(stagea_commit "$BUNDLE")"
  SHA12="$(stagea_sha12 "$BUNDLE")"
  export HOI_GIT_HASH="$HOI_GIT_HASH+stageA@${STAGEA_COMMIT}:${SHA12}"
  echo "SGE job id: ${JOB_ID:-none}  task id: ${SGE_TASK_ID:-none}  (row commit: $HOI_GIT_HASH)"
  common=("MODE=$MODE" "HOI_MODELS=$HOI_MODELS" "HOI_STAGEA_PACK=$HOI_STAGEA_PACK" "HOI_DATA_LEGACY=$HOI_DATA_LEGACY"
          "NTRAIN=$NTRAIN NVAL=$NVAL PTRAIN=$PTRAIN PVAL=$PVAL PACK_DTYPE=$PACK_DTYPE PACK_KMAX=$PACK_KMAX"
          "KMAX=$KMAX WORKERS=$WORKERS TRAIN_DTYPE=$TRAIN_DTYPE FAMILIES=${FAMILIES:-all} MAX_PER_SETTING=${MAX_PER_SETTING:-off} EPOCHS=${EPOCHS:-400 (code default)}")
  for f in "${STAGEA_FILES[@]}"; do common+=("sha256 $f=$(sha_of "$BUNDLE/$f")"); done
  T0=$(date +%s)
  TIMEV=(); [ -x /usr/bin/time ] && TIMEV=(/usr/bin/time -v)
  finish() { echo "done${1:+ ($1)}: $(date -u '+%Y-%m-%dT%H:%M:%SZ') ($(( $(date +%s) - T0 )) s)"; }
  case "$MODE" in
    steps|passes)
      : "${SGE_TASK_ID:?not an array task (set SGE_TASK_ID to test one task)}"
      x=$(split_map "$SGE_TASK_ID" "$NTRAIN" "$NVAL") || { echo "ERROR: $MODE task $SGE_TASK_ID out of range 1-$(( NTRAIN + NVAL ))" >&2; exit 2; }
      read -r SPLIT K N <<< "$x"
      mkdir -p "$HOI_DATA/$SPLIT"
      if [ "$MODE" = steps ]; then ARGS=(-m HighOrderIntegration.ml.training.datasets generate_pack "$SPLIT" "$K" "$N" --retry-failed)
      else                         ARGS=(-m HighOrderIntegration.ml.training.passdata generate_pack "$SPLIT" "$K" "$N" --retry-failed)
                                   export HOI_PASS_STORE_KMAX="$PACK_KMAX"; fi   # passes stored for k <= PACK_KMAX only (u* still from the full 1e-12 iteration)
      hoi_banner "${common[@]}" "task $SGE_TASK_ID -> split=$SPLIT pack=$K of $N"
      echo "+ $PYTHON ${ARGS[*]}"
      RC=0; "${TIMEV[@]}" "$PYTHON" "${ARGS[@]}" || RC=$?
      if [ "$RC" = 5 ]; then
        echo "task $SGE_TASK_ID: generate_pack exit 5 = some runs of pack $K ($SPLIT) failed; resubmit the array to retry them (finished runs are skipped)"
        finish "with failures"; exit 5
      elif [ "$RC" != 0 ]; then echo "FAILED: $MODE generate_pack $SPLIT $K $N (exit $RC)"; finish failed; exit "$RC"; fi
      ;;
    pack)
      : "${SGE_TASK_ID:?not an array task (set SGE_TASK_ID to test one task)}"
      x=$(split_map "$SGE_TASK_ID" "$PTRAIN" "$PVAL") || { echo "ERROR: pack task $SGE_TASK_ID out of range 1-$(( PTRAIN + PVAL ))" >&2; exit 2; }
      read -r SPLIT K N <<< "$x"
      ARGS=(-m HighOrderIntegration.ml.training.stageA_pack pack all "$SPLIT" "$K" "$N" --dtype "$PACK_DTYPE" --kmax "$PACK_KMAX")
      hoi_banner "${common[@]}" "task $SGE_TASK_ID -> split=$SPLIT pack task=$K of $N (lanes np + passnet)"
      echo "+ $PYTHON ${ARGS[*]}"
      RC=0; "${TIMEV[@]}" "$PYTHON" "${ARGS[@]}" || RC=$?
      [ "$RC" = 0 ] || { echo "FAILED: stageA_pack pack all $SPLIT $K $N (exit $RC)"; finish failed; exit "$RC"; }
      ;;
    index)
      hoi_banner "${common[@]}"
      RCS=()
      for pair in "train $PTRAIN" "val $PVAL"; do
        read -r SPLIT N <<< "$pair"
        echo "+ $PYTHON -m HighOrderIntegration.ml.training.stageA_pack finalize all $SPLIT --ntasks $N"
        RC=0; "$PYTHON" -m HighOrderIntegration.ml.training.stageA_pack finalize all "$SPLIT" --ntasks "$N" || RC=$?
        case "$RC" in
          0) echo "finalize $SPLIT: rc 0 = ok" ;;
          3) echo "finalize $SPLIT: rc 3 = pack tasks missing -> resubmit: bash scripts/submit_stageA.sh --only pack,index,np,passnet (done tasks are skipped)" ;;
          4) echo "finalize $SPLIT: rc 4 = PRECISION or DROP (>0.1 %) FLAGGED -> read data/stageA/packed/<lane>/$SPLIT/precision.csv (Sanaa's call)" ;;
          5) echo "finalize $SPLIT: rc 5 = GENERATION INCOMPLETE (missing or never-retried runs): no index.json, the trainers will refuse -> resubmit: bash scripts/submit_stageA.sh (finished runs and up-to-date pack tasks are skipped)" ;;
          *) echo "finalize $SPLIT: rc $RC = finalize itself failed (see the traceback above)" ;;
        esac
        RCS+=("$RC")
      done
      for lane in np passnet; do for sp in train val; do
        pc="$HOI_STAGEA_PACK/$lane/$sp/precision.csv"
        echo "---- $pc (head -40)"
        if [ -f "$pc" ]; then head -40 "$pc"; else echo "(missing)"; fi
      done; done
      ANY3=0; ANY4=0; OTHER=0
      for r in "${RCS[@]}"; do case "$r" in 0) ;; 3) ANY3=1 ;; 4) ANY4=1 ;; *) OTHER="$r" ;; esac; done
      if [ "$OTHER" != 0 ]; then finish failed; exit "$OTHER"; fi
      if [ "$ANY3" = 1 ]; then finish "tasks missing"; exit 3; fi
      if [ "$ANY4" = 1 ]; then
        echo "########################################################################################"
        echo "WARNING: PRECISION or DROP (>0.1 % of a cell) FLAGGED by finalize (rc 4). Training is NOT blocked (this job exits 0)."
        echo "WARNING: read $HOI_STAGEA_PACK/<lane>/<split>/precision.csv (precision + drop counts per cell) -- Sanaa's call (repack with PACK_DTYPE=float64?)"
        echo "########################################################################################"
        finish "precision flagged"; exit 0
      fi
      ;;
    np|passnet)
      LANE="$MODE"
      if [ "$LANE" = passnet ] && [ "$KMAX" -gt "$PACK_KMAX" ]; then
        echo "ERROR: KMAX=$KMAX > PACK_KMAX=$PACK_KMAX (the pack holds only passes k <= $PACK_KMAX)" >&2; exit 2
      fi
      hoi_banner "${common[@]}" "threads=$THREADS (TRAIN_THREADS)"
      echo "torch    : $("$PYTHON" -c 'import torch; print(torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())' 2>&1)"
      if command -v nvidia-smi >/dev/null 2>&1; then echo "gpus     :"; nvidia-smi -L || true; else echo "gpus     : nvidia-smi not found"; fi
      for sp in train val; do
        nr=$(find "$HOI_DATA/$sp" -name records.npz 2>/dev/null | wc -l)
        npz=$(find "$HOI_DATA/$sp" -name passes.npz 2>/dev/null | wc -l)
        echo "counts   : $sp records.npz=$nr passes.npz=$npz  ($HOI_DATA/$sp)"
        ij="$HOI_STAGEA_PACK/$LANE/$sp/index.json"
        if [ -f "$ij" ]; then
          echo "pack     : $LANE/$sp $("$PYTHON" -c "import json, sys; d = json.load(open(sys.argv[1])); print('nsamples', d.get('nsamples'), 'dtype', d.get('dtype'), 'kmax', d.get('kmax'), 'missing_tasks', d.get('missing_tasks'))" "$ij" 2>&1)"
        else echo "pack     : $LANE/$sp index.json MISSING ($ij)"; fi
      done
      OPT=(--workers "$WORKERS" --dtype "$TRAIN_DTYPE")
      [ -n "$FAMILIES" ] && OPT+=(--families "$FAMILIES")
      [ -n "${MAX_PER_SETTING:-}" ] && OPT+=(--max-per-setting "$MAX_PER_SETTING")
      [ -n "${EPOCHS:-}" ] && OPT+=(--epochs "$EPOCHS")
      [ -n "${MAX_HOURS:-}" ] && OPT+=(--max-hours "$MAX_HOURS")      # stop before the queue's wall limit; best weights exported
      [ "${RESUME:-0}" = 1 ] && OPT+=(--resume)                          # continue from models/<net>.ckpt.pt (written every epoch)
      if [ "$LANE" = np ]; then
        ARGS=(-m HighOrderIntegration.ml.training.stageA_torch np np3 --arch small --train train --val val "${OPT[@]}")
      else
        ARGS=(-m HighOrderIntegration.ml.training.stageA_torch passnet passnet3 --arch dil4 --train train --val val --kmax "$KMAX" "${OPT[@]}")
      fi
      NET=np3; [ "$LANE" = np ] || NET=passnet3
      if [ -e "$HOI_MODELS/$NET" ]; then                  # never overwrite a trained net silently
        BK="$HOI_MODELS/$NET.prev_$(date -u '+%Y%m%dT%H%M%SZ')"; mv "$HOI_MODELS/$NET" "$BK"; echo "previous $HOI_MODELS/$NET moved to $BK"
      fi
      echo "+ $PYTHON ${ARGS[*]}"
      "${TIMEV[@]}" "$PYTHON" "${ARGS[@]}"
      ;;
    *) echo "ERROR: unknown MODE=$MODE (steps|passes|pack|index|np|passnet)" >&2; exit 2 ;;
  esac
  finish
  exit 0
fi

# ===================================================================== submitter side =========================================
BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"
QUEUE="${QUEUE:-ib.q}"
GPU_QUEUE="${GPU_QUEUE:-ibgpu.q}"
CPU_TRAIN=0
VMEM="${VMEM:-}"
VENV="${VENV:-}"
NTRAIN="${NTRAIN:-40}"; NVAL="${NVAL:-4}"
PTRAIN="${PTRAIN:-20}"; PVAL="${PVAL:-2}"
PACK_DTYPE="${PACK_DTYPE:-float32}"; PACK_KMAX="${PACK_KMAX:-8}"; KMAX="${KMAX:-8}"
WORKERS="${WORKERS:-2}"; TRAIN_DTYPE="${TRAIN_DTYPE:-float32}"; TRAIN_THREADS="${TRAIN_THREADS:-1}"
FAMILIES="${FAMILIES:-}"; MAX_PER_SETTING="${MAX_PER_SETTING:-}"; EPOCHS="${EPOCHS:-}"
MAX_HOURS="${MAX_HOURS:-}"; RESUME="${RESUME:-0}"
case "$MAX_HOURS" in ''|[0-9]|[0-9][0-9]|[0-9].[0-9]|[0-9][0-9].[0-9]) ;; *) echo "ERROR: MAX_HOURS must be like 10 or 10.5 (got '$MAX_HOURS')" >&2; exit 2 ;; esac
case "$RESUME" in 0|1) ;; *) echo "ERROR: RESUME must be 0 or 1" >&2; exit 2 ;; esac
ONLY="steps,passes,pack,index,np,passnet"
EXTRA_HOLD=""
DRY_RUN=0

usage() { sed -n '3,22p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)   DRY_RUN=1; shift ;;
    --queue)     QUEUE="$2"; shift 2 ;;
    --gpu-queue) GPU_QUEUE="$2"; shift 2 ;;
    --cpu-train) CPU_TRAIN=1; shift ;;
    --vmem)      VMEM="$2"; shift 2 ;;
    --only)      ONLY="$2"; shift 2 ;;
    --hold)      EXTRA_HOLD="$2"; shift 2 ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$QUEUE" in *ibamd.q*) echo "ERROR: ibamd.q is not allowed" >&2; exit 2 ;; esac
case "$GPU_QUEUE" in *ibamd.q*) echo "ERROR: ibamd.q is not allowed" >&2; exit 2 ;; esac
for j in ${ONLY//,/ }; do
  case "$j" in steps|passes|pack|index|np|passnet) ;; *) echo "ERROR: --only takes a comma subset of steps,passes,pack,index,np,passnet (got '$j')" >&2; exit 2 ;; esac
done
want() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
for v in NTRAIN NVAL PTRAIN PVAL PACK_KMAX KMAX WORKERS TRAIN_THREADS; do
  case "${!v}" in ''|*[!0-9]*) echo "ERROR: $v must be a non-negative integer (got '${!v}')" >&2; exit 2 ;; esac
done
for v in MAX_PER_SETTING EPOCHS; do case "${!v}" in *[!0-9]*) echo "ERROR: $v must be an integer (got '${!v}')" >&2; exit 2 ;; esac; done
case "$PACK_DTYPE" in float32|float64) ;; *) echo "ERROR: PACK_DTYPE must be float32 or float64 (got '$PACK_DTYPE')" >&2; exit 2 ;; esac
case "$TRAIN_DTYPE" in float32|float64) ;; *) echo "ERROR: TRAIN_DTYPE must be float32 or float64 (got '$TRAIN_DTYPE')" >&2; exit 2 ;; esac
[ "$KMAX" -le "$PACK_KMAX" ] || { echo "ERROR: KMAX=$KMAX > PACK_KMAX=$PACK_KMAX (the passnet job would refuse)" >&2; exit 2; }
case "$EXTRA_HOLD" in ''|[0-9]*) ;; *) echo "ERROR: --hold takes a job id" >&2; exit 2 ;; esac
NT=$(( NTRAIN + NVAL )); NP=$(( PTRAIN + PVAL ))
FAM_V="${FAMILIES//,/:}"                     # qsub -v splits on commas: the list travels as F3:F4:F6, the job restores the commas

SELF="$BUNDLE/scripts/submit_stageA.sh"
LOGDIR="$BUNDLE/data/stageA/logs"
HOI_DATA="$BUNDLE/data/stageA/data_qexact"
PACKROOT="$BUNDLE/data/stageA/packed"
for f in "$SELF" "$BUNDLE/scripts/env.sh"; do
  [ -f "$f" ] || continue
  if grep -q $'\r' "$f"; then echo "ERROR: $f has CRLF line endings (run: sed -i 's/\r\$//' $f)" >&2; exit 2; fi
done
[ -f "$SELF" ] || { echo "ERROR: this script must live at $SELF (the jobs re-run it from there)" >&2; exit 2; }
[ -f "$BUNDLE/scripts/env.sh" ] || { echo "ERROR: $BUNDLE/scripts/env.sh is missing" >&2; exit 2; }
[ -f "$BUNDLE/DEPLOYED_COMMIT.txt" ] || { echo "ERROR: $BUNDLE/DEPLOYED_COMMIT.txt is missing" >&2; exit 2; }

PROBLEMS=()
for f in "${STAGEA_FILES[@]}"; do [ -f "$BUNDLE/$f" ] || PROBLEMS+=("Stage A file $f missing"); done
STAGEA_COMMIT="$(stagea_commit "$BUNDLE")"
SHA12="$(stagea_sha12 "$BUNDLE")"

NPV="$( (VENV="$VENV" source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1 && "$PYTHON" -c 'import numpy; print(numpy.__version__)') 2>/dev/null || echo unknown)"
TV="$( (VENV="$VENV" source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1 && "$PYTHON" -c 'import torch; print(torch.__version__)') 2>/dev/null || echo unknown)"
NPWARN=""
case "$NPV" in
  unknown) NPWARN="WARNING: could not import numpy with the job's python (VENV='${VENV}'): the jobs will fail" ;;
  0.*|1.[0-9]|1.[0-9].*|1.1[0-9]|1.1[0-9].*|1.2[0-3]|1.2[0-3].*) NPWARN="WARNING: numpy $NPV < 1.24 (the code is tested with newer numpy)" ;;
esac
TRAINS=0; if want np || want passnet; then TRAINS=1; fi
TWARN=""; [ "$TV" = unknown ] && TWARN="WARNING: could not import torch with the job's python (VENV='${VENV}'): the training jobs will fail"

MEM=(); [ -n "$VMEM" ] && MEM=(-l "h_vmem=$VMEM")
CPUQ=(-q "$QUEUE")
if [ "$CPU_TRAIN" = 1 ]; then TRQ=(-q "$QUEUE"); TRQ_TXT="$QUEUE (CPU; --cpu-train, trainer --device auto falls back to CPU)"
else TRQ=(-q "$GPU_QUEUE" -l gpu=1); TRQ_TXT="$GPU_QUEUE -l gpu=1"; fi
ENVV="HOI_BUNDLE=$BUNDLE,VENV=$VENV,NTRAIN=$NTRAIN,NVAL=$NVAL,PTRAIN=$PTRAIN,PVAL=$PVAL,PACK_DTYPE=$PACK_DTYPE,PACK_KMAX=$PACK_KMAX"
ENVV="$ENVV,KMAX=$KMAX,WORKERS=$WORKERS,TRAIN_DTYPE=$TRAIN_DTYPE,TRAIN_THREADS=$TRAIN_THREADS,FAMILIES=$FAM_V,MAX_PER_SETTING=$MAX_PER_SETTING,EPOCHS=$EPOCHS"
ENVV="$ENVV,MAX_HOURS=$MAX_HOURS,RESUME=$RESUME"
q() {  # q <name> <mode> <logtag> <cpu|train> [extra qsub args...]
  local name="$1" mode="$2" tag="$3" kind="$4"; shift 4
  local QA; if [ "$kind" = train ]; then QA=("${TRQ[@]}"); else QA=("${CPUQ[@]}"); fi
  CMD=(qsub -N "$name" -o "$LOGDIR/$tag.\$JOB_ID.\$TASK_ID.log" -e "$LOGDIR/$tag.\$JOB_ID.\$TASK_ID.log" -j y -cwd -V
       "${QA[@]}" "${MEM[@]}" "$@" -v "MODE=$mode,$ENVV" -terse "$SELF")
}
# holds <job> <parent ids ('-' = not submitted in this call)...> -> HOLD=(-hold_jid list) from the submitted parents + --hold
holds() {
  local job="$1" l="" p; shift
  for p in "$@"; do
    if [ "$p" = - ]; then echo "NOTE: a parent of $job is not submitted in this call: $job goes without that hold${EXTRA_HOLD:+ (extra hold $EXTRA_HOLD kept)}"
    else l="${l:+$l,}$p"; fi
  done
  [ -n "$EXTRA_HOLD" ] && l="${l:+$l,}$EXTRA_HOLD"
  HOLD=(); [ -n "$l" ] && HOLD=(-hold_jid "$l")
  return 0
}

echo "=================================================================="
echo "Stage A v2 (step records with Jf1 + per-pass records -> shard pack -> torch ML-NP np3 and ML-N passnet3)"
echo "  bundle   : $BUNDLE"
echo "  commit   : $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")   overlay stageA@${STAGEA_COMMIT}:${SHA12}"
for f in "${STAGEA_FILES[@]}"; do echo "  sha256   : $(sha_of "$BUNDLE/$f")  $f"; done
echo "  queues   : data/pack/index $QUEUE ; training $TRQ_TXT"
echo "  memory   : ${VMEM:+h_vmem=$VMEM}${VMEM:-not requested (queue default)}"
echo "  threads  : data/pack/index jobs 1; training jobs $TRAIN_THREADS (TRAIN_THREADS)"
echo "  venv     : ${VENV:-none (python3 from PATH)}   numpy $NPV   torch $TV"
echo "  data     : HOI_DATA=$HOI_DATA/{train,val}/  HOI_STOP_BOUND=exact  HOI_DATA_LEGACY=$BUNDLE/data/legacy_unused"
echo "  pack     : HOI_STAGEA_PACK=$PACKROOT/{np,passnet}/{train,val}/  dtype $PACK_DTYPE  kmax $PACK_KMAX  tasks $PTRAIN train + $PVAL val"
echo "  models   : HOI_MODELS=$BUNDLE/models -> np3/, passnet3/ (weights.pkl + manifest.json)"
echo "  training : --workers $WORKERS --dtype $TRAIN_DTYPE  passnet --kmax $KMAX  FAMILIES=${FAMILIES:-all} MAX_PER_SETTING=${MAX_PER_SETTING:-off} EPOCHS=${EPOCHS:-400 (code default)}"
echo "  logs     : $LOGDIR/<job>.<id>.<task>.log"
echo "  submit   : ${ONLY}${EXTRA_HOLD:+   extra hold $EXTRA_HOLD on every job}"
echo "  jobs     : 1 hoi_sA_steps   array 1-$NT  $QUEUE  no hold     (datasets generate_pack; tasks 1-$NTRAIN train, $(( NTRAIN + 1 ))-$NT val)"
echo "             2 hoi_sA_passes  array 1-$NT  $QUEUE  no hold     (passdata generate_pack; same split map)"
echo "             3 hoi_sA_pack    array 1-$NP  $QUEUE  held on 1,2 (stageA_pack pack all; tasks 1-$PTRAIN train, $(( PTRAIN + 1 ))-$NP val)"
echo "             4 hoi_sA_index   single      $QUEUE  held on 3   (stageA_pack finalize all train / val; rc 4 does not block)"
echo "             5 hoi_sA_np      single      $TRQ_TXT  held on 4 (stageA_torch np np3 --arch small)"
echo "             6 hoi_sA_passnet single      $TRQ_TXT  held on 4 (stageA_torch passnet passnet3 --arch dil4 --kmax $KMAX)"
for p in "${PROBLEMS[@]}"; do echo "  PROBLEM  : $p"; done
[ -n "$NPWARN" ] && echo "  $NPWARN"
[ -n "$TWARN" ] && echo "  $TWARN"
echo "=================================================================="

submit() {  # runs "${CMD[@]}", prints the id; refuses a non-numeric id
  echo "${CMD[*]}"
  if [ "$DRY_RUN" = 1 ]; then ID="DRY_$1"; return 0; fi
  local out err errf; errf="$(mktemp)"
  out="$("${CMD[@]}" 2>"$errf")" || true          # the id is read from stdout only
  err="$(cat "$errf")"; rm -f "$errf"
  [ -n "$err" ] && echo "qsub stderr ($1): $err" >&2
  ID="$(echo "$out" | head -1 | cut -d. -f1)"
  case "$ID" in ''|*[!0-9]*) echo "ERROR: qsub refused $1: stdout '$out' stderr '$err'" >&2; [ -n "${SUBMITTED:-}" ] && echo "already submitted (qdel them if needed): $SUBMITTED" >&2; exit 3 ;; esac
  echo "submitted: $1 job $ID"; SUBMITTED="${SUBMITTED:-} $ID"
}

if [ "$DRY_RUN" = 0 ]; then
  for p in "${PROBLEMS[@]}"; do echo "ERROR: $p" >&2; done
  [ ${#PROBLEMS[@]} -eq 0 ] || exit 2
  if [ "$NPV" = unknown ]; then echo "ERROR: $NPWARN" >&2; exit 2; fi
  if [ "$TRAINS" = 1 ] && [ "$TV" = unknown ]; then echo "ERROR: $TWARN (or exclude np,passnet with --only)" >&2; exit 2; fi
  command -v qsub >/dev/null || { echo "ERROR: qsub not found" >&2; exit 2; }
  mkdir -p "$LOGDIR" "$HOI_DATA" "$PACKROOT"
fi
cd "$BUNDLE"

J1=-; J2=-; J3=-; J4=-; J5=-; J6=-
if want steps;   then holds hoi_sA_steps;            q hoi_sA_steps steps sA_steps cpu -t "1-$NT" "${HOLD[@]}";     submit steps;   J1=$ID; fi
if want passes;  then holds hoi_sA_passes;           q hoi_sA_passes passes sA_passes cpu -t "1-$NT" "${HOLD[@]}";  submit passes;  J2=$ID; fi
if want pack;    then holds hoi_sA_pack "$J1" "$J2"; q hoi_sA_pack pack sA_pack cpu -t "1-$NP" "${HOLD[@]}";        submit pack;    J3=$ID; fi
if want index;   then holds hoi_sA_index "$J3";      q hoi_sA_index index sA_index cpu "${HOLD[@]}";                submit index;   J4=$ID; fi
if want np;      then holds hoi_sA_np "$J4";         q hoi_sA_np np sA_np train "${HOLD[@]}";                       submit np;      J5=$ID; fi
if want passnet; then holds hoi_sA_passnet "$J4";    q hoi_sA_passnet passnet sA_passnet train "${HOLD[@]}";        submit passnet; J6=$ID; fi
[ "$DRY_RUN" = 1 ] && echo "(dry run: nothing submitted)"

cat <<EOF

Watch:
  qstat -u \$USER          # steps $J1, passes $J2, pack $J3 (held on steps+passes), index $J4 (held on pack), np $J5 / passnet $J6 (held on index)
  tail -f $LOGDIR/sA_steps.$J1.1.log
  tail -f $LOGDIR/sA_passes.$J2.1.log
  tail -f $LOGDIR/sA_pack.$J3.1.log
  cat $LOGDIR/sA_index.$J4.*.log
  grep -l FAILED $LOGDIR/*.log
  find $HOI_DATA/train -name records.npz | wc -l       # <= 14450 when train is complete
  find $HOI_DATA/val   -name records.npz | wc -l       # <= 240 when val is complete
  find $HOI_DATA -name passes.npz | wc -l              # per-pass records (passes_meta.json = finished)
  find $PACKROOT -name 'done_t*.json' | wc -l          # pack task markers: 2 lanes x ($PTRAIN train + $PVAL val) = $(( 2 * NP )) when complete
Results:
  data     $HOI_DATA/{train,val}/<family>/<run_label>/{records.npz, meta.json, passes.npz, passes_meta.json}
  pack     $PACKROOT/{np,passnet}/{train,val}/{index.json,precision.csv}
  ML-NP    $BUNDLE/models/np3/{weights.pkl,manifest.json}        log $LOGDIR/sA_np.$J5.*.log
  ML-N     $BUNDLE/models/passnet3/{weights.pkl,manifest.json}   log $LOGDIR/sA_passnet.$J6.*.log
  the training logs print "val mse", "export check" (numpy vs torch forward) and "saved <path>"
Next:
  fill failures: resubmit an array (finished runs / done pack tasks are skipped), e.g.
    bash scripts/submit_stageA.sh --only steps            bash scripts/submit_stageA.sh --only pack,index,np,passnet
  rerun by hand:  VENV=$VENV MODE=np HOI_BUNDLE=$BUNDLE bash scripts/submit_stageA.sh
                  VENV=$VENV MODE=steps SGE_TASK_ID=41 HOI_BUNDLE=$BUNDLE bash scripts/submit_stageA.sh
  unit test:      \$PYTHON -m pytest -q tests/test_stageA_torch.py   (job python, from $BUNDLE)
EOF
echo "JOBID stageA_steps $J1 stageA_passes $J2 stageA_pack $J3 stageA_index $J4 stageA_np $J5 stageA_passnet $J6"
