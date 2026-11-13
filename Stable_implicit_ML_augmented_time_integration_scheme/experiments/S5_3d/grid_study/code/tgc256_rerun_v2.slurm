#!/bin/bash
# tgc256_rerun_v2.slurm = tgc256_rerun.slurm + two fixes (13 Nov): (1) the per-task END line printed "rc 0" on a crash
#   because $(date) in the same echo reset $? before it was expanded; the rc is now captured first; (2) the job exits 1
#   unless every task holds truth_done.json (or a failed_deterministic.json record), so a crashed task fails the job.
# TGC 256^3 RERUN (Sanaa 13 Nov 2026, approved): the two TGC 256^3 tasks of the truth campaign (TGC_N256_dtx1 and
#   TGC_N256_dtx0p5_f0p1), refused at setup in 28861220 by sfc's verify gate (a FALSE refusal: J v change 7.81e-11 under
#   the fixed 1e-10 cutoff at 256^3, the change shrinks as h^5).  Each task = truth_run_gate_record.py (truth_run.py
#   UNCHANGED, the gate in record-only mode, function-identity proof of the patch, grid_study's own f check active),
#   exactly the campaign's command line otherwise (same dt, tolerance, scheme, output root, per-task log).
# Packing: both tasks at once on ONE H200: 256^3 peak 58.07 GB per task (28861220 logs: KH 58.068, TGV 58.016 GB; TGC at
#   128^3 6.6656 GB = TGV's), XLA_PYTHON_CLIENT_MEM_FRACTION 0.45 each (0.45 x 143 771 MiB = 67.8 GB per process, 17 %
#   above the peak), 0.90 of the card together.  Resources = 28861220's per task (1 H200, 8 cores, ~85 GB) x 2 tasks on
#   one card: 16 cores, 170 GB.
# Resumable: a task holding truth_done.json is skipped; an unfinished one resumes from its checkpoint (--requeue).
#   cd <code dir> && sbatch -D <scratch> [-p mit_normal_gpu] --export=ALL,GS_CODE=$PWD,GS_COMMIT=<sha> tgc256_rerun.slurm
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:h200:1
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=170G
#SBATCH --time=05:30:00
#SBATCH --requeue
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205
#SBATCH -J tgc256_rerun_v2
#SBATCH -o /home/%u/logs/%x.%j.log
#SBATCH --open-mode=append
set -uo pipefail
: "${GS_CODE:?GS_CODE}"
C=$GS_CODE
eval "$(sed -n "/^export XLA_PYTHON_CLIENT_PREALLOCATE/,/^: \"\${GS_CODE/p" $C/truth_split.slurm | grep -v "^: ")"
PY=${GS_PY:-$MAIN/env/bin/python}
OUT=${GS_TRUTH_OUT:-/orcd/scratch/orcd/010/sanaamz/S5_3d_truth_split/split_big/truth_runs}
LOGS=$OUT/logs
FRAC=${GS_FRAC:-0.45}
mkdir -p "$LOGS"
echo "== $(date) host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} commit ${GS_COMMIT:-unset} out $OUT frac $FRAC"
( cd "$C" && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 ) && echo MANIFEST_OK || { echo "STOP: deploy manifest check failed"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv
cd "$C"
JAX_PLATFORMS=cpu "$PY" -B -c "
import sys; sys.argv = ['preflight']
import truth_run_gate_record as G
sfc = G.install()
import jax; jax.config.update('jax_enable_x64', True)
import grid_study, ctx16, truth_run, truth_cases, truth_manifest, truth_predictions, rec_steps, rec_fields, check_outputs
from integrators.baseline import ark3
from integrators.rhs import jaxfluids_heat
assert sfc.install_smooth_flux.original is not None
print('IMPORT PREFLIGHT OK sfc=%s wrapper=%s' % (sfc.__file__, G.__file__))
" || { echo "STOP: IMPORT PREFLIGHT FAILED"; exit 4; }
# name dt-factor frac ; run directory (where truth_run writes)
TASKS="TGC_N256_dtx1:1.0:1.0:$OUT/TGC_N256_dtx1 TGC_N256_dtx0p5_f0p1:0.5:0.1:$OUT/_gs_TGC_N256_dtx0p5_f0p1/TGC_N256_dtx0p5"
PIDS=""
for t in $TASKS; do
  IFS=: read -r name dtx fr rdir <<< "$t"
  if [ -f "$rdir/truth_done.json" ]; then echo "== skip (done) $name"; continue; fi
  if [ -f "$rdir/failed_deterministic.json" ]; then echo "== skip (failed_deterministic) $name"; continue; fi
  cmd=("$PY" -B "$C/truth_run_gate_record.py" run --case TGC --N 256 --out "$OUT" --dt-factor "$dtx" --frac "$fr" --integrator ark3)
  {
    echo "===== $(date '+%Y-%m-%d %H:%M:%S') start: job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} host $(hostname) GPU 0 frac $FRAC (tgc256_rerun, gate record-only)"
    echo "${cmd[*]}"
  } >> "$LOGS/$name.log"
  ( CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=$FRAC "${cmd[@]}" >> "$LOGS/$name.log" 2>&1
    rc=$?; echo "== $(date) END $name rc $rc"; exit $rc ) &
  PIDS="$PIDS $!"
  echo "== $(date) started $name (pid $!)"
  sleep 120          # stagger the two compiles
done
for p in $PIDS; do wait "$p"; done
grep -h "== .* END TGC_N256\|END TGC_N256\|REFUSED\|gate_record\|Traceback\|Error" "$LOGS"/TGC_N256_dtx1.log "$LOGS"/TGC_N256_dtx0p5_f0p1.log | tail -20
# the campaign's finish() for these runs (check_outputs, predictions); postprocess is a separate CPU job
DIRS=""
for t in $TASKS; do
  IFS=: read -r name dtx fr rdir <<< "$t"
  [ -f "$rdir/result.json" ] && DIRS="$DIRS $rdir"
done
if [ -n "$DIRS" ]; then
  "$PY" -B "$C/check_outputs.py" $DIRS; echo "== check_outputs rc $?"
  for d in $DIRS; do "$PY" -B "$C/truth_predictions.py" --run "$d" --out "$d"; echo "== predictions $(basename $d) rc $?"; done
fi
for t in $TASKS; do
  IFS=: read -r name dtx fr rdir <<< "$t"
  echo "== $name: $( [ -f $rdir/truth_done.json ] && echo DONE || echo NOT_DONE ) $(python3 -c "import json,sys; r=json.load(open('$rdir/result.json')); print(r.get('status'), r.get('steps_done'), r.get('n_total'))" 2>/dev/null)"
done
MISSING=0
for t in $TASKS; do
  IFS=: read -r name dtx fr rdir <<< "$t"
  [ -f "$rdir/truth_done.json" ] || [ -f "$rdir/failed_deterministic.json" ] || { echo "== NO DONE MARKER: $name"; MISSING=1; }
done
echo "== JOB END $(date) (missing done markers: $MISSING)"
exit $MISSING
