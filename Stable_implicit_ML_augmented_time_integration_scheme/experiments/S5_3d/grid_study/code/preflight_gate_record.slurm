#!/bin/bash
# PREFLIGHT (CPU, real modules) for the 13 Nov additive entries, before any GPU submit:
#   (a) import chain of truth_run_gate_record + post_merged + tables_bundle with the job's PYTHONPATH;
#   (b) truth_run_gate_record.py selftest (TGC 64^3 build through the wrapper; the real gate's refused path on a uniform
#       state; identity proof false on an unpatched context; a non-finite state still stops);
#   (c) the real entry point, 2 steps of TGC 64^3 on CPU into a scratch preflight folder, and its run_info.json['flux'];
#   (d) post_merged.py --dry: the merged root's links and the dt/2 windows (no postprocess).
#   sbatch -D <scratch> --export=ALL,GS_CODE=<code dir> preflight_gate_record.slurm
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205
#SBATCH -J tgc_rec_preflight
#SBATCH -o /home/%u/logs/%x.%j.log
set -uo pipefail
: "${GS_CODE:?GS_CODE}"
C=$GS_CODE
eval "$(sed -n "/^export XLA_PYTHON_CLIENT_PREALLOCATE/,/^: \"\${GS_CODE/p" $C/truth_split.slurm | grep -v "^: ")"
export JAX_PLATFORMS=cpu
PY=${GS_PY:-$MAIN/env/bin/python}
S=/orcd/scratch/orcd/010/sanaamz/S5_3d_truth_split
P=$S/preflight_gate_record/${SLURM_JOB_ID:-x}
mkdir -p "$P"
echo "== $(date) host $(hostname) job ${SLURM_JOB_ID:-none}"
( cd "$C" && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 ) && echo MANIFEST_OK || { echo "STOP: manifest"; exit 4; }
cd "$C"
"$PY" -B -c "
import sys; sys.argv = ['pf']
import truth_run_gate_record as G
sfc = G.install()
import jax; jax.config.update('jax_enable_x64', True)
import grid_study, ctx16, truth_run, truth_cases, truth_manifest, truth_predictions, rec_steps, rec_fields, check_outputs
import post_merged, tables_bundle, postprocess
from integrators.baseline import ark3
from integrators.rhs import jaxfluids_heat
print('IMPORT OK sfc=%s patched=%s' % (sfc.__file__, sfc.install_smooth_flux.__name__))
"; echo "== rc (a) import $?"
timeout 1800 "$PY" -B truth_run_gate_record.py selftest; echo "== rc (b) selftest $?"
timeout 1200 "$PY" -B truth_run_gate_record.py run --case TGC --N 64 --out "$P/out" --dt-factor 1.0 --frac 1.0 \
  --integrator ark3 --max-steps 2 > "$P/run.log" 2>&1; echo "== rc (c) real entry 2 steps $?"
grep -E "gate_record|END|REFUSED|Traceback|Error" "$P/run.log" | tail -8
"$PY" -c "
import json
f = json.load(open('$P/out/TGC_N64_dtx1/run_info.json'))['flux']
print('run_info.flux:', {k: f.get(k) for k in ('verify_gate_mode', 'verify_gate_outcome', 'rel_change_of_f', 'rel_change_of_jv', 'd')}, 'identity', f['patch_identity'])
"; echo "== rc (c2) run_info $?"
"$PY" -B post_merged.py --small "$S/split_small/truth_runs" --big "$S/split_big/truth_runs" --root "$P/merged_root_dry" \
  --out "$P/unused" --cases KH,TGV,TGC --dry; echo "== rc (d) post_merged dry $?"
echo "== END $(date)"
