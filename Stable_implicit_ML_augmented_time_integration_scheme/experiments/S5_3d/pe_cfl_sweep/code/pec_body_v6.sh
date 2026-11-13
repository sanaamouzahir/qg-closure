#!/bin/bash
# pec_body_v6.sh -- (13 Nov) = the comma guard in front of pec_body_v5.sh (relax start).  pec_body_v2.sh -- ADDITIVE guard in front of the unchanged pec_body.sh (incident 13 Nov, job 28922344): sbatch
# --export splits its value on commas, so PEC_CASES=TGV,KH arrived as PEC_CASES=TGV plus a stray variable KH and the
# job ran Taylor-Green only.  Refuse (exit 4, nothing launched) when a variable named KH or TGV exists in the job
# environment; give one case per job (PEC_CASES=TGV or KH) or a label list without commas (PEC_LABELS=A|B).
for v in KH TGV; do
  if [ -n "${!v+x}" ]; then
    echo "== STOP: a variable named $v is set in the job environment: sbatch --export split PEC_CASES on a comma (PEC_CASES=$PEC_CASES). Submit one case per job."
    exit 4
  fi
done
case "${PEC_CASES:-}" in TGV|KH) ;; *) echo "== STOP: PEC_CASES=${PEC_CASES:-unset} is not TGV or KH"; exit 4;; esac
echo "== pec_body_v2: PEC_CASES=$PEC_CASES (no comma split)"
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/pe_cfl_sweep/code/pec_body_v5.sh"
