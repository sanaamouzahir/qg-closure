#!/bin/bash
# run_telsa_probe_and_pull.sh -- goal-B one-shot for the telS-A regiongp
# figures (staged 2026-09-20 while the ORCD ControlMaster socket was down;
# see plots_IEE_conference/MANIFEST.md).  Run FROM THE REPO ROOT inside
# WSL (or adapt SSH=... for another relay), AFTER Sanaa has restored the
# socket with one interactive `ssh orcdw` (publickey is only 'partial
# success' on ORCD -- Duo keyboard-interactive completes it; ControlPersist
# then keeps the mux alive for this script).
#
# Steps:
#   1. scp the (repo-tracked) sbatch payload to ORCD (bytes + sha stamp --
#      no heredoc python, L017; stage0_sigma_err.py itself is unchanged
#      on ORCD, its sha is echoed by the job).
#   2. sbatch on mit_normal_gpu (short job, ~<1.5 h).
#   3. After COMPLETED: bounded tar pulls (specific run dirs only, no
#      filesystem sweeps -- L023) of the telS-A probe PLUS the island/cape
#      sigma_err + stage0_vgp artifacts the local render needs for the
#      shared scales (their previous local copies were scratchpad files,
#      since cleaned).
#   4. Local render: pp_regiongp_intuitive.py with both roots; the telS-A
#      figures come out as regiongp_snapY_telSA_tau*.png and
#      regiongp_snapM_telSA_tau*.png on the ISLAND-FIT shared scales and
#      sigma_inf (scale-excluded rider -- the delivered island/prism
#      figures do not move).
#   5. Copy into plots_IEE_conference/island_FPC-telS-A/apriori/, update
#      MANIFEST + refresh_list.txt.
#
# GATE (L003, enforced in code): stage0_sigma_err's frozen-noise
# consistency verdict must be OK ([0.8, 1.25]; precedents 0.939-1.044) --
# _load_sigerr refuses the tag otherwise; snapM/snapE additionally gate
# each snapshot's median v_GP against the fpc_reg_best stage0 envelope.
set -euo pipefail

SSH="ssh orcdw"
SCP="scp"
REPO_LOCAL="$(cd "$(dirname "$0")/../.." && pwd)"
LOCAL_STAGE="${1:-$HOME/telsa_probe_pull}"   # local artifact root

SB=scripts/orcd/stage0_sigma_err_fpc_telsa.sbatch
echo "[telsa] payload sha256: $(sha256sum "$REPO_LOCAL/$SB" | cut -c1-16)"
$SCP "$REPO_LOCAL/$SB" orcdw:qg-closure/$SB

JID=$($SSH "cd ~/qg-closure && sbatch -J s0sigtelSA $SB" | grep -o '[0-9]*$')
echo "[telsa] submitted job $JID -- waiting"
while :; do
  ST=$($SSH "sacct -j $JID --format=State -n -X" | awk '{print $1}')
  echo "[telsa] $(date +%H:%M) state=$ST"
  case "$ST" in
    COMPLETED) break ;;
    FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL)
      echo "[telsa] job $JID ended $ST -- read ~/qg-closure/ml_closure/s0sigtelSA.$JID.log"; exit 1 ;;
  esac
  sleep 120
done

mkdir -p "$LOCAL_STAGE/ml_closure"
# bounded pulls: exact directories, no sweeps (L023)
$SSH "cd ~/qg-closure/ml_closure && tar czf - \
    stage0_sigma_err/fpc_reg_telsa_snap \
    stage0_sigma_err/fpc_reg_ind_snap \
    stage0_sigma_err/fpc_reg_prism_best \
    stage0_sigma_err/cape_reg_best \
    stage0_sigma_err/cape_reg_ind_snap \
    stage0_vgp/fpc_reg_best \
    stage0_vgp/fpc_reg_prism_best \
    stage0_vgp/cape_reg_best" \
  | tar xzf - -C "$LOCAL_STAGE/ml_closure"
echo "[telsa] pulled: $(du -sh "$LOCAL_STAGE" | cut -f1)"
grep -A4 consistency_check \
  "$LOCAL_STAGE/ml_closure/stage0_sigma_err/fpc_reg_telsa_snap/sigma_err_header.yaml"

cd "$REPO_LOCAL/analysis/paper_plots"
python pp_regiongp_intuitive.py "$LOCAL_STAGE" "$LOCAL_STAGE" out
echo "[telsa] telS-A figures:"
ls out/regiongp_snapY_telSA_* out/regiongp_snapM_telSA_*
echo "[telsa] now copy them to plots_IEE_conference/in_distribution_cases/"
echo "        island_FPC-telS-A/apriori/ and update MANIFEST + refresh_list"
