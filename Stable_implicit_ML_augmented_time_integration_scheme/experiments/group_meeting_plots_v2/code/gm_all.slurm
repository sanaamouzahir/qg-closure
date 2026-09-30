#!/bin/bash
#SBATCH -J gmv2_all
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v2/all_conventions/logs/%x_%j.out
# All-folder application of the 2026-09-30 conventions (the approved Q1 pilot + the all-folder decisions) to the 10
# results_group_meeting folders.  CPU only.  Code: code_all/ (production code/ and code_pilot/ untouched).
# Output: all_conventions/<gm_name>/ (only the NEW files; the laptop moves old files to old_v2/ and copies these in).
#   usage: sbatch -J gmall_<KEY> gm_all.slurm <KEY> conv|anim|enc|all
#   KEY: BLOBS KH SLAB TGV K1 Q1 C3 K0 S P1
set -u
KEY=$1; MODE=${2:-all}
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export PYTHONPATH=${PYTHONPATH:-}
source $BASE/tools/runplots/tools/plotenv.sh
export PYTHONDONTWRITEBYTECODE=1
GMV=$BASE/experiments/group_meeting_plots_v2
CODE=$GMV/code_all
export GM_OUT_BASE=$GMV/all_conventions
RR=$GMV/reruns/cases
P1C=$BASE/experiments/P1_hotspots_thermal_wave/cases
P3C=$BASE/experiments/P3_physics_variety/cases
STEP=""; GRID=""; TIMES=""; LANE=""; SCAL=""; ENC=""; ANIM=""; SRCF=""
case $KEY in
  BLOBS) C=BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6; GM=${C}__N128_t1.0; DATA=$P3C/$C/runs/N128_t1.0
         GRID="$P3C/$C/runs/N64_t1.0 $P3C/$C/runs/N128_t1.0 $P3C/$C/runs/N256_t0.6"; TIMES="0.05 0.3 0.6"; LANE=BLOBc_k1
         SCAL=BLOBc; ENC="2d 3d"; ANIM="surf_p surf_T" ;;
  KH)    C=KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6; GM=${C}__N128_t2.0; DATA=$P3C/$C/runs/N128_t2.0; STEP=KH
         GRID="$P3C/$C/runs/N64_t2.0 $P3C/$C/runs/N128_t2.0"; TIMES="0.2 1.0 2.0"; LANE=KH_k2; SCAL=KH; ENC="2d 3d"; ANIM="surf_T" ;;
  SLAB)  C=SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6; GM=${C}__N128_t0.72; DATA=$RR/$C/runs/N128_t0.72; STEP=SLAB
         GRID="$P3C/$C/runs/N64_t0.72 $P3C/$C/runs/N128_t0.72"; TIMES="0.04 0.36 0.72"; LANE=SLABp_k2; SCAL=SLAB
         ENC="2d 3d"; ANIM="surf_p surf_T" ;;
  TGV)   C=TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6; GM=${C}__N128_t4.5; DATA=$RR/$C/runs/N128_t4.5; STEP=TGV
         GRID="$P3C/$C/runs/N64_t4.5 $P3C/$C/runs/N128_t4.5"; TIMES="0.45 2.25 4.5"; LANE=TGV_k2; SCAL=TGV
         ENC="2d 3d"; ANIM="surf_omega" ;;
  K1)    C=blast_g1.667_kappa0.216T1_mu1e-6_T01e-3; GM=${C}__N128_t1.2; DATA=$RR/$C/runs/N128_t1.2; STEP=K1
         GRID="$RR/$C/runs/N64_t1.2 $RR/$C/runs/N128_t1.2"; TIMES="0.4 0.8 1.2"; LANE=K1; SCAL=K1
         ENC="2d 3d"; ANIM="surf_p surf_T collapse" ;;
  Q1)    C=blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3; GM=${C}__N128_t1.2; DATA=$RR/$C/runs/N128_t1.2; STEP=Q1
         SCAL=Q1; ENC="2d 3d surface_p surface_T"; ANIM="collapse"; SRCF=$GMV/pilot_conventions/$GM ;;
  C3)    C=blast_g1.667_kappa0.216T3_mu1e-6_T01e-3; GM=${C}__N128_t1.2; DATA=$RR/$C/runs/N128_t1.2; STEP=C3b
         GRID="$RR/$C/runs/N64_t1.2 $RR/$C/runs/N128_t1.2"; TIMES="0.4 0.82 1.2"; LANE=C3_mu1em6; SCAL=C3   # 0.82: the 0.8 outputs are 4.5e-3 apart
         ENC="2d 3d"; ANIM="surf_p surf_T collapse" ;;
  K0)    C=blast_g1.667_kappa0.216const_mu1e-6_T01e-3; GM=${C}__N64_t1.2; DATA=$RR/$C/runs/N64_t1.2; STEP=K0
         ENC="2d 3d"; ANIM="surf_p surf_T collapse" ;;
  S)     C=blast_g1.667_kappa0_mu1e-6_T01e-3; GM=${C}__N128_t1.2; DATA=$RR/$C/runs/N128_t1.2; STEP=S
         GRID="$RR/$C/runs/N64_t1.2 $RR/$C/runs/N128_t1.2"; TIMES="0.4 0.8 1.2"; LANE=S; SCAL=S
         ENC="2d 3d"; ANIM="surf_p surf_T collapse" ;;
  P1)    C=hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7; GM=${C}__N128_t2.0; DATA=$RR/$C/runs/N128_t2.0; STEP=P1
         GRID="$RR/$C/runs/N64_t2.0 $RR/$C/runs/N128_t2.0"; TIMES="0.666667 1.333333 2.0"; LANE=k0; SCAL=P1
         ENC="2d 3d"; ANIM="surf_T" ;;
  *) echo "unknown key $KEY"; exit 2 ;;
esac
[ -n "$SRCF" ] || SRCF=$GMV/$GM
OUT=$GM_OUT_BASE/$GM
mkdir -p $OUT/convergence $OUT/json $GM_OUT_BASE/logs
echo "host $(hostname) start $(date -Is) key $KEY mode $MODE gm $GM data $DATA"
sha256sum $CODE/*.py $CODE/animplots/*.py
cd $CODE
fail=0
if [ "$MODE" = conv ] || [ "$MODE" = all ]; then
  if [ -n "$STEP" ]; then python gm_stepconv.py --case $STEP --out $OUT/convergence || fail=1; fi
  if [ -n "$GRID" ]; then python gm_gridconv.py --runs $GRID --lane $LANE --times $TIMES --out $OUT/convergence || fail=1; fi
  if [ -n "$SCAL" ]; then python gm_gridscalars.py --key $SCAL --out $OUT/convergence || fail=1; fi
fi
if [ "$MODE" = anim ] || [ "$MODE" = all ]; then
  # gm_run --only: the ball plan drops surf_p itself when no shock forms (max rho < 1.5 rho0), so ANIM may list it
  python gm_run.py $DATA $GM --only $ANIM || fail=1
fi
if [ "$MODE" = enc ] || [ "$MODE" = all ]; then
  python gm_reencode.py --src $SRCF --out $OUT --kinds $ENC || fail=1
fi
bad=$(find $OUT -path "$OUT/json" -prune -o -path "$OUT/_gridscalars" -prune -o -type f ! -name "*.png" ! -name "*.mp4" -print)
[ -z "$bad" ] || { echo "unexpected non-PNG/mp4 files: $bad"; fail=1; }
echo "exit $fail end $(date -Is)"
exit $fail
