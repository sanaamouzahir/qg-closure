#!/bin/bash
#$ -S /bin/bash
#$ -q ibgpu.q
#$ -l gpu=1
#$ -j y
#$ -cwd
#$ -V
QG=/gdata/projects/ml_scope/Closure_modeling/QG-closure
[[ -d /opt/rocks/bin ]] && export PATH=/opt/rocks/bin:$PATH
source "$QG/qg-env/bin/activate"
# race-safe idle-GPU reservation (gpu-idle-pick-race-safety)
if command -v nvidia-smi >/dev/null 2>&1; then
  sleep $((RANDOM % 5))
  GPUDIR="$QG/tmp/gpu_locks"; mkdir -p "$GPUDIR"
  for d in "$GPUDIR"/gpu_*.lock; do
    [ -d "$d" ] || continue
    p=$(cat "$d/pid" 2>/dev/null)
    { [ -n "$p" ] && kill -0 "$p" 2>/dev/null; } || rm -rf "$d"
  done
  CANDS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F',' '{u=$2+0; if(u<2000) print $1+0}' | shuf)
  for g in $CANDS; do
    if mkdir "$GPUDIR/gpu_$g.lock" 2>/dev/null; then
      echo $$ > "$GPUDIR/gpu_$g.lock/pid"
      export CUDA_VISIBLE_DEVICES=$g
      trap "rm -rf '$GPUDIR/gpu_$g.lock'" EXIT
      break
    fi
  done
  echo "[jnn_ft] GPU $CUDA_VISIBLE_DEVICES on $HOSTNAME"
fi
CK="$QG/qg-simple-package-stable/src/qg/training/data/ensemble_N5_7lag/training_runs/deriv7_cond_local_w31/best.pt"
cd "$QG/qg-wiener-conditioning/training"
# Jacobian-ACTION matching arm (Sanaa directive 2026-07-28): push J_NN to the
# analytic closure's Jacobian at BOTH truth ICs and 15-step rolled states —
# the amplification target is the analytically-closed scheme's own (stable at
# these dts by the stability-region theory). Anchor 1.2 per the 2026-07-27
# accuracy ruling. Supersedes the 0.98-hinge arms (a04/t0_a12).
#
# GOAL-SPEC recipe hardening (Sanaa sweep 2026-08-21), run renamed a12t:
#   --anchor-mode trust      floor mode gave kf4/combo ZERO anchor gradient
#                            (below the pooled floor) — the p1-arms failure
#                            mode; trust hinges per-(member,dT) baselines
#                            (eval_by_root_val.csv next to $CK, auto-found)
#   --vn-rho-hinge 1.0       Route B enforced directly: rho_nn <= 1-eps
#                            hinge ON TOP of action matching
#   --vn-probe-iters 3       2 extra companion applies/visit — sharper
#                            (less under-estimating) rho before the loss
#   premise guard + den floor + equal-care best.pt score: trainer defaults
#   (--vn-analrho-max 1.02, --vn-den-floor 0.1, --score-stab-lambda 1.0)
python -u train_deriv_rollout.py \
  --deep-roots \
    data/ensemble_N5/FRC-kf4/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-256/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b0/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b05/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b075/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b1/forced_turbulence_dT_5em3 \
    data/ensemble_N5_7lag/FRC-b2/forced_turbulence_dT_5em3 \
  --strides 1,2,3 --init-ckpt "$CK" \
  --epochs 20 --lr 5.0e-5 \
  --vn-mode jnnmatch --vn-lambda 10 --vn-single-slot --vn-developed-steps 15 \
  --vn-probe-iters 3 --vn-rho-hinge 1.0 \
  --anchor-lambda 1.2 --anchor-mode trust --anchor-trust-tol 0.10 \
  --run-name jnn_match_a12t
echo "[jnn_match] TRAINER EXIT $?"
