# Replaced-input residual GP — design + submit lines (2026-08-17)

Sanaa rulings, in order: (1) "fully drop the cnn feature and reynolds
feature and instead use the inputs we used for the gate ... as well as the
cnn prediction"; (2) "sdf stays, ycnn stays + the 14 features" (ONE arm,
sdf in the primary design); (3) metric ruling: whiten the 14-dim window
block by the ID TRAINING covariance, TWO frozen group lengthscales (window
block / per-pixel pair), both set from IN-DISTRIBUTION data only.

## The design (implemented in `ml_closure/train_gp_residual.py --gp-input replaced`)

Per valid pixel:

```
phi = [ y_hat_CNN (pred_std), sdf/D_chi | 14 gate flow summaries ]   16 dims
r   = y/sigma_loc - y_hat_CNN                                        unchanged (L004)
```

DROPPED ENTIRELY: the 32 encoder features, zeta, zeta_dot. Nothing the GP
sees routes through the encoder except the CNN's own scalar output. The
additive k_pix + k_ctx split is gone (it existed to wall novelty axes off
from 33 encoder axes); the kernel is ONE RBF with a two-group FROZEN
metric:

- window block WHITENED by the ID-train covariance (`fit_ctx_whitener`,
  eigen-TRUNCATION not ridge — the earlier Mahalanobis probe's ridge null
  space manufactured fake separation; cond/eff-rank/dropped axes recorded
  in run_info + ckpt);
- `ls_ctx` frozen, from ID val→train nearest-window distance in WHITENED
  units (`--ctx-lengthscale-sd auto`); `ls_pix` frozen, from ID val-pixel →
  train-pixel NN distance in standardized units (`--pix-lengthscale-sd
  auto`, floor 1.0); outputscale frozen at `--ctx-outputscale-frac` ×
  Var(r). ID-only resolution is asserted structurally
  (`_assert_id_only`). L014: learned ARD is the measured trap (v_GP
  spread 51x → 1.10x; outputscale collapse 12x–69x); frozen per-group is
  not.
- pred_std and sdf/D standardized by a TRAIN-pixel scaler fitted on the
  stratified window sample (every train window's middle frame — the same
  ID-train population the summaries are scaled on); stored in
  `ckpt['ctx']['pix_scaler']`.
- inducing: `--n-inducing auto` = 2/train-window, window-stratified, every
  train window's EXACT whitened ctx row present.
- gates kept: coverage + per-axis decay (`ctx_decay_check`, per-WINDOW ctx
  factor — aggregation stated in its `statistic` field), frozen-metric
  assert every epoch (`assert_replaced_frozen`), plus a measured
  full-kernel per-pixel ID-val coverage report (`replaced_full_coverage`).
- full val-NLL trajectory recorded in `final.yaml`
  (`val_nll_trajectory`, incl. epoch-0-selection finding text); readings
  taken at BOTH `best.pt` and `last.pt` below.

Detection test re-specified in `ml_closure/vgp_window_auroc.py`: one
AUROC of pooled ID validation-window scores vs the OOD member's windows,
against a leave-one-member-out null band; statistic imported from
`analysis/paper_plots/pp_uq_gate.py::_auroc` (L011). Sub has ONE training
member → null band undefined there (the script states it).

## Submit lines (submission agent; laptop never ssh-es)

`R=$HOME/qg-data/SGS_closure_ensemble_noreflection`. PATH TRAP: the sbatch
does `cd $HOME/qg-closure/ml_closure`, so NO `ml_closure/` prefix on ckpt
or `--out` arguments.

### Training (GPU, ~11 min fits; one line per geometry)

```
jc=$(sbatch --parsable -J gpres_rep_cape scripts/orcd/gpres_orcd.sbatch \
  train_gp_residual.py --cnn-ckpt runs_piff/nr_cape_v4/best.pt \
  --run-name piff_cape_gpres_rep --gp-input replaced --ctx-window-frames 4 \
  --ctx-lengthscale-sd auto --pix-lengthscale-sd auto --n-inducing auto)

jf=$(sbatch --parsable -J gpres_rep_fpc scripts/orcd/gpres_orcd.sbatch \
  train_gp_residual.py --cnn-ckpt runs_piff/nr_fpc_v4/best.pt \
  --run-name piff_fpc_gpres_rep_holdTelSA --gp-input replaced \
  --ctx-window-frames 4 --ctx-lengthscale-sd auto --pix-lengthscale-sd auto \
  --n-inducing auto --holdout-run FPC-telS-A)

js=$(sbatch --parsable -J gpres_rep_sub scripts/orcd/gpres_orcd.sbatch \
  train_gp_residual.py --cnn-ckpt runs_piff/nr_sub_v4/best.pt \
  --run-name piff_sub_gpres_rep --gp-input replaced --ctx-window-frames 4 \
  --ctx-lengthscale-sd auto --pix-lengthscale-sd auto --n-inducing auto)
```

Noise contract: free (the frozen outputscale closes the collapse channel
that mattered for v_GP; v_GP excludes the noise by construction). A
`--noise-fix-frac 0.25` twin is a one-flag variant if Sanaa wants the
Stage-1 bracket.

### Detection probes — run each on BOTH best.pt AND last.pt (CPU)

New window-AUROC test (the decisive readout):

```
for CK in best last; do
sbatch -J aur_cape_$CK --dependency=afterok:$jc scripts/orcd/tool_cpu_orcd.sbatch \
  vgp_window_auroc.py --ckpt runs_piff/piff_cape_gpres_rep/$CK.pt \
  --ood-runs $R/FPCape-const_short --out vgp_auroc/cape_rep_$CK --device cpu
sbatch -J aur_fpc_$CK --dependency=afterok:$jf scripts/orcd/tool_cpu_orcd.sbatch \
  vgp_window_auroc.py --ckpt runs_piff/piff_fpc_gpres_rep_holdTelSA/$CK.pt \
  --ood-runs $R/FPC-telS-A --out vgp_auroc/fpc_rep_$CK --device cpu
sbatch -J aur_sub_$CK --dependency=afterok:$js scripts/orcd/tool_cpu_orcd.sbatch \
  vgp_window_auroc.py --ckpt runs_piff/piff_sub_gpres_rep/$CK.pt \
  --ood-runs $R/FPSub-sail_6000 --out vgp_auroc/sub_rep_$CK --device cpu
done
```

Stage-0 v_GP tables (per-member medians/ratios, same instrument as the
whole campaign; S0_N_FRAMES=40 per the R10 measurement contract):

```
for CK in best last; do
S0_N_FRAMES=40 S0_LABELS="ID ID ID ID ID ID OOD" \
sbatch -J s0rep_cape_$CK --dependency=afterok:$jc scripts/orcd/stage0_vgp_orcd.sbatch \
  runs_piff/piff_cape_gpres_rep/$CK.pt stage0_vgp/cape_rep_$CK \
  "$R/FPCape-const $R/FPCape-sine $R/FPCape-sine_Phalf $R/FPCape-ramp $R/FPCape-ou $R/FPCape-tel $R/FPCape-const_short"
S0_N_FRAMES=40 S0_LABELS="ID ID ID ID OOD" \
sbatch -J s0rep_fpc_$CK --dependency=afterok:$jf scripts/orcd/stage0_vgp_orcd.sbatch \
  runs_piff/piff_fpc_gpres_rep_holdTelSA/$CK.pt stage0_vgp/fpc_rep_$CK \
  "$R/FPC-const $R/FPC-sine $R/FPC-ramp $R/FPC-ou $R/FPC-telS-A"
S0_N_FRAMES=40 S0_LABELS="ID OOD" \
sbatch -J s0rep_sub_$CK --dependency=afterok:$js scripts/orcd/stage0_vgp_orcd.sbatch \
  runs_piff/piff_sub_gpres_rep/$CK.pt stage0_vgp/sub_rep_$CK \
  "$R/FPSub-sail_3900 $R/FPSub-sail_6000"
done
```

Caveats to carry into every readout: FPC-telS-A is a GP-HEAD holdout (the
frozen CNN saw it); FPSub-sail_6000's shipped Re metadata is wrong
(zeta = 0 both members — it is a blind Re-shift test, not a conditioned
one) and the sub null band is undefined (single training member).

Optional (only if a bundle is headed to rollout — closure_forcing refuses
ctx-bearing bundles anyway until an online window-summary computer
exists):

```
sbatch -J sigcal_rep_cape --dependency=afterok:$jc scripts/orcd/gpres_orcd.sbatch \
  calibrate_sigma.py --ckpt runs_piff/piff_cape_gpres_rep/best.pt --no-mail
```
