# Region-resolved residual GP + frozen heteroscedastic noise table (2026-08-17)

Approved next-generation design; SUPERSEDES the 16-dim replaced space
(commit 325cc96, `--gp-input replaced`) with two changes, built on that
code path (`--gp-input region` in `ml_closure/train_gp_residual.py`).

## CHANGE 1 — region-resolved inputs

Per valid pixel:

```
phi(x,t) = [ 4 GLOBAL spectral | 6 own-region summaries | xi(x) | y_hat_CNN | sdf/D_chi ]
```

**13 dims pre-whitening**: 3 per-pixel axes `[pred_std, sdf/D, xi]`
(standardized, one frozen group lengthscale) + a 10-axis window/region
block (whitened by the ID-train covariance with eigen-truncation, second
frozen group lengthscale). Final GP dim = 3 + rank_kept(<= 10) = 13 at
full rank.

- The window flow summaries are computed PER REGION (body / formation /
  rest — the sigma_loc `reg` partition), each over that region's fluid
  pixels only (`ood_summaries.frame_summary_region`). Every pixel reads
  ITS OWN region's row via the dataset `reg` plane — the sigma_loc table
  read (`sig_rms[reg, .]`) applied to the context table (L004,
  `RegionContextProvider` + the region branch of
  `gp_inputs_and_residual`). Never a concatenation of the three rows
  (dimension dilution, cured twice).
- **DECISION (a) — spectral summaries stay GLOBAL** (slope_closure,
  logZ_total, frac_closure, frac_lowk): full-frame FFT quantities; a
  per-region computation needs a mask-window convention that convolves
  each region's spectrum with a kernel far narrower than the domain
  (L013) and would contaminate slope/band fractions; and the spectral
  state is genuinely a whole-flow property. They repeat identically in a
  window's three region rows (`ood_summaries._spectral_feats` — the ONE
  implementation both the gate's `frame_summary` and the region variant
  call).
- The gate's `om_{mean,std,skew,kurt}_{near,far}` pairs COLLAPSE to the
  own-region moments (the near/far sdf split was a crude 2-region version
  of this partition); `u_std`, `v_std` likewise per region. Regional set
  = 6 per region; 8+2 gate axes -> 6 regional axes + 4 global spectral.
- Scaler + whitener population: the FLATTENED (window, region) TRAIN
  rows — exactly the population of distinct rows a training pixel can
  read (spectral columns duplicated 3x exactly, leaving their mu/sd equal
  to the per-window values). Eigen-truncation, never a ridge (unchanged
  discipline).
- **DECISION — inducing stratified per (window, REGION)**, 2 per cell
  (`--n-inducing auto` = 6/train-window): a pixel's kernel distance to
  the inducing set is governed by its own (window, region) row;
  per-window-only stratification would leave 2 of 3 region rows absent
  and those pixels' ID coverage governed by a sampling accident — the
  cape coverage failure mode the window stratification was built to
  close (`stratified_window_region_blocks`).
- Kept unchanged: frozen two-group metric resolved from ID data only
  (`_assert_id_only`), `ctx_decay_check` coverage + per-axis decay gates
  (statistic now per-(WINDOW, REGION) row, stated in its `statistic`
  field), `assert_replaced_frozen` every epoch, full NLL trajectory,
  probes at best.pt AND last.pt, `replaced_full_coverage`.

## CHANGE 2 — frozen heteroscedastic noise table

`sigma_n^2(r, b)`: 3 x `model.sigma_loc_bins` (= 3 x 24 on the v4 line),
= Var of the residual `r = y/sigma_loc - y_hat_CNN` (the training
pipeline's own residual path) over the TRAINING pixels of bin B_{r,b},
fitted ONCE over every valid pixel of every training-split frame
(`fit_region_noise_table`) and FROZEN — the sigma_loc pattern exactly:
values at xi-bin centers, piecewise-linear in xi within each region,
each point reading its own region's row (`RegionNoiseTable.interp`).

- THE POINT of freezing: a flexible fitted noise function is the ELBO's
  cheapest escape (inflate noise where the fit is poor, learn nothing) —
  the abdication dynamic measured twice (91–98% noise share; buyout).
  The table is fitted OUTSIDE the ELBO; the likelihood has ZERO trainable
  parameters; `RegionNoiseTable.assert_frozen` re-verifies bytes every
  epoch.
- Likelihood: `gpytorch.likelihoods.FixedNoiseGaussianLikelihood`
  (installed gpytorch **1.15.2** supports it; per-point noise supplied at
  EVERY call via the `noise=` kwarg — `mll(gp(z), r, noise=sn2)` /
  `apply_likelihood(lik, post, sn2)`; a call without per-point noise is
  REFUSED, never silently defaulted).
- ELBO data term therefore weights points by `1/sigma_n^2(phi_i)`; the
  min/max table values and their ratio (= the downweighting factor the
  heavy-tail bins receive) are printed at fit and recorded in
  run_info/final.yaml. Predictive variance = `v_GP + sigma_n^2(phi)`;
  z-scores per point.
- Checkpoint records per (region, bin): noise value, n_pixels, plus the
  shared fitting time-window (`ck['noise_table']`); thin bins
  (< `--noise-table-min-px`, default 100) filled from the nearest
  populated bin of the same region, recorded.
- **CALIBRATION VERIFICATION built in** (L006 as verification, not
  rescue): `sigma_calibration_table` computes mean(z^2) per (region, bin)
  on the held-out val split at BOTH best.pt and last.pt, written to
  `final.yaml['sigma_calibration_val']` — ~1 per bin if the table is
  right.

## Consumers updated

`ContextProvider.for_member` dispatches region checkpoints to
`RegionContextProvider`; `replaced_projector` returns the
`RegionProjector`; `load_gp_from_ckpt` rebuilds the FixedNoise likelihood
and re-freezes the kernel metric; `region_noise_table(ck)` rebuilds the
table. `vgp_window_auroc.py` (the LOMO-null detection test) works on
region checkpoints through those dispatches — the window score stays the
median over ALL the window's valid pixels of the LATENT v_GP, so the
detection statistic is untouched by CHANGE 2. `stage0_vgp_ood.py`
flattens the (window, region) rows in its ctx-distance diagnostic.
`calibrate_sigma.py` / `eval_residual_gp.py` use the per-point noise
through `apply_likelihood`. `closure_forcing` already refuses every
ctx-bearing bundle (region included) for rollout.

## Verified locally / unverified until ORCD

53 tests pass (`test_ctx_hybrid.py` 19 + `test_replaced_gp.py` 18 +
`test_region_gp.py` 16, all synthetic fixtures — plumbing only): region
row indexing with a no-leakage construction, spectral-global vs
moments-regional split, table fit vs hand variance, interpolation
continuity at bin edges and centers, frozen-table assert, the two-point
1/sigma_n^2-weighting toy (noisy point moves the mean less), predictive
variance additivity, ckpt roundtrip, end-to-end init sequence.
UNVERIFIED until ORCD (no member data locally): every science reading —
per-bin z^2 ~ 1 on real members, table min/max ratio, coverage/decay
gates on real windows, the OOD AUROC itself, runtimes.

## Submit lines (submission agent; laptop never ssh-es)

`R=$HOME/qg-data/SGS_closure_ensemble_noreflection`. PATH TRAP: the
sbatch does `cd $HOME/qg-closure/ml_closure`, so NO `ml_closure/` prefix
on ckpt or `--out` arguments.

### Training (GPU; cape + island(FPC))

```
jc=$(sbatch --parsable -J gpres_reg_cape scripts/orcd/gpres_orcd.sbatch \
  train_gp_residual.py --cnn-ckpt runs_piff/nr_cape_v4/best.pt \
  --run-name piff_cape_gpres_reg --gp-input region --ctx-window-frames 4 \
  --ctx-lengthscale-sd auto --pix-lengthscale-sd auto --n-inducing auto)

jf=$(sbatch --parsable -J gpres_reg_fpc scripts/orcd/gpres_orcd.sbatch \
  train_gp_residual.py --cnn-ckpt runs_piff/nr_fpc_v4/best.pt \
  --run-name piff_fpc_gpres_reg_holdTelSA --gp-input region \
  --ctx-window-frames 4 --ctx-lengthscale-sd auto --pix-lengthscale-sd auto \
  --n-inducing auto --holdout-run FPC-telS-A)
```

### Detection probes — BOTH best.pt AND last.pt (CPU)

```
for CK in best last; do
sbatch -J aur_regc_$CK --dependency=afterok:$jc scripts/orcd/tool_cpu_orcd.sbatch \
  vgp_window_auroc.py --ckpt runs_piff/piff_cape_gpres_reg/$CK.pt \
  --ood-runs $R/FPCape-const_short --out vgp_auroc/cape_reg_$CK --device cpu
sbatch -J aur_regf_$CK --dependency=afterok:$jf scripts/orcd/tool_cpu_orcd.sbatch \
  vgp_window_auroc.py --ckpt runs_piff/piff_fpc_gpres_reg_holdTelSA/$CK.pt \
  --ood-runs $R/FPC-telS-A --out vgp_auroc/fpc_reg_$CK --device cpu
done
```

### Stage-0 v_GP tables (S0_N_FRAMES=40 per the R10 contract)

```
for CK in best last; do
S0_N_FRAMES=40 S0_LABELS="ID ID ID ID ID ID OOD" \
sbatch -J s0reg_cape_$CK --dependency=afterok:$jc scripts/orcd/stage0_vgp_orcd.sbatch \
  runs_piff/piff_cape_gpres_reg/$CK.pt stage0_vgp/cape_reg_$CK \
  "$R/FPCape-const $R/FPCape-sine $R/FPCape-sine_Phalf $R/FPCape-ramp $R/FPCape-ou $R/FPCape-tel $R/FPCape-const_short"
S0_N_FRAMES=40 S0_LABELS="ID ID ID ID OOD" \
sbatch -J s0reg_fpc_$CK --dependency=afterok:$jf scripts/orcd/stage0_vgp_orcd.sbatch \
  runs_piff/piff_fpc_gpres_reg_holdTelSA/$CK.pt stage0_vgp/fpc_reg_$CK \
  "$R/FPC-const $R/FPC-sine $R/FPC-ramp $R/FPC-ou $R/FPC-telS-A"
done
```

### Sigma-calibration jobs (in the chain, per the L006 mandate)

The trainer already writes the built-in per-(region, bin) val z^2 tables
to `final.yaml` for best AND last; the standard `calibrate_sigma.py`
stage (lambda ladder + reliability products, now heteroscedastic-aware)
is chained on top:

```
sbatch -J sigcal_reg_cape --dependency=afterok:$jc scripts/orcd/gpres_orcd.sbatch \
  calibrate_sigma.py --ckpt runs_piff/piff_cape_gpres_reg/best.pt --no-mail
sbatch -J sigcal_reg_fpc --dependency=afterok:$jf scripts/orcd/gpres_orcd.sbatch \
  calibrate_sigma.py --ckpt runs_piff/piff_fpc_gpres_reg_holdTelSA/best.pt --no-mail
```

Caveats to carry into every readout: FPC-telS-A is a GP-HEAD holdout (the
frozen CNN saw it). The sub geometry is deliberately absent from this
round per the tasking (cape + island); its single-member null band is
undefined anyway — if a sub fit is wanted later it is the one-line
`nr_sub_v4` analog of the lines above.
