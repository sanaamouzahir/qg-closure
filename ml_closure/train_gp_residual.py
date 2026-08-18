"""
Residual-GP head on a FROZEN plateaued CNN (Sanaa GO 2026-07-22).

    r(p) = ( Pi*(p) - Pi_hat_CNN(p) ) / sigma_loc(p)      [standardized residual]
    GP:   z(p) = [F frozen CNN features, Pi_hat_std, zeta, zeta_dot/zdot_sd,
                  sdf/D]  ->  r(p)  with variance     [(F+4)-dim RBF-ARD SVGP]
    F = cnn.cnn.out_dim, read from the CHECKPOINT (32 on the v4-NR line, 16 on
    the v3 line) -- never assume a fixed width (L014: this docstring once said
    16/20-dim while every live checkpoint was 32/36).
    Pi_final = Pi_hat_CNN + sigma_loc * m(p);   Var = sigma_loc^2 * (v + noise)

Only the GP trains (kernel hypers, variational params, ONE homoscedastic noise).
The CNN, its head, sigma_loc, zdot_sd are frozen checkpoint state.

CORRECTION 2026-08-10 (L014 — this docstring previously claimed that freezing
the CNN "structurally closed" the noise-buyout failure family; it does not, and
the false rationale was load-bearing). Freezing removes the mean/noise TRADE,
but not the buyout: with the mean frozen the ELBO cannot reduce the residual at
all, so its only remaining lever on the likelihood is the noise term, and it
migrates variance out of the kernel into the noise. Measured at the fixed point:
noise share of predictive variance 97.3% (submarine v4NR), 98.3% (FPC v3p),
91-97% (cape) — reproducible across three geometries and four noise
initialisations, which converge to the SAME fixed point. Consequence: val NLL
can rise monotonically from the first epoch, so "select lowest val NLL" returns
epoch 0 (observed: piff_cape_gpres_v3p, and again on both v4NR retrains
20128056 / 20128150). See docs/UQ_PLAN_OOD_2026-08-10.md.

--noise-fix / --noise-fix-frac (Stage 1) close the channel by construction.

--ctx-window-frames (HYBRID, Sanaa mandate 2026-08-16) adds a per-window
CONTEXT block of the OOD gate's flow summaries (ctx_features.py; the gate
separated the OOD members at AUROC 0.82/0.98/1.00 where CNN feature space
scored 0.39-0.43) to the GP input, under an ADDITIVE kernel
    k = k_pix(pixel block, RBF-ARD, fitted)
      + k_ctx(context block, RBF, single lengthscale, FROZEN).
The context lengthscale (in train-window standard deviations) and the
context outputscale are SET AND NEVER FITTED: the ELBO maximizes predictive
likelihood on all-ID data, where the novelty axes carry no residual signal,
so its best move is lengthscale -> inf (kernel ignores the axes) -- the
same optimizer pathology already measured twice (between-member v_GP spread
51x -> 1.10x under kernel training; outputscale collapse 12x-69x under
pinned noise). Frozen hypers are VERIFIED unchanged after every epoch and
the fitted kernel's decay along every context axis is measured and gated
before the run is allowed to finish (ctx_decay_check).
Default --ctx-window-frames 0 = the production single-block path,
bit-identical; the hybrid run differs from production by the context block
alone (single-factor).

--pool-cnn-ckpts (H1 test, 2026-08-16) fits the SAME GP on residuals pooled
over several CNN states along one training trajectory, to ask whether a GP
that has only ever seen a CONVERGED CNN's residual is the reason v_GP carries
no novelty signal (UQ_PLAN_OOD_2026-08-10 R2/R8). GP inputs stay in the
reference checkpoint's feature frame, so the encoder geometry is held fixed
and the run is a single-factor test — see pooled_inputs_and_residual.

--gp-input replaced (Sanaa ruling 2026-08-17: "fully drop the cnn feature
and reynolds feature and instead use the inputs we used for the gate ... as
well as the cnn prediction"; sdf ruling same day: "sdf stays, ycnn stays +
the 14 features") REPLACES the GP input space instead of extending it:

    phi = [ y_hat_CNN (pred_std), sdf/D_chi | 14 gate flow summaries ]

16 dims. DROPPED ENTIRELY: the 32 encoder features, zeta, zeta_dot. Nothing
the GP sees routes through the CNN encoder except the CNN's own scalar
output. The hybrid's additive k_pix + k_ctx split existed to wall the
novelty axes off from 33 encoder axes that carry no OOD signal; with the
encoder axes gone the split has no purpose, so the kernel is ONE RBF with
a TWO-GROUP FROZEN metric (Sanaa metric ruling 2026-08-17):

  * the 14-dim window block is WHITENED by the ID TRAINING covariance
    (Mahalanobis on that block, fit_ctx_whitener) -- per-axis
    standardization equalizes marginals but does not decorrelate, and the
    summaries are correlated (om_std_near with om_std_far, u_std with
    v_std), so a diagonal metric double-counts shared directions.
    Conditioning handled by eigen-TRUNCATION, never a ridge: an earlier
    Mahalanobis probe had cond(Sigma) infinite pre-ridge (eff rank 30.84
    of 36) and ID-degenerate axes divided by the regulariser manufactured
    fake separation. cond/eff-rank/dropped axes are reported.
  * one frozen lengthscale per GROUP: ls_ctx over the whitened block,
    ls_pix over the standardized per-pixel pair (pred_std, sdf/D). Two
    scales because the granularities differ: the window block is constant
    within a window while sdf sweeps its full clipped range across every
    crop -- under one shared scale the within-window pixel variation adds
    distance between every pixel pair and can drown the between-window
    separation (the same dilution the 32 dropped features caused).
  * L014 (fact + verification): LEARNED per-axis ARD is the trap, not
    per-dimension lengthscales as such -- the ELBO fits on all-ID data
    where the novelty axes carry no residual signal, so its cheapest move
    widens them into irrelevance (measured: between-member v_GP spread
    51x -> 1.10x under kernel training; outputscale collapse 12x-69x under
    pinned noise). FROZEN per-group scales close that channel.

Both lengthscales AND the outputscale are SET AND FROZEN, resolved from
IN-DISTRIBUTION data ONLY (hard constraint: setting any scale to sharpen
an OOD member's separation would tune the detector on the thing it must
detect -- _assert_id_only enforces the operand population structurally):
ls_ctx from the ID val->train nearest-window distance IN WHITENED UNITS
(--ctx-lengthscale-sd auto), ls_pix from the ID val-pixel -> train-pixel
NN distance in standardized units (--pix-lengthscale-sd auto, floor 1.0 =
one train-sigma), the outputscale at --ctx-outputscale-frac * Var(r) --
with the lengthscales pinned, outputscale -> 0 is the optimizer's
remaining escape, measured at 12x-69x this campaign. Standardization: ctx
axes by the TRAIN-window scaler (ContextProvider) before whitening;
pred_std and sdf/D by a TRAIN-pixel scaler fitted on the stratified
window sample (every train window's middle frame contributes -- the same
ID train population the window summaries are scaled on), stored in the
checkpoint (ctx['pix_scaler'], ctx['ctx_whiten']).
Inducing points: --n-inducing auto = 2 per train window, window-stratified
(every train window's EXACT ctx row present; see assemble_stratified_
centers). Rationale: the ctx block has exactly n_train_windows distinct
rows, so beyond that, points add diversity only along the two per-pixel
axes; 1/window leaves a window's own inducing set with zero within-window
resolution in (pred_std, sdf), 2/window is the minimum that can carry a
within-window gradient, and 512 (sized for the 36-dim space) would spend
3x per window on 2 axes. Coverage/decay gates (ctx_decay_check) and the
frozen-hyper assert run unchanged -- they caught the inducing-sampling bug.

--gp-input region (Sanaa-approved next-gen design, 2026-08-17) SUPERSEDES
the 16-dim replaced space with two changes, same frozen-metric discipline:

CHANGE 1 -- REGION-RESOLVED INPUTS. The window flow summaries are computed
PER REGION (body / formation / rest -- the sigma_loc `reg` partition), each
over THAT region's fluid pixels only, and every pixel reads ITS OWN
region's row -- the sigma_loc table read (sig_rms[reg, .]) applied to the
context table (L004), never a concatenation of all three rows (dimension
dilution, cured twice this campaign). The 4 spectral summaries stay GLOBAL
(decision (a)): full-frame FFT quantities, not computable per region
without a mask-window convention that contaminates the spectrum (L013),
and the spectral state is genuinely a whole-flow property. The gate's
om_{mean,std,skew,kurt}_{near,far} pairs COLLAPSE to the own-region
moments (the near/far sdf split was a crude 2-region version of this);
u_std, v_std likewise per region.

    phi(x,t) = [ 4 global spectral | 6 own-region summaries
                 | xi(x) (the sigc plane) | y_hat_CNN | sdf/D_chi ]

13 dims pre-whitening: 3 per-pixel axes [pred_std, sdf/D, xi] standardized
by an ID-train pixel scaler under one frozen group lengthscale, and the
10-dim window/region block whitened by the ID-TRAIN covariance of the
FLATTENED (window, region) row population (eigen-truncation, never a
ridge) under the second frozen group lengthscale. Inducing points are
stratified per (window, REGION) -- 2 per cell, `--n-inducing auto` =
6/train-window: the coverage argument that motivated window stratification
extends to the row population pixels actually read; per-window-only
stratification would leave 2 of 3 region rows absent and their pixels'
ID coverage governed by a sampling accident (the cape failure mode).

CHANGE 2 -- FROZEN HETEROSCEDASTIC NOISE TABLE. The single homoscedastic
sigma_n^2 becomes a per-(region, xi-bin) table sigma_n^2(r, b),
N_REGIONS x model.sigma_loc_bins (3 x 24), FITTED ONCE from the
training-split residuals r = y/sigma_loc - y_hat_CNN (the training
pipeline's own residual path) and FROZEN -- the sigma_loc pattern exactly:
Var of r over the training pixels of bin B_{r,b}, piecewise-linear in xi
within each region, each point reading its own region's row. THE POINT of
freezing: a flexible fitted noise function is the ELBO's cheapest escape
(inflate noise wherever the fit is poor, learn nothing) -- the abdication
dynamic measured twice this campaign (91-98% noise share; noise buyout).
The table is fitted OUTSIDE the ELBO and asserted byte-unchanged every
epoch (RegionNoiseTable.assert_frozen). Likelihood:
gpytorch.likelihoods.FixedNoiseGaussianLikelihood (1.15.2) with per-point
noise supplied at EVERY call (`mll(gp(z), r, noise=sigma_n^2(phi_i))`), so
the ELBO data term weights points by 1/sigma_n^2(phi_i); predictive
variance = v_GP + sigma_n^2(phi); z-scores per point. The checkpoint
records per (region, bin) the noise value, n_pixels, and the (shared)
fitting time-window. CALIBRATION VERIFICATION built in: after fitting,
mean(z^2) per (region, bin) on the held-out val split is written to
final.yaml for best.pt AND last.pt -- ~1 per bin if the table is right
(L006 turned from post-hoc rescue into verification).

zeta/zeta_dot/Pi_hat
are information-redundant with the FiLM-conditioned features (Sanaa 2026-07-22
discussion) — kept as explicit ARD axes (production/hybrid paths); their
trained lengthscales are the verdict on whether the kernel wanted them.

ELBO num_data = N total valid train pixels (same contract as train_piff).
Selection: lowest val NLL (spec S3.3). Assembled val_loss (standardized MSE of
Pi_final vs truth) is logged for direct comparability with the CNN blocks.
Monitor grammar preserved; zeta_ls slot = the TRUE zeta ARD lengthscale.
NaN policy: 2-strike in-process abort, exit 9.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import gpytorch

from ctx_features import (ContextProvider, RegionContextProvider,
                          ctx_feature_names)
from ood_summaries import N_REGIONS
from dataset_piff import (load_conf, build_runs, PiffCropDataset,
                          count_masked_pixels, describe, _f)
from model_cnn import PiffCNN
from model_piff import _kmeans

HERE = Path(__file__).resolve().parent
# gp input dim is DYNAMIC: cnn.out_dim features + [pred_std, zeta, zdot, sdf/D]
GP_EXTRA = 4


class ResidualSVGP(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points):
        m = inducing_points.shape[0]
        var_dist = gpytorch.variational.CholeskyVariationalDistribution(m)
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, var_dist, learn_inducing_locations=True)
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.shape[-1]))

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


class HybridResidualSVGP(gpytorch.models.ApproximateGP):
    """Additive-kernel SVGP over [pixel block | window-context block]:

        k = k_pix (ScaleKernel(RBF-ARD) over dims 0..n_pix-1, FITTED)
          + k_ctx (ScaleKernel(RBF, one shared lengthscale) over the last
                   n_ctx dims, SET AND FROZEN by the trainer)

    Sanaa's design 2026-08-16. k_ctx's lengthscale AND outputscale are
    frozen because the ELBO, fit on all-in-distribution data, has no
    incentive to keep axes that carry no residual signal on ID data: its
    cheapest move is to widen them into irrelevance (measured twice on this
    campaign -- v_GP spread 51x -> 1.10x; outputscale collapse 12x-69x).
    No ARD on the context block: rows are standardized per axis by the
    TRAIN-window scaler, so one lengthscale in std units is the intended
    Mahalanobis-diagonal geometry (Sanaa: "If ARD is an issue no need for
    ARD"). Predictive-variance consequence: for a window whose context is
    far from every inducing context, k_ctx(x, Z) -> 0 while
    k_ctx(x, x) = outputscale_ctx stays, so v_GP gains ~outputscale_ctx of
    irreducible novelty variance -- the OOD signal, by construction rather
    than by the optimizer's grace."""

    def __init__(self, inducing_points, n_ctx):
        m, d = inducing_points.shape
        n_ctx = int(n_ctx)
        if not 0 < n_ctx < d:
            raise ValueError(f'n_ctx={n_ctx} must be in (0, {d})')
        var_dist = gpytorch.variational.CholeskyVariationalDistribution(m)
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, var_dist, learn_inducing_locations=True)
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        n_pix = d - n_ctx
        k_pix = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(
            ard_num_dims=n_pix, active_dims=tuple(range(n_pix))))
        k_ctx = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(
            active_dims=tuple(range(n_pix, d))))
        self.covar_module = k_pix + k_ctx
        self.n_pix, self.n_ctx = n_pix, n_ctx

    @property
    def k_pix(self):
        return self.covar_module.kernels[0]

    @property
    def k_ctx(self):
        return self.covar_module.kernels[1]

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


class ReplacedInputSVGP(gpytorch.models.ApproximateGP):
    """SVGP over the REPLACED input space (Sanaa 2026-08-17):

        z = [pred_std, sdf/D (standardized) | WHITENED window block]
        k(x,x') = out * exp( -|d_pix|^2/(2 ls_pix^2) - |d_ctx|^2/(2 ls_ctx^2) )

    One RBF whose ARD lengthscale vector holds exactly TWO distinct frozen
    values (group metric), over inputs whose ctx block is already
    Mahalanobis-whitened by the ID TRAIN covariance (ReplacedProjector).

    L014 justification (fact + how verified): learned per-axis ARD is the
    measured trap, not per-dimension lengthscales as such. The ELBO fits on
    all-in-distribution data, where the novelty axes carry no signal about
    the residual, so its cheapest move is widening them into irrelevance --
    measured this campaign as between-member v_GP spread collapsing
    51x -> 1.10x under kernel training, and outputscale collapsing 12x-69x
    under pinned noise. Here BOTH group lengthscales and the outputscale
    are set from ID data and frozen (freeze_replaced_kernel), verified
    unchanged after every epoch (assert_replaced_frozen). Trainable state:
    variational distribution, inducing locations, constant mean, noise
    (unless --noise-fix*)."""

    def __init__(self, inducing_points, n_ctx, pix_names=None):
        m, d = inducing_points.shape
        n_ctx = int(n_ctx)
        pix_names = tuple(pix_names) if pix_names else REP_PIX_NAMES
        if not 0 < n_ctx < d:
            raise ValueError(f'n_ctx={n_ctx} must be in (0, {d})')
        if d - n_ctx != len(pix_names):
            raise ValueError(f'replaced input has {d - n_ctx} pixel axes, '
                             f'expected {len(pix_names)} '
                             f'{pix_names}')
        var_dist = gpytorch.variational.CholeskyVariationalDistribution(m)
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, var_dist, learn_inducing_locations=True)
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=d))
        self.n_pix, self.n_ctx = d - n_ctx, n_ctx
        self.pix_names = pix_names

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


REP_PIX_NAMES = ('pred_std', 'sdf_D')    # replaced: two per-pixel axes
# region-resolved: xi (the sigc plane, the pixel's region-relative
# coordinate) joins the per-pixel group (Sanaa design 2026-08-17)
REGION_PIX_NAMES = ('pred_std', 'sdf_D', 'xi')
REP_EIG_TOL = 1.0e-6                     # relative eigen-truncation tol


def freeze_replaced_kernel(gp, ls_pix, ls_ctx, outputscale):
    """Set the two-group lengthscale vector + outputscale and freeze them.
    Frozen because the ELBO's cheapest move on all-ID data is widening the
    novelty axes / shrinking the outputscale (see class docstring)."""
    # Built on the KERNEL'S own device: gpytorch's lengthscale setter runs
    # the constraint check against the raw parameter's device, so a CPU
    # tensor here crashes a CUDA fit (measured: jobs 20679213/14, 40 s in).
    dev = gp.covar_module.base_kernel.raw_lengthscale.device
    ls = torch.cat([torch.full((gp.n_pix,), float(ls_pix)),
                    torch.full((gp.n_ctx,), float(ls_ctx))]).double().to(dev)
    gp.covar_module.base_kernel.lengthscale = ls
    gp.covar_module.outputscale = float(outputscale)
    gp.covar_module.base_kernel.raw_lengthscale.requires_grad_(False)
    gp.covar_module.raw_outputscale.requires_grad_(False)


def assert_replaced_frozen(gp, ls_pix, ls_ctx, outputscale, where):
    """VERIFIED, not assumed: the frozen group metric must still be exactly
    what the trainer set. Any drift = the collapse channel reopened."""
    got = gp.covar_module.base_kernel.lengthscale.detach().cpu().reshape(-1)
    want = torch.cat([torch.full((gp.n_pix,), float(ls_pix)),
                      torch.full((gp.n_ctx,), float(ls_ctx))]).to(got.dtype)
    got_os = float(gp.covar_module.outputscale.detach().cpu())
    if got.numel() != want.numel() \
            or not torch.allclose(got, want, rtol=1e-5, atol=0.0) \
            or abs(got_os - outputscale) > 1e-5 * abs(outputscale):
        raise SystemExit(
            f'[{where}] FROZEN replaced kernel moved: lengthscales '
            f'{got.tolist()} vs set (pix {ls_pix!r} x{gp.n_pix}, ctx '
            f'{ls_ctx!r} x{gp.n_ctx}), outputscale {got_os!r} vs '
            f'{outputscale!r} -- the collapse channel is open; aborting')
    if gp.covar_module.base_kernel.raw_lengthscale.requires_grad \
            or gp.covar_module.raw_outputscale.requires_grad:
        raise SystemExit(f'[{where}] replaced kernel params have '
                         f'requires_grad -- freeze was undone')


def fit_ctx_whitener(rows_tr, tol_rel=REP_EIG_TOL):
    """Whitener for the window block: Sigma = covariance of the STANDARDIZED
    ID TRAIN window rows (so Sigma is a correlation matrix up to sampling
    noise), eigendecomposed; W = diag(1/sqrt(lam_kept)) V_kept^T maps a
    standardized row to coordinates in which the ID train cloud is
    isotropic (Mahalanobis metric on the block).

    Conditioning is handled by eigen-TRUNCATION, deliberately NOT a ridge:
    the campaign's earlier Mahalanobis probe had cond(Sigma) infinite
    pre-ridge (effective rank 30.84 of 36) and constant-within-member axes
    landing in the ridge null space produced a division by the regulariser
    that looked like separation. A direction with no ID variance cannot be
    calibrated in ID units, so it is REMOVED (reported), never amplified.

    POPULATION: ID training windows only (the hard ID-only constraint on
    every piece of the metric). Returns mean, W (r, n), spectrum and the
    conditioning report."""
    X = np.asarray(rows_tr, dtype=np.float64)
    n_win, n_ax = X.shape
    if n_win < n_ax + 2:
        raise SystemExit(f'ctx whitener: only {n_win} train windows for '
                         f'{n_ax} axes -- covariance is not estimable')
    mu = X.mean(axis=0)
    Xc = X - mu
    S = Xc.T @ Xc / (n_win - 1)
    lam, V = np.linalg.eigh(S)                     # ascending
    lam_max = float(lam[-1])
    if not np.isfinite(lam).all() or lam_max <= 0:
        raise SystemExit(f'ctx whitener: degenerate spectrum {lam}')
    keep = lam > tol_rel * lam_max
    if int(keep.sum()) == 0:
        raise SystemExit('ctx whitener: no eigen-direction survives')
    W = (V[:, keep] / np.sqrt(lam[keep])).T        # (r, n_ax)
    lam_min = float(lam[0])
    return {'mean': mu, 'W': W,
            'eigvals_desc': lam[::-1].copy(),
            'cond_full': (float(lam_max / lam_min) if lam_min > 0
                          else float('inf')),
            'cond_kept': float(lam_max / float(lam[keep].min())),
            'eff_rank': float(lam.sum() ** 2 / float((lam ** 2).sum())),
            'rank_kept': int(keep.sum()), 'n_dropped': int((~keep).sum()),
            'tol_rel': float(tol_rel),
            'population': 'standardized ID TRAIN window rows'}


def fit_pix_scaler(pix_raw, names=REP_PIX_NAMES):
    """Mean/sd of the raw per-pixel axes (`names`: [pred_std, sdf/D] for
    the replaced space, + xi for the region space) over the sampled ID
    TRAIN pixel population (every train window's middle frame via the
    stratified sample -- the same train population the window summaries
    are scaled on, as mandated). The RBF only uses sd, but mu is kept so
    inducing coordinates read in train-sigma units. Degenerate sd refused
    (L016)."""
    X = np.asarray(pix_raw, dtype=np.float64)
    if X.shape[-1] != len(names):
        raise SystemExit(f'pix scaler: {X.shape[-1]} columns for axes '
                         f'{names}')
    mu, sd = X.mean(axis=0), X.std(axis=0)
    if not np.isfinite(X).all() or not (sd > 1e-12).all():
        raise SystemExit(f'replaced pix scaler unusable: mu={mu} sd={sd}')
    return {'mu': mu, 'sd': sd, 'names': list(names),
            'population': ('sampled masked ID TRAIN pixels, every train '
                           'window (middle frame), stratified sample')}


class ReplacedProjector:
    """Full hybrid z -> the replaced input [pred_std, sdf/D | whitened ctx].

    Column selection out of gp_inputs_and_residual's own z (the training
    pipeline's code path, L004: pred_std and sdf/D are the SAME tensors
    production uses; the 32 encoder features and zeta/zeta_dot are DROPPED,
    never rescaled into irrelevance). Pixel pair standardized by the
    ID-train pix scaler; ctx block whitened by the ID-train covariance."""

    PIX_NAMES = REP_PIX_NAMES
    EXTRA_COLS = 0        # per-pixel columns after the GP_EXTRA block
    input_space = 'replaced'

    def __init__(self, F_dim, n_ctx_std, pix_mu, pix_sd, ctx_mean, ctx_W):
        npx = len(self.PIX_NAMES)
        self.F_dim = int(F_dim)
        self.n_ctx_std = int(n_ctx_std)
        self.pix_mu = torch.as_tensor(np.asarray(pix_mu),
                                      dtype=torch.float64).reshape(-1)
        self.pix_sd = torch.as_tensor(np.asarray(pix_sd),
                                      dtype=torch.float64).reshape(-1)
        if self.pix_mu.numel() != npx or self.pix_sd.numel() != npx \
                or not torch.isfinite(self.pix_mu).all() \
                or not (self.pix_sd > 0).all():
            raise SystemExit(f'{self.input_space} projector: bad pix scaler '
                             f'mu={pix_mu} sd={pix_sd} (axes '
                             f'{self.PIX_NAMES})')
        self.ctx_mean = torch.as_tensor(np.asarray(ctx_mean),
                                        dtype=torch.float64).reshape(-1)
        self.ctx_W = torch.as_tensor(np.asarray(ctx_W), dtype=torch.float64)
        if self.ctx_W.ndim != 2 \
                or self.ctx_W.shape[1] != self.n_ctx_std \
                or self.ctx_mean.numel() != self.n_ctx_std:
            raise SystemExit(f'{self.input_space} projector: whitener shape '
                             f'{tuple(self.ctx_W.shape)} vs n_ctx_std '
                             f'{self.n_ctx_std}')
        self.n_ctx = int(self.ctx_W.shape[0])       # whitened rank r
        self.n_pix = npx
        self.n_dim = self.n_pix + self.n_ctx
        # full-z columns of the pixel axes: pred_std, sdf/D (+ xi in the
        # region layout, which appends [xi, reg] after the GP_EXTRA block)
        self.pix_cols = [self.F_dim, self.F_dim + 3] \
            + [self.F_dim + GP_EXTRA + j for j in range(npx - 2)]
        self.ctx_col0 = self.F_dim + GP_EXTRA + self.EXTRA_COLS

    def standardize_pix(self, p):
        """(..., 2) raw [pred_std, sdf/D] -> train-sigma units. The ONE
        rule -- the inducing init and every forward share it."""
        out = (p.double() - self.pix_mu.to(p.device)) \
            / self.pix_sd.to(p.device)
        return out.to(p.dtype)

    def whiten_ctx(self, c):
        """(..., n_ctx_std) standardized rows -> (..., r) whitened."""
        if c.shape[-1] != self.n_ctx_std:
            raise SystemExit(f'whiten_ctx: {c.shape[-1]} axes, expected '
                             f'{self.n_ctx_std}')
        out = (c.double() - self.ctx_mean.to(c.device)) \
            @ self.ctx_W.to(c.device).T
        return out.to(c.dtype)

    def __call__(self, z):
        full = self.F_dim + GP_EXTRA + self.EXTRA_COLS + self.n_ctx_std
        if z.shape[-1] != full:
            raise SystemExit(f'{self.input_space} projection: z has '
                             f'{z.shape[-1]} dims, expected the full layout '
                             f'{full} (F={self.F_dim} + {GP_EXTRA} + '
                             f'{self.EXTRA_COLS} extra + ctx '
                             f'{self.n_ctx_std})')
        pix = self.standardize_pix(z[..., self.pix_cols])
        ctx = self.whiten_ctx(z[..., self.ctx_col0:])
        return torch.cat([pix, ctx], dim=-1)


class RegionProjector(ReplacedProjector):
    """Full region-layout z -> [pred_std, sdf/D, xi (standardized)
    | whitened own-region window block].

    Full-z layout (gp_inputs_and_residual, region path):
        [f0..f(F-1), pred_std, zeta, zdn, sdf | xi, reg | c_own(n_ctx_std)]
    The reg identity column (F + GP_EXTRA + 1) is DROPPED from the GP
    input -- it exists so the frozen noise table and diagnostics can read
    each point's region from the same z the projector consumes; the region
    information the kernel sees is carried by the own-region summary block
    and xi."""

    PIX_NAMES = REGION_PIX_NAMES
    EXTRA_COLS = 2            # xi, reg
    input_space = 'region'

    @property
    def reg_col(self):
        return self.F_dim + GP_EXTRA + 1


def replaced_projector(ctx_meta, F_dim):
    """Projector for a CONSUMER, rebuilt from checkpoint ctx metadata.
    Returns None unless the checkpoint is a replaced- or region-input GP --
    callers pass the result straight to
    gp_inputs_and_residual(..., rep=...)."""
    space = None if ctx_meta is None else ctx_meta.get('input_space')
    if space not in ('replaced', 'region'):
        return None
    klass = RegionProjector if space == 'region' else ReplacedProjector
    ps, wh = ctx_meta['pix_scaler'], ctx_meta['ctx_whiten']
    return klass(int(F_dim), int(ctx_meta['n_ctx_std']),
                 np.asarray(ps['mu']), np.asarray(ps['sd']),
                 np.asarray(wh['mean']), np.asarray(wh['W']))


class RegionNoiseTable:
    """FROZEN heteroscedastic noise table sigma_n^2(region, xi-bin),
    (N_REGIONS, n_bins) -- the sigma_loc pattern exactly: values live at
    the xi-bin CENTERS on [0, 1], each point reads ITS OWN region's row
    (sig_rms[reg, .] advanced indexing, L004) with piecewise-LINEAR
    interpolation in xi within the region (constant beyond the first/last
    center -- continuous everywhere by construction).

    THE POINT of freezing: a flexible fitted noise function is the ELBO's
    cheapest escape -- inflate the noise wherever the fit is poor, learn
    nothing (the abdication dynamic measured twice this campaign: 91-98%
    noise share; noise buyout). The table is fitted ONCE from the
    TRAINING-split residuals OUTSIDE the ELBO (fit_region_noise_table), is
    never a Parameter, never enters an optimizer, and assert_frozen
    re-verifies it byte-unchanged every epoch."""

    def __init__(self, sigma_n2, n_px, edges, meta):
        self.table = torch.as_tensor(np.asarray(sigma_n2),
                                     dtype=torch.float64)
        self.n_px = np.asarray(n_px, dtype=np.int64)
        self.edges = np.asarray(edges, dtype=np.float64)
        if self.table.ndim != 2 or self.table.shape != tuple(self.n_px.shape):
            raise SystemExit(f'noise table shape {tuple(self.table.shape)} '
                             f'vs n_px {self.n_px.shape}')
        if self.edges.shape != (self.table.shape[1] + 1,):
            raise SystemExit(f'noise table edges {self.edges.shape} vs '
                             f'{self.table.shape[1]} bins')
        if not torch.isfinite(self.table).all() or not (self.table > 0).all():
            raise SystemExit(f'noise table has non-positive/non-finite '
                             f'entries: {self.table.tolist()}')
        self.centers = torch.as_tensor(
            0.5 * (self.edges[:-1] + self.edges[1:]), dtype=torch.float64)
        self.n_regions, self.n_bins = self.table.shape
        self.meta = dict(meta)
        self._frozen_copy = self.table.clone()

    # ------------------------------------------------------------------ #
    def interp(self, reg, s):
        """sigma_n^2 per point: reg (...,) integer region ids, s (...,) xi.
        The EXACT sigma_loc read: clamp to the center range, bucketize,
        linear weights, table[reg, lo/hi]. Returns float64 on reg's
        device."""
        c = self.centers.to(s.device)
        tab = self.table.to(s.device)
        reg = reg.long()
        if int(reg.numel()) and (int(reg.min()) < 0
                                 or int(reg.max()) >= self.n_regions):
            raise SystemExit(f'noise table: region id out of range '
                             f'[{int(reg.min())}, {int(reg.max())}] vs '
                             f'{self.n_regions} regions')
        sc = s.double().clamp(float(c[0]), float(c[-1]))
        hi = torch.bucketize(sc, c).clamp(1, c.numel() - 1)
        lo = hi - 1
        w = (sc - c[lo]) / (c[hi] - c[lo])
        return (1.0 - w) * tab[reg, lo] + w * tab[reg, hi]

    def bin_index(self, s):
        """The FIT binning (edge assignment, not center interpolation) --
        the aggregation key of the calibration table."""
        e = torch.as_tensor(self.edges, dtype=torch.float64,
                            device=s.device)
        return (torch.bucketize(s.double(), e, right=True) - 1) \
            .clamp(0, self.n_bins - 1)

    def noise_for_batch(self, b):
        """Per-point sigma_n^2 for a training/eval batch, masked flat in
        the SAME order gp_inputs_and_residual masks z and r (identical
        boolean mask, row-major)."""
        if 'reg' not in b or 'sigc' not in b:
            raise SystemExit('heteroscedastic noise table: batch has no '
                             'reg/sigc planes -- the CNN conf must carry '
                             'the region partition')
        m = b['mask']
        return self.interp(b['reg'][m], b['sigc'][m])

    # ------------------------------------------------------------------ #
    def assert_frozen(self, where):
        """VERIFIED, not assumed, every epoch: the table the ELBO weighted
        with must still be byte-identical to the fitted one."""
        if not torch.equal(self.table, self._frozen_copy):
            raise SystemExit(f'[{where}] FROZEN noise table changed -- the '
                             f'noise-buyout channel is open; aborting')
        if isinstance(self.table, torch.nn.Parameter) \
                or self.table.requires_grad:
            raise SystemExit(f'[{where}] noise table is trainable state')

    def stats(self):
        lo, hi = float(self.table.min()), float(self.table.max())
        return {'min': lo, 'max': hi, 'ratio_max_min': hi / lo,
                'weight_note': ('ELBO data term weights points by '
                                '1/sigma_n^2(phi_i): the max/min ratio is '
                                'the downweighting factor the heavy-tail '
                                'bins receive relative to the quietest '
                                'bin')}

    def state(self):
        return {'sigma_n2': self.table.numpy().copy(),
                'n_px': self.n_px.copy(),
                'edges': self.edges.copy(),
                'meta': dict(self.meta)}

    @classmethod
    def from_state(cls, st):
        return cls(np.asarray(st['sigma_n2']), np.asarray(st['n_px']),
                   np.asarray(st['edges']), dict(st.get('meta', {})))


def region_noise_table(ck):
    """Rebuild the frozen noise table a region checkpoint recorded, or None
    for every other checkpoint kind. Consumers use THIS (L004)."""
    st = ck.get('noise_table')
    return None if st is None else RegionNoiseTable.from_state(st)


def apply_likelihood(lik, post, sn2=None):
    """ONE predictive-marginal path for every checkpoint kind: homoscedastic
    likelihoods are called plain; a FixedNoiseGaussianLikelihood (region
    checkpoints) MUST be given its per-point noise -- calling it without
    would silently fall back to the stored placeholder and misreport the
    predictive variance."""
    if sn2 is not None:
        return lik(post, noise=sn2)
    if isinstance(lik, gpytorch.likelihoods.FixedNoiseGaussianLikelihood):
        raise SystemExit('heteroscedastic checkpoint: apply_likelihood '
                         'needs the per-point sigma_n^2 '
                         '(region_noise_table(ck).noise_for_batch(b))')
    return lik(post)


def _assert_id_only(ctx, conf):
    """HARD CONSTRAINT (Sanaa 2026-08-17): every frozen scale is resolved
    from IN-DISTRIBUTION data only -- setting a lengthscale so as to
    sharpen an OOD member's separation would tune the detector on the
    thing it must detect. Structural check: the resolution operands are
    rows of THIS provider and pixels of THIS conf's datasets, so it
    suffices that the provider's member list is exactly the training
    conf's member list (no OOD member dir was ever handed in)."""
    names = sorted(Path(p).name for p in conf['data']['runs'])
    if sorted(ctx.members) != names:
        raise SystemExit(f'ID-only violation: provider members '
                         f'{sorted(ctx.members)} != conf training members '
                         f'{names} -- a non-training member reached the '
                         f'lengthscale-resolution path')


def pixel_kernel(gp):
    """The fitted pixel-block ScaleKernel for any GP class -- the object
    whose ARD lengthscales / outputscale the monitor grammar reports.
    (For ReplacedInputSVGP this is the single frozen group-metric kernel.)"""
    return gp.k_pix if isinstance(gp, HybridResidualSVGP) else gp.covar_module


def prior_variance(gp):
    """k(x,x) = the v_GP ceiling: outputscale (production) or
    outputscale_pix + outputscale_ctx (hybrid). Every v_GP/outputscale
    reading must use THIS ceiling."""
    tot = float(pixel_kernel(gp).outputscale.detach().cpu())
    if isinstance(gp, HybridResidualSVGP):
        tot += float(gp.k_ctx.outputscale.detach().cpu())
    return tot


def freeze_ctx_kernel(gp, lengthscale_sd, outputscale):
    gp.k_ctx.base_kernel.lengthscale = float(lengthscale_sd)
    gp.k_ctx.outputscale = float(outputscale)
    gp.k_ctx.base_kernel.raw_lengthscale.requires_grad_(False)
    gp.k_ctx.raw_outputscale.requires_grad_(False)


def assert_ctx_frozen(gp, lengthscale_sd, outputscale, where):
    """VERIFIED, not assumed (the mandate): the frozen context hypers must
    still be exactly what the trainer set. Any drift means the optimizer
    reached them -- the collapse channel reopened -- and the run is invalid."""
    got_ls = float(gp.k_ctx.base_kernel.lengthscale.detach().cpu())
    got_os = float(gp.k_ctx.outputscale.detach().cpu())
    ok = (abs(got_ls - lengthscale_sd) <= 1e-5 * abs(lengthscale_sd)
          and abs(got_os - outputscale) <= 1e-5 * abs(outputscale))
    if not ok:
        raise SystemExit(
            f'[{where}] FROZEN ctx kernel moved: lengthscale {got_ls!r} vs '
            f'set {lengthscale_sd!r}, outputscale {got_os!r} vs set '
            f'{outputscale!r} -- the collapse channel is open; aborting')
    if gp.k_ctx.base_kernel.raw_lengthscale.requires_grad \
            or gp.k_ctx.raw_outputscale.requires_grad:
        raise SystemExit(f'[{where}] ctx kernel params have requires_grad '
                         f'-- freeze was undone')


@torch.no_grad()
def ctx_decay_check(gp, ctx, lengthscale_sd, outputscale, outdir=None,
                    whiten=None):
    """Measure -- never assume -- that k_ctx decays over context offsets of
    the size the gate observed on OOD members.

    Population: standardized VAL window rows (held-out ID windows; TRAIN
    scaler), against the FITTED inducing points' context block (inducing
    locations are learned, so this must be read after training).

      near      = median over val windows of max_z k_ctx(v, z)/outputscale
                  (ID coverage: should be ~1; hard floor 0.25)
      far(d, a) = the same with the window displaced by d train-stds along
                  kept axis a. Hard gate: far(4, a) <= 0.5 * near for EVERY
                  axis -- an axis that fails cannot flag novelty and the fit
                  is not accepted.

    The definitive OOD-range reading needs real OOD members (stage0_vgp_ood
    reports per-member ctx distance + k_ctx); this gate catches the
    collapse/coverage failures that are measurable at fit time.

    `whiten` (replaced-input GP): callable mapping STANDARDIZED rows to the
    whitened coordinates the GP actually sees. Displacements stay defined
    in the ORIGINAL standardized axes (the units the gate observed OOD
    offsets in) and are mapped through the whitener, so far(d, a) probes
    the kernel's response to a d-train-sigma offset along real axis a.

    AGGREGATION OVER PIXELS -- stated, not implicit (the number the gate
    thresholds on): the statistic is the CTX FACTOR of the kernel, which
    is constant across a window's pixels BY CONSTRUCTION (the ctx row is
    per-window), so it is a per-WINDOW statistic and no pixel aggregation
    enters. For the replaced GP the RBF factorizes over the two groups,
    k = k_pix_factor * k_ctx_factor with k_pix_factor <= 1, so `near` is
    an UPPER bound on the full kernel at any pixel of an ID window and
    1 - far is a LOWER bound on the novelty share every pixel of a
    displaced window earns. The measured full-kernel (both groups) ID-val
    coverage is reported separately (replaced_full_coverage)."""
    ls = float(lengthscale_sd)
    Zc = gp.variational_strategy.inducing_points.detach() \
        .cpu().double()[:, gp.n_pix:]
    V = ctx.rows_for_split('val')
    V = V.reshape(-1, V.shape[-1]).double()   # region: (win, region) rows
    if V.shape[0] == 0:
        raise SystemExit('ctx_decay_check: no val windows')

    def kmax(Q):
        Qw = whiten(Q).double() if whiten is not None else Q
        if Qw.shape[-1] != Zc.shape[-1]:
            raise SystemExit(f'ctx_decay_check: row dim {Qw.shape[-1]} vs '
                             f'inducing ctx dim {Zc.shape[-1]}')
        d2 = torch.cdist(Qw, Zc) ** 2
        return torch.exp(-d2 / (2.0 * ls * ls)).max(dim=1).values

    near = float(kmax(V).median())
    names_all = (ctx.axis_names_all() if hasattr(ctx, 'axis_names_all')
                 else ctx_feature_names())
    names = [n for n, k in zip(names_all, ctx.scaler['kept']) if k]
    table = {}
    worst = (None, -1.0)
    for a, nm in enumerate(names):
        row = {}
        for d in (1.0, 2.0, 4.0):
            Vd = V.clone()
            Vd[:, a] += d
            row[f'far_{d:g}sd'] = float(kmax(Vd).median())
        table[nm] = row
        if row['far_4sd'] > worst[1]:
            worst = (nm, row['far_4sd'])
    unit = ('(window, region)' if getattr(ctx, 'region_resolved', False)
            else 'window')
    report = {'population': (f'val split {unit} rows (TRAIN scaler'
                             + ('; whitened by the ID-train covariance'
                                if whiten is not None else '')
                             + ') vs FITTED inducing context block'),
              'statistic': (f'per-{unit.upper()} ctx factor of the kernel '
                            f'(constant across a {unit}\'s pixels; no '
                            'pixel aggregation). Upper bound on the full '
                            'kernel at any pixel (pixel factor <= 1 '
                            'multiplies it); displacements are in ORIGINAL '
                            'standardized axis units, mapped through the '
                            'whitener when one is active.'),
              'n_val_windows': int(V.shape[0]),
              'n_inducing': int(Zc.shape[0]),
              'ctx_lengthscale_sd': ls,
              'ctx_outputscale': float(outputscale),
              'near_med_kctx_over_out': near,
              'per_axis': table,
              'inducing_ctx_range': {
                  (nm if whiten is None else f'w{a}'):
                      [float(Zc[:, a].min()), float(Zc[:, a].max())]
                  for a, nm in enumerate(
                      names if whiten is None
                      else [f'w{j}' for j in range(Zc.shape[-1])])}}
    if outdir is not None:
        with open(Path(outdir) / 'ctx_kernel_check.yaml', 'w') as f:
            yaml.safe_dump(report, f, sort_keys=False)
    print(f"[gp-res] ctx decay check: near {near:.3f}; worst far(4sd) "
          f"{worst[1]:.4f} on axis {worst[0]}", flush=True)
    if near < 0.25:
        raise SystemExit(
            f'ctx_decay_check FAILED: median max k_ctx/out on ID val '
            f'windows = {near:.3f} < 0.25 -- the inducing context set does '
            f'not cover the ID windows; every window would read as novel '
            f'and the OOD readout is meaningless')
    bad = [nm for nm, row in table.items()
           if row['far_4sd'] > 0.5 * near]
    if bad:
        raise SystemExit(
            f'ctx_decay_check FAILED: k_ctx does not decay along axes {bad} '
            f'(far(4sd) > 0.5*near) -- the kernel is blind to novelty in '
            f'those directions (inducing contexts drifted over them?); the '
            f'fit is not usable as an OOD detector')
    return report


SQRT_2LN2 = float(np.sqrt(2.0 * np.log(2.0)))          # 1.1774
# the decay gate far(4sd) <= 0.5*near with near ~ 0.5 bounds the frozen
# lengthscale above: exp(-16/(2 ls^2)) <= 0.25  =>  ls <= sqrt(8/ln 4)
CTX_LS_CEILING = float(np.sqrt(8.0 / np.log(4.0)))     # 2.402


def resolve_ctx_lengthscale(spec, d_val_nn_med):
    """--ctx-lengthscale-sd: a float, or 'auto' = set the FROZEN lengthscale
    from the DATA (cape postmortem 2026-08-17): ls = max(1, median ID-val
    nearest-train-window ctx distance / sqrt(2 ln 2)), so that with a
    train-row-covering inducing set the median max k_ctx on ID-val windows
    is ~0.5 at init -- 2x above the 0.25 coverage gate. Floor 1.0: never
    sharper than the training spread itself. NO ceiling clip here -- if the
    data demands ls > CTX_LS_CEILING (2.402), ctx_decay_check must FAIL the
    run, not comply: that is the 'no workable lengthscale' verdict."""
    if isinstance(spec, str) and spec.strip().lower() == 'auto':
        if d_val_nn_med is None or not np.isfinite(d_val_nn_med):
            raise SystemExit('ctx-lengthscale auto: no ID-val NN distance')
        return max(1.0, float(d_val_nn_med) / SQRT_2LN2)
    return float(spec)


def ctx_val_nn_dist(ctx, whiten=None):
    """Nearest-neighbour ctx distance, ID-val windows -> ID-train windows.
    Units: TRAIN-sigma per axis (hybrid), or WHITENED units when `whiten`
    is given (replaced GP -- the coordinates the kernel actually measures
    distance in). This is the coverage scale the frozen ctx lengthscale
    must absorb. POPULATION: ID members only (both operands come from this
    provider; _assert_id_only guards the member list). Region-resolved
    providers contribute their FLATTENED (window, region) rows -- the row
    population pixels actually read."""
    tr = ctx.rows_for_split('train')
    va = ctx.rows_for_split('val')
    tr = tr.reshape(-1, tr.shape[-1]).double()
    va = va.reshape(-1, va.shape[-1]).double()
    if tr.shape[0] == 0 or va.shape[0] == 0:
        raise SystemExit('ctx_val_nn_dist: empty train or val window set')
    if whiten is not None:
        tr, va = whiten(tr).double(), whiten(va).double()
    return torch.cdist(va, tr).min(dim=1).values


def assemble_stratified_centers(pix_blocks, ctx_rows, M, seed):
    """Window-stratified inducing centers (cape postmortem 2026-08-17).

    The plain k-means init sampled its candidate pixels from ~4 crops
    (take = kmeans_pixels//4 per crop), so the ENTIRE candidate pool carried
    at most 4 distinct context rows out of ~170 train windows -- the
    inducing context block was confined to their convex hull, ID-val
    windows sat median 1.89 sigma from it, and the cape coverage gate
    failed at 0.169 (= exp(-1.89^2/2)). Fix: allocate the M inducing
    points over the TRAIN WINDOWS, k-means only the PIXEL block within each
    window, and attach that window's EXACT standardized ctx row -- every
    train window's context is present verbatim, so ID-val coverage is
    governed by the real val->train ctx distance, not by a sampling
    accident.

    pix_blocks: per-window (n_i, n_pix) tensors; ctx_rows: (n_win, n_ctx).
    Returns (M, n_pix + n_ctx) float32.
    """
    n_win = len(pix_blocks)
    if n_win == 0:
        raise SystemExit('stratified init: no train windows')
    if ctx_rows.shape[0] != n_win:
        raise SystemExit(f'stratified init: {n_win} pixel blocks vs '
                         f'{ctx_rows.shape[0]} ctx rows')
    if M < n_win:
        raise SystemExit(
            f'--n-inducing {M} < {n_win} train windows: every train window '
            f'must contribute its context row; raise --n-inducing')
    alloc = [M // n_win] * n_win
    for i in range(M % n_win):
        alloc[i] += 1
    deficit = 0
    for i, pb in enumerate(pix_blocks):
        if pb.shape[0] < 1:
            raise SystemExit(f'stratified init: window {i} has no pixels')
        if alloc[i] > pb.shape[0]:
            deficit += alloc[i] - pb.shape[0]
            alloc[i] = pb.shape[0]
    while deficit > 0:
        moved = False
        for i, pb in enumerate(pix_blocks):
            if deficit == 0:
                break
            if alloc[i] < pb.shape[0]:
                alloc[i] += 1
                deficit -= 1
                moved = True
        if not moved:
            raise SystemExit('stratified init: not enough sampled pixels to '
                             'fill the inducing set')
    out = []
    for i, pb in enumerate(pix_blocks):
        k = alloc[i]
        pb = pb.float()
        cen = (_kmeans(pb, k, iters=25, seed=seed + i)
               if k < pb.shape[0] else pb[:k])
        row = torch.as_tensor(np.asarray(ctx_rows[i]), dtype=torch.float32)
        out.append(torch.cat(
            [cen, row.unsqueeze(0).expand(cen.shape[0], -1).clone()], dim=1))
    Z = torch.cat(out)
    if Z.shape[0] != M:
        raise SystemExit(f'stratified init produced {Z.shape[0]} != {M}')
    return Z


def _full_frame_batch(r, run_key, fi):
    """One-frame full-domain batch dict -- the one builder every
    full-frame consumer path shares (stratified init, noise-table fit)."""
    fi = int(fi)
    x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
        r.full_frame(fi)
    b = {'x': x[None], 'y': y[None], 'mask': m[None],
         'zeta': zeta[None], 'zeta_dot': zeta_dot[None],
         'run': torch.tensor([int(run_key)]), 'frame': torch.tensor([fi])}
    for key, pl in (('lap', lap_pl), ('psi', psi_pl),
                    ('reg', reg_pl), ('sigc', sigc_pl)):
        if pl is not None:
            b[key] = pl[None]
    return b


@torch.no_grad()
def stratified_window_blocks(cnn, runs, ctx, px_per_win, device, seed):
    """Per-TRAIN-window pixel samples for the stratified inducing init AND
    (replaced mode) the pix-scaler population: one full-frame CNN forward
    per train window (its middle frame), px_per_win masked pixels each.
    Population: m_train valid pixels of the window's middle frame; ctx
    row = the window's own STANDARDIZED row. Returns (pix_blocks -- the
    UNPROJECTED pixel part of the hybrid z per window -- and the stacked
    standardized ctx rows)."""
    wins = ctx.train_windows()
    rng = np.random.default_rng(seed)
    pix_blocks, ctx_rows = [], []
    for row_idx, ri, frames in wins:
        fi = int(frames[len(frames) // 2])
        b = _full_frame_batch(runs[ri], ri, fi)
        z, _, _ = gp_inputs_and_residual(cnn, b, device, ctx)
        n_pix_d = z.shape[1] - ctx.n_ctx
        # the ctx block of z is keyed by (run, frame); the row is indexed by
        # window -- the two paths through the map must agree exactly
        if not torch.allclose(z[0, n_pix_d:].detach().cpu().float(),
                              ctx.rows[row_idx], atol=1e-5):
            raise SystemExit(f'window {row_idx} (run {ri}, frame {fi}): '
                             f'ctx row via (run,frame) lookup != row via '
                             f'window index -- join map broken')
        take = min(z.shape[0], int(px_per_win))
        sel = torch.from_numpy(rng.choice(z.shape[0], size=take,
                                          replace=False))
        pix_blocks.append(z[sel, :n_pix_d].detach().cpu())
        ctx_rows.append(ctx.rows[row_idx].numpy())
    return pix_blocks, np.stack(ctx_rows)


@torch.no_grad()
def stratified_ctx_inducing(cnn, runs, ctx, M, px_per_win, device, seed):
    """Hybrid-GP stratified inducing init (unchanged behaviour): full pixel
    block + exact standardized ctx row per train window."""
    pix_blocks, ctx_rows = stratified_window_blocks(cnn, runs, ctx,
                                                    px_per_win, device, seed)
    return assemble_stratified_centers(pix_blocks, ctx_rows, M, seed)


@torch.no_grad()
def stratified_window_region_blocks(cnn, runs, ctx, px_per_cell, device,
                                    seed):
    """Per-(TRAIN-window, REGION) pixel samples for the region-stratified
    inducing init AND the pix-scaler population (region GP).

    STRATIFICATION DECISION (2026-08-17): per (window, region), not per
    window. The ctx block now has n_train_windows x N_REGIONS distinct
    rows and a pixel's kernel distance to the inducing set is governed by
    its OWN (window, region) row; per-window-only stratification would
    leave 2 of 3 region rows absent from the inducing set and those
    pixels' ID coverage governed by a sampling accident -- exactly the
    cape coverage failure the window stratification was built to close.

    One full-frame CNN forward per train window (middle frame);
    px_per_cell masked pixels sampled per region. Each cell's raw pixel
    triple [pred_std, sdf/D, xi] is returned with the cell's EXACT
    standardized region row; the two paths through the (window, region)
    map -- per-pixel selection inside z vs direct table indexing -- are
    cross-checked per cell (L008). Blocks are window-major, region-minor.
    Returns (pix_blocks [n_win*N_REGIONS], ctx_rows
    (n_win*N_REGIONS, C))."""
    wins = ctx.train_windows()
    rng = np.random.default_rng(seed)
    F = int(cnn.cnn.out_dim)
    xi_col, reg_col = F + GP_EXTRA, F + GP_EXTRA + 1
    ctx0 = F + GP_EXTRA + 2
    pix_blocks, ctx_rows = [], []
    for row_idx, ri, frames in wins:
        fi = int(frames[len(frames) // 2])
        b = _full_frame_batch(runs[ri], ri, fi)
        z, _, _ = gp_inputs_and_residual(cnn, b, device, ctx)
        z = z.detach().cpu()
        if z.shape[1] != ctx0 + ctx.n_ctx:
            raise SystemExit(f'region blocks: z width {z.shape[1]} != '
                             f'{ctx0} + {ctx.n_ctx}')
        for k in range(ctx.n_regions):
            zk = z[z[:, reg_col] == float(k)]
            if zk.shape[0] == 0:
                raise SystemExit(
                    f'window {row_idx} (run {ri}, frame {fi}): region {k} '
                    f'has no valid pixels -- its inducing cell cannot be '
                    f'built')
            # cross-check (L008): the per-pixel selected row inside z must
            # equal the provider's table row for (window row_idx, region k)
            if not torch.allclose(zk[0, ctx0:].float(),
                                  ctx.rows[row_idx, k], atol=1e-5):
                raise SystemExit(
                    f'window {row_idx} region {k}: ctx row via per-pixel '
                    f'selection != row via (window, region) table index '
                    f'-- join map broken')
            take = min(zk.shape[0], int(px_per_cell))
            sel = torch.from_numpy(rng.choice(zk.shape[0], size=take,
                                              replace=False))
            pix_blocks.append(zk[sel][:, [F, F + 3, xi_col]])
            ctx_rows.append(ctx.rows[row_idx, k].numpy())
    return pix_blocks, np.stack(ctx_rows)


@torch.no_grad()
def fit_region_noise_table(cnn, runs, ctx, conf, device, n_bins,
                           min_px=100):
    """CHANGE 2 fit: sigma_n^2(r, b) = Var of the residual
    r = y/sigma_loc - y_hat_CNN over the TRAINING pixels of bin B_{r,b}
    (region r, xi-bin b; uniform edges on [0, 1] -- the sigma_loc binning).

    POPULATION (L001): every valid pixel of EVERY training-split frame
    (ctx.train_windows() covers the train split exactly); residuals from
    gp_inputs_and_residual, the training pipeline's own residual path
    (L004 -- same frozen CNN, same sigma_loc). Fitted ONCE, OUTSIDE the
    ELBO, before any GP training. Empty/thin bins (n < min_px) are filled
    from the nearest populated bin of the SAME region (recorded); a fully
    empty region is a hard error. f64 accumulation."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    R = int(getattr(ctx, 'n_regions', N_REGIONS))
    s1 = np.zeros((R, n_bins), np.float64)
    s2 = np.zeros((R, n_bins), np.float64)
    cnt = np.zeros((R, n_bins), np.int64)
    n_frames = 0
    for row_idx, ri, frames in ctx.train_windows():
        r = runs[ri]
        for fi in frames:
            b = _full_frame_batch(r, ri, fi)
            if 'reg' not in b or 'sigc' not in b:
                raise SystemExit(f'{r.name}: no reg/sigc planes -- the '
                                 f'noise table needs the sigma_loc region '
                                 f'partition')
            # ctx-free call: the residual path is IDENTICAL with or
            # without the context block (L004); skipping the join makes
            # the fit pass cheap
            _, res, _ = gp_inputs_and_residual(cnn, b, device, None)
            m = b['mask']
            reg_m = b['reg'][m].numpy()
            bi = np.clip(np.searchsorted(edges, b['sigc'][m].numpy(),
                                         side='right') - 1, 0, n_bins - 1)
            flat = reg_m * n_bins + bi
            rv = res.double().cpu().numpy()
            cnt += np.bincount(flat, minlength=R * n_bins) \
                .reshape(R, n_bins)
            s1 += np.bincount(flat, weights=rv,
                              minlength=R * n_bins).reshape(R, n_bins)
            s2 += np.bincount(flat, weights=rv * rv,
                              minlength=R * n_bins).reshape(R, n_bins)
            n_frames += 1
    var = np.full((R, n_bins), np.nan)
    ok = cnt >= int(min_px)
    with np.errstate(invalid='ignore', divide='ignore'):
        mu = s1 / np.maximum(cnt, 1)
        var = np.where(ok, s2 / np.maximum(cnt, 1) - mu * mu, np.nan)
    var = np.where(var <= 0, np.nan, var)
    filled = []
    centers = 0.5 * (edges[:-1] + edges[1:])
    for k in range(R):
        good = np.flatnonzero(np.isfinite(var[k]))
        if good.size == 0:
            raise SystemExit(f'noise table: region {k} has NO populated '
                             f'bin (min_px={min_px}) -- table not fittable')
        for j in np.flatnonzero(~np.isfinite(var[k])):
            src = good[np.argmin(np.abs(centers[good] - centers[j]))]
            var[k, j] = var[k, src]
            filled.append({'region': int(k), 'bin': int(j),
                           'filled_from_bin': int(src),
                           'n_px': int(cnt[k, j])})
    dc = conf['data']
    meta = {'fit_window': {
                't_train_lo': _f(dc.get('t_train_lo')),
                't_train_hi': _f(dc.get('t_train_hi')),
                'per_run_windows': dc.get('per_run_windows'),
                'n_frames': int(n_frames),
                'members': [r.name for r in runs],
                'note': 'shared by all (region, bin) cells -- the table '
                        'is fitted on ONE training time-window'},
            'population': ('all valid pixels of every TRAINING-split '
                           'frame; residual y/sigma_loc - y_hat_CNN from '
                           'the frozen CNN via gp_inputs_and_residual '
                           '(the training residual path, L004)'),
            'min_px': int(min_px),
            'filled_bins': filled,
            'estimator': 'population Var per (region, xi-bin), f64'}
    return RegionNoiseTable(var, cnt, edges, meta)


@torch.no_grad()
def sigma_calibration_table(gp, lik, cnn, ds, device, bc, chunk, ctx, rep,
                            ntab):
    """CALIBRATION VERIFICATION (the L006 check as verification, not
    rescue): mean(z^2) per (region, xi-bin) on the HELD-OUT val split,
    z = (r - mu) / sqrt(v_GP + sigma_n^2(phi)). If the frozen noise table
    is right these are ~1 PER BIN, not just globally. Bin assignment = the
    table's own FIT binning (edges), aggregation stated in the output."""
    R, nb = ntab.n_regions, ntab.n_bins
    sz2 = np.zeros((R, nb), np.float64)
    cnt = np.zeros((R, nb), np.int64)
    gp.eval()
    for b in batches(ds, bc):
        z, r, _ = gp_inputs_and_residual(cnn, b, device, ctx, rep)
        if r.numel() == 0:
            continue
        sn2 = ntab.noise_for_batch(b).to(device)
        m = b['mask']
        reg_m = b['reg'][m].numpy()
        bi = ntab.bin_index(b['sigc'][m]).numpy()
        z2 = torch.empty(z.shape[0], dtype=torch.float64, device=device)
        for i0 in range(0, z.shape[0], chunk):
            post = gp(z[i0:i0 + chunk])
            var = post.variance.double() + sn2[i0:i0 + chunk]
            z2[i0:i0 + chunk] = (r[i0:i0 + chunk].double()
                                 - post.mean.double()) ** 2 / var
        z2 = z2.cpu().numpy()
        flat = reg_m * nb + bi
        sz2 += np.bincount(flat, weights=z2,
                           minlength=R * nb).reshape(R, nb)
        cnt += np.bincount(flat, minlength=R * nb).reshape(R, nb)
    mean_z2 = np.where(cnt > 0, sz2 / np.maximum(cnt, 1), np.nan)
    finite = mean_z2[np.isfinite(mean_z2)]
    return {'mean_z2': [[(float(v) if np.isfinite(v) else None)
                         for v in row] for row in mean_z2],
            'n_px': [[int(v) for v in row] for row in cnt],
            'global_mean_z2': (float(sz2.sum() / max(cnt.sum(), 1))),
            'worst_bin_dev': (float(np.max(np.abs(finite - 1.0)))
                              if finite.size else None),
            'population': ('held-out ID val split, m_train mask; '
                           'z^2 = (r - mu)^2 / (v_GP + sigma_n^2(phi)); '
                           'per-(region, xi-bin) MEAN, bins by the noise '
                           'table\'s own fit edges; target ~1 per bin')}


def load_gp_from_ckpt(ck, device):
    """Rebuild the GP head a train_gp_residual checkpoint recorded --
    production ResidualSVGP, HybridResidualSVGP or ReplacedInputSVGP --
    from its own metadata. Consumers (calibrate_sigma, stage0_vgp_ood,
    eval_residual_gp, vgp_window_auroc, ...) use THIS, never a hard-coded
    class (L004/L011). Returns (gp, lik, ctx_meta); ctx_meta is None for a
    production checkpoint, else the dict a ContextProvider.for_member
    needs. Replaced checkpoints additionally need the input projector:
    rep = replaced_projector(ctx_meta, cnn.cnn.out_dim), passed to every
    gp_inputs_and_residual call. Region checkpoints additionally carry the
    frozen heteroscedastic table: ntab = region_noise_table(ck); their
    likelihood is a FixedNoiseGaussianLikelihood whose per-point noise the
    consumer MUST supply (apply_likelihood)."""
    M = int(ck['n_inducing'])
    gp_dim = int(ck['gp']['variational_strategy.inducing_points'].shape[-1])
    ctx_meta = ck.get('ctx')
    space = None if ctx_meta is None else ctx_meta.get('input_space')
    if space in ('replaced', 'region'):
        gp = ReplacedInputSVGP(
            torch.zeros(M, gp_dim), n_ctx=int(ctx_meta['n_ctx']),
            pix_names=tuple(str(s) for s in
                            ctx_meta.get('pix_names', REP_PIX_NAMES)))
    elif ctx_meta is not None:
        gp = HybridResidualSVGP(torch.zeros(M, gp_dim),
                                n_ctx=int(ctx_meta['n_ctx']))
    else:
        gp = ResidualSVGP(torch.zeros(M, gp_dim))
    gp = gp.to(device)
    gp.load_state_dict(ck['gp'])
    if space in ('replaced', 'region'):
        # requires_grad flags are NOT state_dict content: re-apply the
        # frozen-metric contract so a consumer that (wrongly) optimizes a
        # loaded GP cannot silently move the kernel
        gp.covar_module.base_kernel.raw_lengthscale.requires_grad_(False)
        gp.covar_module.raw_outputscale.requires_grad_(False)
    if ck.get('noise_table') is not None:
        # heteroscedastic region checkpoint: per-point noise supplied at
        # every call (the placeholder buffer is never used for inference)
        lik = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
            noise=torch.ones(1), learn_additional_noise=False).to(device)
    else:
        lik = gpytorch.likelihoods.GaussianLikelihood().to(device)
    lik.load_state_dict(ck['lik'])
    gp.eval()
    lik.eval()
    return gp, lik, ctx_meta


def batches(ds, batch_crops):
    idx = np.arange(len(ds))
    for i0 in range(0, len(idx), batch_crops):
        sel = idx[i0:i0 + batch_crops]
        items = [ds[int(i)] for i in sel]
        keys = [k for k in ('x', 'y', 'mask', 'zeta', 'zeta_dot', 'lap', 'psi',
                            'reg', 'sigc') if k in items[0]]
        b = {k: torch.stack([it[k] for it in items]) for k in keys}
        # (run, frame) identity rides with every batch: it is the JOIN KEY
        # for the hybrid context block (ignored by the production path)
        b['run'] = torch.tensor([int(it['run']) for it in items])
        b['frame'] = torch.tensor([int(it['frame']) for it in items])
        yield b


@torch.no_grad()
def gp_inputs_and_residual(cnn, b, device, ctx=None, rep=None):
    """One frozen-CNN forward per batch -> (z (P, gp_dim), r (P,)). The head
    output is derived from the SAME feature tensor (no second CNN pass).
    ctx = ContextProvider (hybrid path): appends each pixel's OWN window's
    standardized context row (constant across the window's pixels by design;
    join is by (run, frame) key and hard-fails on a miss). ctx=None is the
    production path, bit-identical to before the hybrid existed.
    ctx = RegionContextProvider (region path): appends [xi (sigc), reg id,
    own-region context row] -- lookup returns the window's (N_REGIONS, C)
    row table and each pixel selects ITS OWN region's row by the dataset's
    reg plane, the sigma_loc table read (sig_rms[reg, .], L004); never a
    concatenation of all three rows.
    rep = ReplacedProjector / RegionProjector (requires ctx): projects the
    full z down to [pixel axes | whitened ctx] AFTER masking -- so the
    pixel quantities and the residual r come from the identical code path
    in every mode (L004); only the returned z differs."""
    x, y = b['x'].to(device), b['y'].to(device)
    mask, zeta = b['mask'].to(device), b['zeta'].to(device)
    zd = b['zeta_dot'].to(device) if cnn.use_zeta_dot else None
    lp = b['lap'].to(device) if cnn.use_lap_input else None
    ps = b['psi'].to(device) if getattr(cnn, 'use_psi_input', False) else None
    rg = (b['reg'].to(device)
          if (getattr(cnn, 'use_region_input', False)
              or getattr(cnn, 'use_region_sigma', False)) else None)
    sc = (b['sigc'].to(device)
          if getattr(cnn, 'use_region_sigma', False) else None)
    f = cnn.cnn(cnn.features_in(x, lp, ps, rg), cnn._cond(zeta, zd))  # (B,F,H,W)
    pred_std = cnn.head(f).squeeze(1)                # (B,H,W)
    fh = f.permute(0, 2, 3, 1)                       # (B,H,W,16)
    B, H, W, _ = fh.shape
    zcol = zeta.reshape(-1, 1, 1, 1).expand(B, H, W, 1)
    zdn = (zd / cnn.zdot_sd if cnn.use_zeta_dot
           else torch.zeros_like(zeta)).reshape(-1, 1, 1, 1).expand(B, H, W, 1)
    s = (x[:, 3] * cnn.sdf_clip_D).unsqueeze(-1)     # (B,H,W,1) sdf/D clipped
    blocks = [fh, pred_std.unsqueeze(-1), zcol, zdn, s]
    if ctx is not None:
        if 'run' not in b or 'frame' not in b:
            raise SystemExit('hybrid-ctx GP: batch carries no (run, frame) '
                             'identity, the window-context join cannot be '
                             'performed -- refusing a ctx-free forward')
        c = ctx.lookup(b['run'], b['frame']).to(device)
        if c.shape[0] != B:
            raise SystemExit(f'ctx join returned {c.shape[0]} rows for a '
                             f'batch of {B}')
        if getattr(ctx, 'region_resolved', False):
            # REGION-RESOLVED block: c is (B, N_REGIONS, C); each pixel
            # reads ITS OWN region's row via the dataset's reg plane --
            # the sigma_loc table read (sig_rms[reg, .]) applied to the
            # context table (L004). xi (sigc) and the reg id ride as
            # per-pixel columns for the projector / frozen noise table.
            if 'reg' not in b or 'sigc' not in b:
                raise SystemExit('region-resolved GP: batch carries no '
                                 'reg/sigc planes -- the CNN conf must '
                                 'carry the sigma_loc region partition')
            if c.dim() != 3 or c.shape[1] != ctx.n_regions:
                raise SystemExit(f'region ctx lookup returned '
                                 f'{tuple(c.shape)}, expected '
                                 f'(B, {ctx.n_regions}, C)')
            rgc = rg if rg is not None else b['reg'].to(device)
            scc = sc if sc is not None else b['sigc'].to(device)
            cpx = c[torch.arange(B, device=device)[:, None, None],
                    rgc.long()]                          # (B, H, W, C)
            blocks.append(scc.to(x.dtype).unsqueeze(-1))         # xi
            blocks.append(rgc.to(x.dtype).unsqueeze(-1))         # reg id
            blocks.append(cpx.to(x.dtype))
        else:
            blocks.append(c.view(B, 1, 1, -1).expand(B, H, W, c.shape[-1]))
    z = torch.cat(blocks, dim=-1)
    r = y / cnn.sigma_loc(x, rg, sc) - pred_std
    zm = z[mask]
    if rep is not None:
        if ctx is None:
            raise SystemExit('replaced projection needs the ctx block in z '
                             '-- pass the ContextProvider alongside rep')
        zm = rep(zm)
    return zm, r[mask], pred_std[mask]


def load_frozen_cnn(ckpt_path, device):
    """Load a PiffCNN checkpoint, freeze it, eval mode. Returns (cnn, ck)."""
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cnn = PiffCNN(ck['conf']).to(device)
    cnn.load_state_dict(ck['model'])
    cnn.eval()
    for p in cnn.parameters():
        p.requires_grad_(False)
    return cnn, ck


@torch.no_grad()
def pooled_inputs_and_residual(cnns, b, device, ctx=None, rep=None):
    """Residuals pooled over SEVERAL CNN checkpoints along one training
    trajectory (H1 test, Sanaa 2026-08-16): does a GP that has seen what a
    *wrong* CNN's residual looks like acquire the novelty signal that the
    frozen-final fit lacks (UQ_PLAN_OOD_2026-08-10 R2/R8)?

    SINGLE-FACTOR BY CONSTRUCTION. The GP input `z` is always the REFERENCE
    checkpoint's (cnns[0]) — features, pred_std axis and all. Only the target
    `r` varies across the pool. That is deliberate and is what makes the run
    discriminating:

      * H1 says the deficiency is in the TARGETS (only converged residuals
        ever seen). Pooling changes exactly the targets.
      * H2 says the deficiency is the POSITION of OOD inputs in the frozen
        encoder's feature space. That geometry is held fixed here, so if the
        result moves, H2 cannot be the explanation.

    Taking each pooled checkpoint's own features instead would put the
    inducing set in several mutually incommensurable coordinate frames (the
    encoder changes with the epoch), while `stage0_vgp_ood.py` evaluates the
    saved GP in the reference frame alone — an error, not an option.

    sigma_loc is frozen recorded-constant state, so pooled checkpoints from
    one run share it and r_k = y/sigma_loc - pred_std_k differ only through
    the CNN mean, which is the intent.
    """
    z, r, _ = gp_inputs_and_residual(cnns[0], b, device, ctx, rep)
    if len(cnns) == 1:
        return z, r
    zs, rs = [z], [r]
    for c in cnns[1:]:
        _, rk, _ = gp_inputs_and_residual(c, b, device, ctx, rep)
        if rk.shape != r.shape:
            raise SystemExit(f'pooled ckpt residual shape {tuple(rk.shape)} '
                             f'!= reference {tuple(r.shape)}: the pool must '
                             f'share the mask population')
        zs.append(z)
        rs.append(rk)
    return torch.cat(zs), torch.cat(rs)


@torch.no_grad()
def evaluate(gp, lik, cnn, ds, device, bc, chunk, ctx=None, rep=None,
             ntab=None):
    """ntab (region GP): the FROZEN heteroscedastic table -- predictive
    variance = v_GP + sigma_n^2(phi_i) per point; z-scores per point."""
    gp.eval(); lik.eval()
    nll_s, n = 0.0, 0
    sse_std = 0.0
    cov68 = cov95 = 0
    sig_s = 0.0
    vgp_s = 0.0
    sn2_s = 0.0
    for b in batches(ds, bc):
        z, r, _ = gp_inputs_and_residual(cnn, b, device, ctx, rep)
        if r.numel() == 0:
            continue
        sn2_all = (ntab.noise_for_batch(b).to(device)
                   if ntab is not None else None)
        for i0 in range(0, z.shape[0], chunk):
            zz, rr = z[i0:i0 + chunk], r[i0:i0 + chunk]
            post = gp(zz)
            if ntab is None:
                pred = lik(post)
                mu, var = pred.mean, pred.variance
            else:
                sn2c = sn2_all[i0:i0 + chunk].to(post.mean.dtype)
                mu, var = post.mean, post.variance + sn2c
                sn2_s += float(sn2c.sum())
            # v_GP alone (likelihood NOT applied) -- the epistemic part, so the
            # noise share is visible per epoch instead of only post hoc.
            vgp_s += float(post.variance.sum())
            nll_s += float((0.5 * (torch.log(2 * np.pi * var)
                                   + (rr - mu) ** 2 / var)).sum())
            sse_std += float(((rr - mu) ** 2).double().sum())
            zsc = (rr - mu).abs() / var.sqrt()
            cov68 += int((zsc <= 1.0).sum()); cov95 += int((zsc <= 2.0).sum())
            sig_s += float(var.sqrt().sum())
            n += int(rr.numel())
    # assembled standardized val loss = mean (r - mu)^2  (mean-part metric)
    out = {'nll': nll_s / max(n, 1), 'val_loss': sse_std / max(n, 1),
           'cov68': cov68 / max(n, 1), 'cov95': cov95 / max(n, 1),
           'mean_sigma_std': sig_s / max(n, 1), 'n': n,
           'mean_vgp': vgp_s / max(n, 1)}
    if ntab is not None:
        out['mean_sn2'] = sn2_s / max(n, 1)
    # noise share of the PREDICTIVE VARIANCE at the mean v_GP -- the Stage 1
    # acceptance quantity (UQ_PLAN_OOD_2026-08-10 §3: below ~50%). Filled by
    # the caller, which owns the likelihood.
    return out


@torch.no_grad()
def replaced_full_coverage(gp, cnn, ds, device, bc, ctx, rep,
                           n_max=50000):
    """MEASURED full-kernel (both groups) coverage of ID-val pixels against
    the FITTED inducing set: per sampled val pixel, max over inducing of
    k(z, Z)/outputscale. Reported (not gated -- the coverage/decay GATES
    act on the per-window ctx factor, see ctx_decay_check.statistic); this
    is the number that says how much of `near` survives the per-pixel
    factor. Aggregation stated: statistic is per-PIXEL, summarized by
    median and p05 over the sampled ID-val pixel population."""
    ls = gp.covar_module.base_kernel.lengthscale.detach() \
        .cpu().double().reshape(-1)
    Z = gp.variational_strategy.inducing_points.detach().cpu().double()
    ks, n = [], 0
    for b in batches(ds, bc):
        z, _, _ = gp_inputs_and_residual(cnn, b, device, ctx, rep)
        if z.numel() == 0:
            continue
        zz = z.detach().cpu().double()
        d2 = torch.cdist(zz / ls, Z / ls) ** 2
        ks.append(torch.exp(-0.5 * d2).max(dim=1).values)
        n += zz.shape[0]
        if n >= n_max:
            break
    if not ks:
        raise SystemExit('replaced_full_coverage: no val pixels')
    k = torch.cat(ks)[:n_max]
    return {'full_kernel_kmax_med': float(k.median()),
            'full_kernel_kmax_p05': float(k.quantile(0.05)),
            'n_px': int(k.numel()),
            'population': ('sampled ID-val pixels (crop sampler, m_train '
                           'mask), full two-group kernel vs fitted '
                           'inducing set; per-pixel max over inducing, '
                           'median/p05 over pixels')}


def main():
    ap = argparse.ArgumentParser(description="residual-GP head on a frozen CNN")
    ap.add_argument('--cnn-ckpt', required=True,
                    help='plateaued PiffCNN checkpoint (frozen)')
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1.0e-3)
    ap.add_argument('--n-inducing', default='512',
                    help='int, or "auto" (--gp-input replaced only) = 2 per '
                         'train window. Rationale for 2/window: the ctx '
                         'block has exactly n_train_windows distinct rows, '
                         'so extra points add diversity only along the two '
                         'per-pixel axes; 1/window gives a window\'s own '
                         'inducing set no within-window resolution in '
                         '(pred_std, sdf), 2/window is the minimum that '
                         'carries a within-window gradient; 512 was sized '
                         'for the 36-dim pixel space.')
    ap.add_argument('--kmeans-pixels', type=int, default=10000)
    ap.add_argument('--init-noise-frac', type=float, default=0.1)
    # ---- STAGE 1 (UQ_PLAN_OOD_2026-08-10 §3): constrain the noise ---------- #
    # The ELBO parks 91-98% of the predictive variance in the homoscedastic
    # noise because the frozen mean gives it no other lever. Fixing the noise
    # closes that channel, so the kernel is obliged to carry local structure
    # and v_GP acquires the dynamic range an OOD readout needs.
    ap.add_argument('--noise-fix', type=float, default=None,
                    help='FIX the homoscedastic noise at this absolute value '
                         'and freeze raw_noise (excluded from the optimizer). '
                         'Mutually exclusive with --noise-fix-frac.')
    ap.add_argument('--noise-fix-frac', type=float, default=None,
                    help='FIX the noise at frac * Var(r) estimated on the '
                         'HELD-OUT val split BEFORE training — i.e. outside '
                         'the ELBO, which never sees val data. Reported with '
                         'its own sample size.')
    ap.add_argument('--noise-est-pixels', type=int, default=200000,
                    help='pixels sampled from val for the held-out Var(r) '
                         'estimate behind --noise-fix-frac')
    # ---- H1 TEST (Sanaa 2026-08-16): pool residuals over the trajectory ---- #
    ap.add_argument('--pool-cnn-ckpts', nargs='+', default=None,
                    metavar='CKPT',
                    help='ADDITIONAL CNN checkpoints from the same training '
                         'trajectory whose residuals are pooled into the ELBO '
                         'alongside --cnn-ckpt. Everything else is unchanged: '
                         'same members, same temporal split, same population, '
                         'same inducing count, same RBF-ARD kernel. The GP '
                         'INPUT stays the reference checkpoint\'s feature '
                         'vector for every pooled target (see '
                         'pooled_inputs_and_residual) so the fit is a '
                         'single-factor test of the targets, not of the '
                         'encoder geometry. ELBO num_data is scaled by the '
                         'pool size; val/selection stay on the reference '
                         'residual so val NLL remains comparable with the '
                         'production fit.')
    # ---- input space selection -------------------------------------------- #
    ap.add_argument('--gp-input', default='auto',
                    choices=['auto', 'production', 'hybrid', 'replaced',
                             'region'],
                    help='"replaced" (Sanaa 2026-08-17) = the GP input IS '
                         '[y_hat_CNN, sdf/D | 14 gate flow summaries]; the '
                         '32 encoder features and zeta/zeta_dot are DROPPED '
                         '(see module docstring). "region" (approved '
                         'next-gen, 2026-08-17) SUPERSEDES it: window '
                         'summaries per sigma_loc REGION (each pixel reads '
                         'its own region\'s row), xi joins the pixel group, '
                         'and the noise is a FROZEN heteroscedastic '
                         '(region, xi-bin) table. Needs --ctx-window-frames '
                         '> 0. "auto" keeps the pre-existing semantics: '
                         'hybrid iff --ctx-window-frames > 0.')
    ap.add_argument('--pix-lengthscale-sd', default='auto',
                    help='(replaced/region only) FROZEN lengthscale of the '
                         'per-pixel group [pred_std, sdf/D(, xi)], in '
                         'TRAIN-pixel standard deviations. "auto" = set '
                         'from the ID val-pixel -> train-pixel NN distance '
                         '(median / sqrt(2 ln 2), floor 1.0 = one '
                         'train-sigma). ID data only; never fitted.')
    ap.add_argument('--noise-table-min-px', type=int, default=100,
                    help='(region only) minimum training pixels for a '
                         '(region, xi-bin) noise cell; thinner cells are '
                         'filled from the nearest populated bin of the '
                         'same region (recorded in the checkpoint).')
    # ---- HYBRID context block (Sanaa mandate 2026-08-16) ------------------ #
    ap.add_argument('--ctx-window-frames', type=int, default=0,
                    help='> 0 enables the HYBRID GP: appends the OOD gate\'s '
                         'per-window flow summaries (ctx_features.py, gate '
                         'chunking with this window length -- use the gate\'s '
                         'own 4) to the GP input under an additive kernel '
                         'whose context lengthscale/outputscale are FROZEN. '
                         '0 (default) = the production single-block path, '
                         'bit-identical.')
    ap.add_argument('--ctx-lengthscale-sd', default='1.0',
                    help='FROZEN context RBF lengthscale, in TRAIN-window '
                         'standard deviations per axis (the rows are '
                         'standardized, so 1.0 = one sigma of the training '
                         'spread). "auto" = set from the measured ID-val '
                         'nearest-train-window ctx distance (median / '
                         'sqrt(2 ln 2), floor 1.0) -- data-derived, then '
                         'frozen; the decay gate still bounds it above at '
                         '2.402 by FAILING the run. Never fitted.')
    ap.add_argument('--ctx-outputscale-frac', type=float, default=1.0,
                    help='FROZEN context outputscale = this fraction of the '
                         'sampled residual variance Var(r). Sets the novelty '
                         'variance an off-manifold window earns: at 1.0 an '
                         'OOD window\'s epistemic sigma approaches the full '
                         'residual scale ("the correction is as uncertain as '
                         'the whole residual").')
    ap.add_argument('--gp-chunk', type=int, default=65536)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--holdout-run', default=None, metavar='NAME',
                    help='member basename removed from the GP head\'s data '
                         'ENTIRELY (train AND val). This is deliberately NOT '
                         'the conf lomo_holdout path: split_frames makes the '
                         'lomo member the whole VAL split (verified: '
                         'dataset_piff.split_frames lines ~646-651), so '
                         '"lowest val NLL" would SELECT the checkpoint on the '
                         'held-out member and bias the pre-registered stage-0 '
                         'OOD reading toward null. Full exclusion keeps '
                         'selection on in-distribution val only. The frozen '
                         'CNN may still have trained on the member -- the '
                         'holdout is OOD for the GP HEAD only; state that in '
                         'every downstream report.')
    args = ap.parse_args()

    # ---- input-space mode ------------------------------------------------- #
    mode = args.gp_input
    if mode == 'auto':
        mode = 'hybrid' if args.ctx_window_frames > 0 else 'production'
    if mode in ('hybrid', 'replaced', 'region') \
            and args.ctx_window_frames <= 0:
        raise SystemExit(f'--gp-input {mode} needs --ctx-window-frames > 0 '
                         f'(the gate\'s own window length, 4)')
    if mode == 'production' and args.ctx_window_frames > 0:
        raise SystemExit('--gp-input production contradicts '
                         '--ctx-window-frames > 0')
    if mode in ('replaced', 'region') and args.pool_cnn_ckpts:
        raise SystemExit(f'--gp-input {mode} with --pool-cnn-ckpts changes '
                         f'two factors at once; run them separately')
    if mode == 'region' and (args.noise_fix is not None
                             or args.noise_fix_frac is not None):
        raise SystemExit('--gp-input region: the FROZEN heteroscedastic '
                         'table IS the noise contract; --noise-fix* is '
                         'contradictory')
    if str(args.n_inducing).strip().lower() == 'auto' \
            and mode not in ('replaced', 'region'):
        raise SystemExit('--n-inducing auto is defined only for '
                         '--gp-input replaced/region (2 per stratification '
                         'cell)')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    wck = torch.load(args.cnn_ckpt, map_location='cpu', weights_only=False)
    conf = wck['conf']
    if args.holdout_run:
        names = [Path(p).name for p in conf['data']['runs']]
        if args.holdout_run not in names:
            raise SystemExit(f"--holdout-run {args.holdout_run!r} not in the "
                             f"CNN conf run list {names}")
        if len(names) < 2:
            raise SystemExit('--holdout-run would leave zero members')
        conf['data']['runs'] = [p for p in conf['data']['runs']
                                if Path(p).name != args.holdout_run]
        print(f"[gp-res] HOLDOUT: {args.holdout_run} excluded from GP train "
              f"AND val; remaining members: "
              f"{[Path(p).name for p in conf['data']['runs']]}", flush=True)
    cnn = PiffCNN(conf).to(args.device)
    cnn.load_state_dict(wck['model'])
    cnn.eval()
    for p in cnn.parameters():
        p.requires_grad_(False)

    # ---- pooled-trajectory checkpoints (H1 test) -------------------------- #
    cnns = [cnn]
    pool_info = None
    if args.pool_cnn_ckpts:
        if args.noise_fix is not None or args.noise_fix_frac is not None:
            raise SystemExit('--pool-cnn-ckpts with a fixed-noise contract '
                             'confounds two changes at once: the noise '
                             'estimate would be taken on the reference '
                             'residual while the ELBO sees the pooled one. '
                             'Run the pooled fit with the free-noise contract '
                             'that the production fit used.')
        ref_dc = conf['data']
        pool_info = [{'ckpt': str(args.cnn_ckpt),
                      'epoch': int(wck.get('epoch', -1)), 'role': 'reference'}]
        for p_ck in args.pool_cnn_ckpts:
            c_k, ck_k = load_frozen_cnn(p_ck, args.device)
            dc_k = ck_k['conf']['data']
            # A pooled residual is only meaningful if the pixel population and
            # the target definition are the SAME object (L001/L002); a mismatch
            # here would silently pool two different quantities.
            for key in ('variant', 'scale', 'runs', 't_train_lo', 't_train_hi',
                        't_val_lo', 't_val_hi'):
                if str(dc_k.get(key)) != str(ref_dc.get(key)):
                    raise SystemExit(
                        f"--pool-cnn-ckpts {p_ck}: data['{key}'] = "
                        f"{dc_k.get(key)!r} != reference {ref_dc.get(key)!r}; "
                        f"the pool must share members, split and convention")
            if int(c_k.cnn.out_dim) != int(cnn.cnn.out_dim):
                raise SystemExit(
                    f"--pool-cnn-ckpts {p_ck}: out_dim {c_k.cnn.out_dim} != "
                    f"reference {cnn.cnn.out_dim}")
            cnns.append(c_k)
            pool_info.append({'ckpt': str(p_ck),
                              'epoch': int(ck_k.get('epoch', -1)),
                              'role': 'pooled'})
        eps = [d['epoch'] for d in pool_info]
        if len(set(eps)) != len(eps):
            raise SystemExit(f'pooled epochs {eps} contain duplicates: a pool '
                             f'of one state repeated is not a trajectory')
        print(f"[gp-res] POOLED trajectory fit: {len(cnns)} CNN states, "
              f"epochs {eps}; GP inputs from the reference state only; "
              f"ELBO num_data scaled x{len(cnns)}", flush=True)

    runs = build_runs(conf)

    # ---- hybrid context block --------------------------------------------- #
    ctx = None
    if args.ctx_window_frames > 0:
        if args.pool_cnn_ckpts:
            raise SystemExit('--ctx-window-frames with --pool-cnn-ckpts '
                             'changes two factors at once (targets AND '
                             'inputs); run them separately')
        Provider = (RegionContextProvider if mode == 'region'
                    else ContextProvider)
        ctx = Provider.for_training(runs, conf, args.ctx_window_frames)
        cd = ctx.describe()
        print(f"[gp-res] {'REGION-RESOLVED' if mode == 'region' else 'HYBRID'}"
              f" ctx block: {cd['n_ctx']} axes "
              f"{cd['names_kept']}"
              + (f"; DROPPED zero-variance {cd['names_dropped']}"
                 if cd['names_dropped'] else '')
              + f"; windows train {cd['n_windows_train']} / val "
              f"{cd['n_windows_val']} (window_frames="
              f"{args.ctx_window_frames}); short tail windows "
              f"{cd['n_short_windows'] or 'none'}", flush=True)

    train_ds = PiffCropDataset(runs, 'train', conf, args.seed)
    val_ds = PiffCropDataset(runs, 'val', conf, args.seed)
    N = count_masked_pixels(runs, 'train', conf)
    # Pooling multiplies the number of (input, target) pairs the ELBO sees;
    # num_data must follow or the KL term is over-weighted by the pool size.
    N *= len(cnns)
    outdir = Path(args.outdir or (HERE / conf['train']['outdir'])) / args.run_name
    outdir.mkdir(parents=True, exist_ok=True)
    info = describe(runs, conf, args.seed)
    F_dim = int(cnn.cnn.out_dim)
    full_dim = (F_dim + GP_EXTRA
                + (ctx.n_ctx if ctx is not None else 0)
                + getattr(ctx, 'extra_pixel_cols', 0))   # region: xi, reg
    # gp_dim for the REPLACED/REGION space is fixed after the whitener is
    # fitted (n_pix + retained rank); until then full_dim is the layout
    # every gp_inputs_and_residual call without rep produces.
    gp_dim = full_dim
    # ---- resolve the inducing count --------------------------------------- #
    n_win_tr = len(ctx.train_windows()) if ctx is not None else 0
    # region GP: the stratification unit is the (window, REGION) cell --
    # per-window-only stratification would leave 2 of 3 region rows absent
    # from the inducing set (the cape coverage failure mode)
    n_cells_tr = n_win_tr * (ctx.n_regions if mode == 'region' else 1) \
        if ctx is not None else 0
    if str(args.n_inducing).strip().lower() == 'auto':
        M = 2 * n_cells_tr
        unit = ('(train window, region) cell' if mode == 'region'
                else 'train window')
        print(f"[gp-res] --n-inducing auto -> {M} (2 per {unit} x "
              f"{n_cells_tr}; the ctx block has exactly {n_cells_tr} "
              f"distinct rows, so extra points only add diversity along "
              f"the per-pixel axes; 2/cell is the minimum that carries a "
              f"within-cell gradient in the pixel group)", flush=True)
    else:
        M = int(args.n_inducing)
    info.update({'cnn_ckpt': str(args.cnn_ckpt),
                 'cnn_ckpt_epoch': int(wck.get('epoch', -1)),
                 'gp_dim': gp_dim, 'n_inducing': M,
                 'n_inducing_spec': str(args.n_inducing),
                 'ELBO_num_data': N, 'lr': args.lr, 'epochs': args.epochs,
                 'holdout_run': args.holdout_run,
                 'pooled_cnn_ckpts': pool_info,
                 'gp_kind': {'replaced': 'replaced_ctx',
                             'region': 'region_ctx',
                             'hybrid': 'hybrid_ctx',
                             'production': 'production'}[mode],
                 'gp_input_mode': mode,
                 'ctx_block': ctx.describe() if ctx is not None else None})

    # ---- k-means inducing init + residual stats (sampled, f64) ------------ #
    rng = np.random.default_rng(args.seed)
    feats, resids, have = [], [], 0
    for i in rng.permutation(len(train_ds)):
        z, r = pooled_inputs_and_residual(cnns, batches_one(train_ds, int(i)),
                                          args.device, ctx)
        n_ref = z.shape[0] // len(cnns)      # z is the reference block, tiled
        if r.numel() == 0:
            continue
        take = min(n_ref, max(1, args.kmeans_pixels // 4))
        sel = torch.from_numpy(rng.choice(n_ref, size=take, replace=False))
        # inducing points: reference block only (the tiled copies are the same
        # points and would just consume the k-means budget). Residual stats:
        # the POOLED residual, which is what the ELBO's likelihood scale is.
        feats.append(z[sel].cpu())
        resids.append(torch.cat([r[j * n_ref:(j + 1) * n_ref][sel]
                                 for j in range(len(cnns))]).double().cpu())
        have += take
        if have >= args.kmeans_pixels:
            break
    pts = torch.cat(feats)[:args.kmeans_pixels].to(torch.float32)
    rs = torch.cat(resids)
    r_mean, r_var = float(rs.mean()), float(rs.var())
    if pts.shape[0] < M and mode not in ('replaced', 'region'):
        raise ValueError(f"only {pts.shape[0]} pixels for k-means")
    if int(pts.shape[-1]) != full_dim:
        raise SystemExit(f'GP input dim {pts.shape[-1]} != expected '
                         f'{full_dim} (F={F_dim} + {GP_EXTRA} + '
                         f'extra {getattr(ctx, "extra_pixel_cols", 0)} + '
                         f'ctx {ctx.n_ctx if ctx is not None else 0})')

    def _resolve_group_ls(spec, d_nn, label, unit, n_tr):
        """Shared resolution for a FROZEN group lengthscale from ID NN
        distances (quantiles printed + recorded; ceiling warning applies
        to the ctx group whose decay gate encodes it)."""
        qd = np.percentile(np.asarray(d_nn), [25, 50, 75, 95])
        print(f"[gp-res] {label} NN dist ({unit}): p25 {qd[0]:.2f} med "
              f"{qd[1]:.2f} p75 {qd[2]:.2f} p95 {qd[3]:.2f}  "
              f"(n {len(np.asarray(d_nn))}, train pool {n_tr})", flush=True)
        ls = resolve_ctx_lengthscale(spec, float(qd[1]))
        return ls, qd

    ctx_frozen = None
    rep = None
    pix_scaler = None
    whitener = None
    ntab = None
    if mode in ('replaced', 'region'):
        # ---- REPLACED / REGION-RESOLVED input space (Sanaa 2026-08-17) -- #
        _assert_id_only(ctx, conf)
        pix_names = REGION_PIX_NAMES if mode == 'region' else REP_PIX_NAMES
        # one stratified pass over the stratification cells: pix-scaler
        # population AND the inducing pool
        if mode == 'region':
            blocks_raw, ctx_rows_std = stratified_window_region_blocks(
                cnn, runs, ctx,
                max(8, args.kmeans_pixels // max(n_cells_tr, 1)),
                args.device, args.seed)
            raw_pix = torch.cat(blocks_raw).double().numpy()
        else:
            blocks_full, ctx_rows_std = stratified_window_blocks(
                cnn, runs, ctx,
                max(8, args.kmeans_pixels // max(n_win_tr, 1)),
                args.device, args.seed)
            blocks_raw = [blk[:, [F_dim, F_dim + 3]] for blk in blocks_full]
            raw_pix = torch.cat(blocks_raw).double().numpy()
        pix_scaler = fit_pix_scaler(raw_pix, names=pix_names)
        # whitener: ID TRAIN rows only (hard ID-only constraint); region =
        # the FLATTENED (window, region) row population pixels read
        wh_rows = (ctx.rows_flat_for_split('train') if mode == 'region'
                   else ctx.rows_for_split('train'))
        whitener = fit_ctx_whitener(wh_rows.double().numpy())
        Projector = RegionProjector if mode == 'region' else ReplacedProjector
        rep = Projector(F_dim, ctx.n_ctx,
                        pix_scaler['mu'], pix_scaler['sd'],
                        whitener['mean'], whitener['W'])
        gp_dim = rep.n_dim
        info['gp_dim'] = gp_dim
        print(f"[gp-res] {mode.upper()} input space: {gp_dim} dims = "
              f"{list(pix_names)} + whitened "
              f"{'(window, region)' if mode == 'region' else 'window'} "
              f"block (rank {rep.n_ctx} of {ctx.n_ctx} std axes; "
              f"cond kept {whitener['cond_kept']:.3e}, eff rank "
              f"{whitener['eff_rank']:.2f}, dropped "
              f"{whitener['n_dropped']} eigen-direction(s) below "
              f"{whitener['tol_rel']:g}*lam_max); DROPPED from the GP: "
              f"{F_dim} encoder features, zeta, zeta_dot", flush=True)
        if whitener['n_dropped'] > 0:
            print(f"[gp-res] WARNING: {whitener['n_dropped']} ID-degenerate "
                  f"eigen-direction(s) TRUNCATED from the window block "
                  f"(cond full {whitener['cond_full']:.3e}) -- distance "
                  f"along them is not measurable in ID units", flush=True)
        # inducing centers: standardized pixel block + WHITENED exact rows,
        # one stratum per cell (window; or (window, region) for the region
        # GP -- see stratified_window_region_blocks for the justification)
        std_blocks = [rep.standardize_pix(blk.double()).float()
                      for blk in blocks_raw]
        ctx_rows_w = rep.whiten_ctx(
            torch.from_numpy(ctx_rows_std).double()).numpy()
        centers = assemble_stratified_centers(std_blocks, ctx_rows_w, M,
                                              args.seed)
        if int(centers.shape[-1]) != gp_dim:
            raise SystemExit(f'{mode} centers dim {centers.shape[-1]} '
                             f'!= {gp_dim}')
        # ---- FROZEN group lengthscales, ID data only -------------------- #
        ctx_unit = ('(window, region) rows' if mode == 'region'
                    else 'windows')
        d_nn_ctx = ctx_val_nn_dist(ctx, whiten=rep.whiten_ctx).numpy()
        ls_ctx, qd_ctx = _resolve_group_ls(
            args.ctx_lengthscale_sd, d_nn_ctx,
            f'ctx (ID-val -> ID-train {ctx_unit})', 'WHITENED units',
            n_cells_tr)
        if ls_ctx > CTX_LS_CEILING:
            print(f"[gp-res] WARNING: resolved ctx lengthscale "
                  f"{ls_ctx:.3f} exceeds the decay-gate ceiling "
                  f"{CTX_LS_CEILING:.3f}; ctx_decay_check WILL fail -- "
                  f"coverage and 4-sigma decay are irreconcilable on this "
                  f"data", flush=True)
        # pix group: ID val-pixel -> train-pixel NN distance (standardized)
        rng_p = np.random.default_rng(args.seed + 2)
        vp, hv = [], 0
        for i in rng_p.permutation(len(val_ds)):
            zv, _, _ = gp_inputs_and_residual(
                cnn, batches_one(val_ds, int(i)), args.device, ctx)
            if zv.numel() == 0:
                continue
            take = min(zv.shape[0], 5000)
            sel = torch.from_numpy(rng_p.choice(zv.shape[0], size=take,
                                                replace=False))
            vp.append(rep.standardize_pix(
                zv[sel][:, rep.pix_cols].double()).cpu())
            hv += take
            if hv >= 20000:
                break
        if not vp:
            raise SystemExit('no ID-val pixels for the pix lengthscale')
        val_pix = torch.cat(vp)[:20000].double()
        tr_pix = torch.from_numpy(raw_pix).double()
        tr_pix = rep.standardize_pix(tr_pix)[:20000].double()
        d_nn_pix = torch.cdist(val_pix, tr_pix).min(dim=1).values.numpy()
        ls_pix, qd_pix = _resolve_group_ls(
            args.pix_lengthscale_sd, d_nn_pix,
            'pix (ID-val px -> ID-train px, standardized)',
            'train-sigma', int(tr_pix.shape[0]))
        gp = ReplacedInputSVGP(centers.to(args.device), n_ctx=rep.n_ctx,
                               pix_names=pix_names).to(args.device)
        ctx_frozen = {'lengthscale_sd': float(ls_ctx),
                      'lengthscale_pix': float(ls_pix),
                      'outputscale': max(float(args.ctx_outputscale_frac)
                                         * r_var, 1.0e-6)}
        freeze_replaced_kernel(gp, ctx_frozen['lengthscale_pix'],
                               ctx_frozen['lengthscale_sd'],
                               ctx_frozen['outputscale'])
        info['ctx_val_nn_dist_sigma'] = {
            'p25': float(qd_ctx[0]), 'med': float(qd_ctx[1]),
            'p75': float(qd_ctx[2]), 'p95': float(qd_ctx[3]),
            'n_val_windows': int(len(d_nn_ctx)),
            'n_train_windows': int(n_cells_tr),
            'population': f'WHITENED ctx rows (ID-train covariance), val '
                          f'{ctx_unit} vs nearest train row'}
        info['pix_val_nn_dist_sigma'] = {
            'p25': float(qd_pix[0]), 'med': float(qd_pix[1]),
            'p75': float(qd_pix[2]), 'p95': float(qd_pix[3]),
            'n_val_px': int(val_pix.shape[0]),
            'n_train_px': int(tr_pix.shape[0]),
            'population': f'standardized {list(pix_names)}, ID-val pixels '
                          f'vs nearest sampled ID-train pixel'}
        info[mode] = {
            'axes': list(pix_names)
            + [f'w{j}' for j in range(rep.n_ctx)],
            'pix_scaler': {'mu': [float(v) for v in pix_scaler['mu']],
                           'sd': [float(v) for v in pix_scaler['sd']],
                           'population': pix_scaler['population']},
            'ctx_whiten': {
                'cond_full': whitener['cond_full'],
                'cond_kept': whitener['cond_kept'],
                'eff_rank': whitener['eff_rank'],
                'rank_kept': whitener['rank_kept'],
                'n_dropped': whitener['n_dropped'],
                'tol_rel': whitener['tol_rel'],
                'eigvals_desc': [float(v)
                                 for v in whitener['eigvals_desc']],
                'population': whitener['population']},
            'id_only_resolution': 'both group lengthscales resolved from '
                                  'ID members only (_assert_id_only)',
            'n_inducing_rationale': (
                '2 per (train window, region) cell (auto) -- coverage must '
                'span the row population pixels read' if mode == 'region'
                else '2 per train window (auto) -- see --n-inducing help')}
        print(f"[gp-res] {mode} kernel FROZEN: ls_ctx "
              f"{ctx_frozen['lengthscale_sd']:.4f} (whitened; spec "
              f"{args.ctx_lengthscale_sd!r}), ls_pix "
              f"{ctx_frozen['lengthscale_pix']:.4f} (train-sigma; spec "
              f"{args.pix_lengthscale_sd!r}), outputscale "
              f"{ctx_frozen['outputscale']:.4e} "
              f"(= {args.ctx_outputscale_frac:g} x Var(r) {r_var:.4e}); "
              f"inducing = cell-stratified ({n_cells_tr} cells, "
              f"exact whitened ctx rows, M={M})", flush=True)
        if mode == 'region':
            # ---- CHANGE 2: fit + freeze the heteroscedastic table ------- #
            nb = int((conf.get('model', {}) or {}).get('sigma_loc_bins', 24))
            print(f"[gp-res] fitting the FROZEN noise table "
                  f"sigma_n^2(region, xi-bin) ({ctx.n_regions} x {nb}) on "
                  f"the FULL training split ...", flush=True)
            ntab = fit_region_noise_table(cnn, runs, ctx, conf, args.device,
                                          nb, min_px=args.noise_table_min_px)
            st = ntab.stats()
            info['noise_table'] = {
                'shape': [ctx.n_regions, nb], 'min': st['min'],
                'max': st['max'], 'ratio_max_min': st['ratio_max_min'],
                'n_filled_bins': len(ntab.meta['filled_bins']),
                'fit_window': ntab.meta['fit_window'],
                'population': ntab.meta['population'],
                'weight_note': st['weight_note']}
            print(f"[gp-res] noise table FROZEN: min {st['min']:.4e} max "
                  f"{st['max']:.4e} ratio {st['ratio_max_min']:.1f} "
                  f"(= the 1/sigma_n^2 downweighting the heavy-tail bins "
                  f"receive in the ELBO data term); "
                  f"{len(ntab.meta['filled_bins'])} thin bin(s) filled from "
                  f"neighbours; fit on {ntab.meta['fit_window']['n_frames']} "
                  f"train frames", flush=True)
    elif ctx is not None:
        # ---- window-stratified inducing init (cape postmortem 2026-08-17):
        # every train window contributes its EXACT ctx row; the plain
        # k-means candidate pool carried <= 4 distinct ctx rows (docstring
        # of assemble_stratified_centers) and failed the cape coverage gate
        centers = stratified_ctx_inducing(
            cnn, runs, ctx, M,
            max(8, args.kmeans_pixels // max(n_win_tr, 1)),
            args.device, args.seed)
        if int(centers.shape[-1]) != gp_dim:
            raise SystemExit(f'stratified centers dim {centers.shape[-1]} '
                             f'!= {gp_dim}')
        # ---- data-derived FROZEN lengthscale ('auto') ------------------- #
        d_nn = ctx_val_nn_dist(ctx)
        qd = np.percentile(d_nn.numpy(), [25, 50, 75, 95])
        print(f"[gp-res] ctx NN dist ID-val -> ID-train windows (sigma): "
              f"p25 {qd[0]:.2f} med {qd[1]:.2f} p75 {qd[2]:.2f} "
              f"p95 {qd[3]:.2f}  (n_val {d_nn.numel()}, n_train {n_win_tr})",
              flush=True)
        ls_resolved = resolve_ctx_lengthscale(args.ctx_lengthscale_sd,
                                              float(qd[1]))
        if ls_resolved > CTX_LS_CEILING:
            print(f"[gp-res] WARNING: resolved ctx lengthscale "
                  f"{ls_resolved:.3f} exceeds the decay-gate ceiling "
                  f"{CTX_LS_CEILING:.3f}; ctx_decay_check WILL fail -- "
                  f"coverage and 4-sigma decay are irreconcilable on this "
                  f"data (run ctx_distance_probe.py for the full verdict)",
                  flush=True)
        gp = HybridResidualSVGP(centers.to(args.device),
                                n_ctx=ctx.n_ctx).to(args.device)
        # FROZEN context hypers: lengthscale in train-std units; outputscale
        # = frac * sampled Var(r) (an init-time constant like the pixel
        # outputscale init, never revisited by the optimizer)
        ctx_frozen = {'lengthscale_sd': float(ls_resolved),
                      'outputscale': max(float(args.ctx_outputscale_frac)
                                         * r_var, 1.0e-6)}
        freeze_ctx_kernel(gp, ctx_frozen['lengthscale_sd'],
                          ctx_frozen['outputscale'])
        info['ctx_val_nn_dist_sigma'] = {
            'p25': float(qd[0]), 'med': float(qd[1]), 'p75': float(qd[2]),
            'p95': float(qd[3]), 'n_val_windows': int(d_nn.numel()),
            'n_train_windows': int(n_win_tr),
            'population': 'standardized ctx rows, val windows vs nearest '
                          'train window (train scaler)'}
        print(f"[gp-res] ctx kernel FROZEN: lengthscale "
              f"{ctx_frozen['lengthscale_sd']:.4f} train-std "
              f"(spec {args.ctx_lengthscale_sd!r}), outputscale "
              f"{ctx_frozen['outputscale']:.4e} "
              f"(= {args.ctx_outputscale_frac:g} x Var(r) {r_var:.4e}); "
              f"inducing = window-stratified ({n_win_tr} train windows, "
              f"exact ctx rows)", flush=True)
    else:
        centers = _kmeans(pts, M, iters=50, seed=args.seed)
        gp = ResidualSVGP(centers.to(args.device)).to(args.device)
    if mode == 'region':
        # heteroscedastic FROZEN table: per-point noise supplied at every
        # likelihood call; the constructor tensor is an inert placeholder
        # (never used -- apply_likelihood refuses a call without noise).
        # learn_additional_noise=False => the likelihood has ZERO trainable
        # parameters: the ELBO cannot touch the noise, by construction.
        lik = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
            noise=torch.ones(1), learn_additional_noise=False
        ).to(args.device)
        if len(list(lik.parameters())) != 0:
            raise SystemExit('region likelihood has trainable parameters '
                             '-- the noise-buyout channel is open')
    else:
        lik = gpytorch.likelihoods.GaussianLikelihood().to(args.device)
    nf = args.init_noise_frac
    gp.mean_module.constant.data.fill_(r_mean)
    if mode not in ('replaced', 'region'):
        # replaced/region mode: the outputscale is part of the FROZEN
        # metric and was already set by freeze_replaced_kernel -- never
        # overwrite it
        pixel_kernel(gp).outputscale = (1.0 - nf) * r_var
    # G4 LOW-MEDIUM 2026-07-22: GaussianLikelihood noise_constraint floor is
    # 1e-4; a very low CNN plateau (r_var <= 1e-3 at nf=0.1) would NaN the
    # raw_noise inverse-transform and burn the submission. Floor it.
    if mode != 'region':
        lik.noise = max(nf * r_var, 2.0e-4)
    info['residual_stats'] = {'mean': r_mean, 'var': r_var,
                              'n_sample': int(rs.numel())}

    # ---- STAGE 1: fix + freeze the homoscedastic noise -------------------- #
    # Rationale and acceptance: UQ_PLAN_OOD_2026-08-10 §3 Stage 1.
    if args.noise_fix is not None and args.noise_fix_frac is not None:
        raise SystemExit('--noise-fix and --noise-fix-frac are mutually '
                         'exclusive: pick one noise contract')
    noise_fixed = None
    if args.noise_fix_frac is not None:
        # HELD-OUT estimate, deliberately outside the ELBO: the ELBO is
        # computed on `train` only, so Var(r) on `val` is produced by an
        # independent population (L008 — the two operands of the constraint do
        # not trace to the same data). Sampled at the CURRENT (frozen-mean,
        # untrained-GP) state, which is the state whose residual we are
        # calling aleatoric.
        rng_v = np.random.default_rng(args.seed + 1)
        vres, hv = [], 0
        for i in rng_v.permutation(len(val_ds)):
            _, rv, _ = gp_inputs_and_residual(cnn, batches_one(val_ds, int(i)),
                                              args.device, ctx, rep)
            if rv.numel() == 0:
                continue
            take = min(rv.shape[0], max(1, args.noise_est_pixels // 4))
            sel = torch.from_numpy(rng_v.choice(rv.shape[0], size=take,
                                                replace=False))
            vres.append(rv[sel].double().cpu())
            hv += take
            if hv >= args.noise_est_pixels:
                break
        if not vres:
            raise SystemExit('no held-out val pixels for the noise estimate')
        rv_all = torch.cat(vres)[:args.noise_est_pixels]
        r_var_ho = float(rv_all.var())
        if not np.isfinite(r_var_ho) or r_var_ho <= 0:      # L016
            raise SystemExit(f'held-out Var(r) = {r_var_ho} is unusable')
        noise_fixed = max(args.noise_fix_frac * r_var_ho, 2.0e-4)
        info['noise_heldout_est'] = {
            'val_r_var': r_var_ho, 'n_sample': int(rv_all.numel()),
            'frac': args.noise_fix_frac, 'noise_fixed': noise_fixed,
            'population': 'val split, m_train mask, GP untrained (mu=const)'}
        print(f"[gp-res] HELD-OUT val Var(r) = {r_var_ho:.4e} on "
              f"{rv_all.numel()} px (train-sampled Var(r) = {r_var:.4e}); "
              f"noise FIXED at {args.noise_fix_frac} x it = {noise_fixed:.4e}",
              flush=True)
    elif args.noise_fix is not None:
        noise_fixed = float(args.noise_fix)
    if noise_fixed is not None:
        lik.noise = noise_fixed
        lik.raw_noise.requires_grad_(False)
        info['noise_contract'] = {'mode': 'FIXED', 'value': noise_fixed}
        print(f"[gp-res] NOISE FIXED at {noise_fixed:.6e} and frozen "
              f"(raw_noise.requires_grad=False); kernel must carry the rest",
              flush=True)
    elif mode == 'region':
        info['noise_contract'] = {
            'mode': 'FROZEN heteroscedastic table sigma_n^2(region, xi-bin)',
            'shape': list(info['noise_table']['shape']),
            'min': info['noise_table']['min'],
            'max': info['noise_table']['max'],
            'ratio_max_min': info['noise_table']['ratio_max_min'],
            'note': 'fitted OUTSIDE the ELBO from training-split residuals; '
                    'likelihood has zero trainable parameters; '
                    'assert_frozen per epoch'}
    else:
        info['noise_contract'] = {'mode': 'free (ELBO-fitted)',
                                  'init': float(lik.noise)}
    info['ctx_frozen'] = ctx_frozen
    print('[gp-res]', json.dumps(info, indent=2))
    print(f"[gp-res] residual sample: mean {r_mean:+.4e} var {r_var:.4e} "
          f"(CNN val_loss at ckpt = the residual's expected var scale)")
    with open(outdir / 'run_info.yaml', 'w') as f:
        yaml.safe_dump(info, f, sort_keys=False)

    mll = gpytorch.mlls.VariationalELBO(lik, gp, num_data=N)
    # Frozen params are filtered OUT of the optimizer rather than relying on
    # grad-is-None being skipped: an explicit exclusion is checkable, and the
    # count is printed so a silently-unfrozen noise cannot pass as fixed.
    trainable = [p for p in (list(gp.parameters()) + list(lik.parameters()))
                 if p.requires_grad]
    n_frozen = (len(list(gp.parameters())) + len(list(lik.parameters()))
                - len(trainable))
    # explicit frozen-tensor accounting: raw_noise (if fixed) + the two ctx
    # kernel tensors (if hybrid) -- anything else frozen/unfrozen is a bug
    n_frozen_expect = ((1 if noise_fixed is not None else 0)
                       + (2 if ctx is not None else 0))
    if n_frozen != n_frozen_expect:
        raise SystemExit(f'{n_frozen} params are frozen (expected '
                         f'{n_frozen_expect}: '
                         f'{"raw_noise " if noise_fixed is not None else ""}'
                         f'{"ctx raw_lengthscale+raw_outputscale" if ctx is not None else ""})')
    print(f"[gp-res] optimizer: {len(trainable)} trainable tensors, "
          f"{n_frozen} frozen", flush=True)
    opt = torch.optim.Adam(trainable, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5)

    bc = int(conf['data']['batch_crops'])
    hist = {k: [] for k in ('train_elbo', 'val_nll', 'val_loss', 'cov68',
                            'cov95', 'mean_sigma_std', 'zeta_ls', 'lr',
                            'noise_share', 'outputscale', 'mean_vgp')}
    best_nll = np.inf
    best_ep = -1
    nan_streak = 0
    zeta_dim = F_dim + 1     # z layout: [f0..f(F-1), pred_std, zeta, zdot,
    #                          sdf(, ctx...)] -- ctx sits AFTER the extras

    # ctx checkpoint metadata: everything a consumer needs to rebuild the
    # context block for new members (stage0_vgp_ood / calibrate_sigma /
    # eval_residual_gp via ContextProvider.for_member)
    ctx_ckpt = None
    if ctx is not None:
        ctx_ckpt = {'n_ctx': (rep.n_ctx if rep is not None else ctx.n_ctx),
                    'window_frames': int(args.ctx_window_frames),
                    'names_all': ctx.axis_names_all(),
                    'names_kept': ctx.describe()['names_kept'],
                    'scaler_mu': np.asarray(ctx.scaler['mu']),
                    'scaler_sd': np.asarray(ctx.scaler['sd']),
                    'scaler_kept': np.asarray(ctx.scaler['kept']),
                    'lengthscale_sd': ctx_frozen['lengthscale_sd'],
                    'lengthscale_spec': str(args.ctx_lengthscale_sd),
                    'outputscale': ctx_frozen['outputscale'],
                    'outputscale_frac': float(args.ctx_outputscale_frac),
                    'val_nn_dist_sigma': info['ctx_val_nn_dist_sigma'],
                    'inducing_init': 'window-stratified (exact ctx rows)',
                    'population': ctx.describe()['population']}
        if mode in ('replaced', 'region'):
            ctx_ckpt.update({
                'input_space': mode,
                'F_dim': F_dim,
                'n_pix': len(pix_names),
                'n_ctx_std': ctx.n_ctx,
                'pix_names': list(pix_names),
                'pix_scaler': {'mu': np.asarray(pix_scaler['mu']),
                               'sd': np.asarray(pix_scaler['sd']),
                               'population': pix_scaler['population']},
                'ctx_whiten': {'mean': np.asarray(whitener['mean']),
                               'W': np.asarray(whitener['W']),
                               'eigvals_desc':
                                   np.asarray(whitener['eigvals_desc']),
                               'cond_full': whitener['cond_full'],
                               'cond_kept': whitener['cond_kept'],
                               'eff_rank': whitener['eff_rank'],
                               'rank_kept': whitener['rank_kept'],
                               'n_dropped': whitener['n_dropped'],
                               'tol_rel': whitener['tol_rel'],
                               'population': whitener['population']},
                'lengthscale_pix': ctx_frozen['lengthscale_pix'],
                'lengthscale_pix_spec': str(args.pix_lengthscale_sd),
                'pix_val_nn_dist_sigma': info['pix_val_nn_dist_sigma'],
                'inducing_init': (
                    '(window, region)-stratified (exact WHITENED region '
                    'rows; standardized pixel triple)' if mode == 'region'
                    else 'window-stratified (exact WHITENED ctx rows; '
                         'standardized pixel pair)')})
        if mode == 'region':
            ctx_ckpt['n_regions'] = int(ctx.n_regions)
        # fail-fast structural read at INIT (this checks val-vs-train
        # context coverage before any GPU-hour is spent)
        ctx_decay_check(gp, ctx, ctx_frozen['lengthscale_sd'],
                        ctx_frozen['outputscale'],
                        whiten=(rep.whiten_ctx if rep is not None
                                else None))

    for ep in range(args.epochs):
        t0 = time.time()
        train_ds.set_epoch(ep)
        gp.train(); lik.train()
        elbos = []
        for b in batches(train_ds, bc):
            z, r = pooled_inputs_and_residual(cnns, b, args.device, ctx, rep)
            if r.numel() == 0:
                continue
            opt.zero_grad(set_to_none=True)
            if ntab is not None:
                # heteroscedastic data term: every point weighted by
                # 1/sigma_n^2(phi_i) through the FixedNoise likelihood
                sn2 = ntab.noise_for_batch(b).to(
                    device=args.device, dtype=r.dtype)
                loss = -mll(gp(z), r, noise=sn2)
            else:
                loss = -mll(gp(z), r)
            loss.backward()
            opt.step()
            elbos.append(-float(loss))
        sched.step()
        if ctx is not None:
            # VERIFY the frozen contract every epoch (never trust the freeze)
            # and that the kernel still decays along every context axis
            if mode in ('replaced', 'region'):
                assert_replaced_frozen(gp, ctx_frozen['lengthscale_pix'],
                                       ctx_frozen['lengthscale_sd'],
                                       ctx_frozen['outputscale'], f'ep {ep}')
            else:
                assert_ctx_frozen(gp, ctx_frozen['lengthscale_sd'],
                                  ctx_frozen['outputscale'], f'ep {ep}')
            if ntab is not None:
                # the noise table is fitted OUTSIDE the ELBO and must never
                # move under it -- byte-verified every epoch
                ntab.assert_frozen(f'ep {ep}')
            ctx_decay_check(gp, ctx, ctx_frozen['lengthscale_sd'],
                            ctx_frozen['outputscale'],
                            whiten=(rep.whiten_ctx if rep is not None
                                    else None))
        vm = evaluate(gp, lik, cnn, val_ds, args.device, bc, args.gp_chunk,
                      ctx, rep, ntab=ntab)
        # region mode: 'noise' = the MEAN per-point sigma_n^2 over val (the
        # table itself is frozen; min/max recorded in run_info)
        nz = (vm['mean_sn2'] if ntab is not None
              else float(lik.noise.detach().cpu().reshape(-1)[0]))
        vm['noise'] = nz
        vm['noise_share'] = nz / max(nz + vm['mean_vgp'], 1e-30)
        vm['outputscale'] = float(pixel_kernel(gp).outputscale.detach().cpu())
        tr = float(np.mean(elbos)) if elbos else float('nan')
        ls = pixel_kernel(gp).base_kernel.lengthscale.detach().cpu().reshape(-1)
        # monitor grammar: the zeta_ls slot carries the TRUE zeta ARD
        # lengthscale (production/hybrid). The replaced/region space has no
        # zeta axis; the slot carries the FROZEN ctx group lengthscale
        # (constant by construction -- any movement is the collapse
        # channel).
        zls = (float(ls[zeta_dim]) if mode not in ('replaced', 'region')
               else ctx_frozen['lengthscale_sd'])
        for k, v in (('train_elbo', tr), ('val_nll', vm['nll']),
                     ('val_loss', vm['val_loss']), ('cov68', vm['cov68']),
                     ('cov95', vm['cov95']),
                     ('mean_sigma_std', vm['mean_sigma_std']),
                     ('zeta_ls', zls), ('lr', opt.param_groups[0]['lr']),
                     ('noise_share', vm['noise_share']),
                     ('outputscale', vm['outputscale']),
                     ('mean_vgp', vm['mean_vgp'])):
            hist[k].append(v)
        print(f"[ep {ep:03d}] elbo {tr:+.4e}  val NLL {vm['nll']:.4e} "
              f"RMSE {np.sqrt(max(vm['val_loss'], 0.0)):.4e} "
              f"R2 {1.0 - vm['val_loss'] / max(r_var, 1e-30):.4f} "
              f"(vs train-sampled r_var) "
              f"sigma {vm['mean_sigma_std']:.3e}  zeta_ls {zls:.3f}  "
              f"cov68 {vm['cov68']:.3f} cov95 {vm['cov95']:.3f}  "
              f"nshare {vm['noise_share']:.3f} outsc {vm['outputscale']:.3e}  "
              f"({time.time() - t0:.0f}s)", flush=True)

        ep_bad = not (np.isfinite(tr) and np.isfinite(vm['nll']))
        if ep_bad and nan_streak >= 1:
            (outdir / 'NAN_ABORT.txt').write_text(
                f"epoch {ep}: elbo={tr} val_nll={vm['nll']}\n"
                f"STOP>CHECK>FIX>RESUBMIT before rerunning.\n")
            torch.save({'gp': gp.state_dict(), 'lik': lik.state_dict(),
                        'conf': conf, 'epoch': ep, 'nan_abort': True},
                       outdir / 'last_nan_abort.pt')
            print(f"[NAN-ABORT] two consecutive non-finite epochs (ep {ep}); "
                  f"exiting 9", flush=True)
            sys.exit(9)
        nan_streak = 1 if ep_bad else 0

        state = {'gp': gp.state_dict(), 'lik': lik.state_dict(),
                 'cnn': cnn.state_dict(), 'conf': conf,
                 'cnn_ckpt': str(args.cnn_ckpt), 'epoch': ep, 'val': vm,
                 'gp_dim': gp_dim, 'n_inducing': M,
                 'residual_stats': info['residual_stats'], 'seed': args.seed,
                 'holdout_run': args.holdout_run,
                 'pooled_cnn_ckpts': pool_info,
                 'gp_kind': info['gp_kind'],
                 'ctx': ctx_ckpt,
                 # region mode: the FROZEN heteroscedastic table with per-
                 # (region, bin) value + n_pixels + the fitting time-window
                 'noise_table': ntab.state() if ntab is not None else None}
        torch.save(state, outdir / 'last.pt')
        if vm['nll'] < best_nll:
            best_nll = vm['nll']
            best_ep = ep
            torch.save(state, outdir / 'best.pt')
        np.savez(outdir / 'metrics.npz', seed=args.seed,
                 **{k: np.array(v) for k, v in hist.items()})

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (k, ttl) in zip(axs.ravel(), [
            ('train_elbo', 'train ELBO/datum'), ('val_nll', 'val NLL'),
            ('val_loss', 'assembled val loss (std MSE)'),
            ('cov68', 'coverage @1sigma (target 0.68)'),
            ('mean_sigma_std', 'mean predictive sigma (std units)'),
            ('zeta_ls', 'zeta ARD lengthscale')]):
        ax.plot(hist[k]); ax.set_title(ttl); ax.set_xlabel('epoch'); ax.grid(alpha=0.3)
    fig.suptitle(f"{args.run_name}  best val NLL={best_nll:.4e}")
    fig.tight_layout()
    fig.savefig(outdir / 'curves.png', dpi=130)
    plt.close(fig)
    ard = pixel_kernel(gp).base_kernel.lengthscale.detach().cpu().reshape(-1)
    if mode in ('replaced', 'region'):
        final = {'best_val_nll': float(best_nll),
                 'kernel': {'form': f'two-group frozen RBF: standardized '
                                    f'{list(pix_names)} + whitened '
                                    f'{"(window, region)" if mode == "region" else "window"} '
                                    f'block (Mahalanobis, ID-train cov)',
                            'lengthscale_pix': ctx_frozen['lengthscale_pix'],
                            'lengthscale_ctx': ctx_frozen['lengthscale_sd'],
                            'outputscale': ctx_frozen['outputscale'],
                            'axes': list(pix_names)
                            + [f'w{j}' for j in range(rep.n_ctx)]}}
        if ntab is not None:
            final['noise_table'] = dict(info['noise_table'])
    else:
        final = {'best_val_nll': float(best_nll),
                 'ard_lengthscales': {
                     'features': [float(v) for v in ard[:F_dim]],
                     'pred_std': float(ard[F_dim]),
                     'zeta': float(ard[F_dim + 1]),
                     'zeta_dot': float(ard[F_dim + 2]),
                     'sdf_D': float(ard[F_dim + 3])}}
    # ---- full validation-NLL trajectory: it decided the last two rounds --- #
    # Both previous fits selected epoch 0/1 -- val NLL minimal at init and
    # degrading monotonically while the outputscale collapsed 15x-135x. If
    # that recurs on the REPLACED space it is a FINDING (the residual is not
    # predictable from [ctx, y_hat, sdf]), not a selection detail.
    nlls = hist['val_nll']
    traj = {'best_epoch': int(best_ep), 'last_epoch': int(args.epochs - 1),
            'val_nll_first': float(nlls[0]), 'val_nll_best': float(best_nll),
            'val_nll_last': float(nlls[-1]),
            'val_nll_all': [float(v) for v in nlls]}
    if best_ep <= 1 and nlls[-1] > nlls[0]:
        traj['verdict'] = (
            f'val NLL was minimal at initialization and degraded over '
            f'training. On the {mode} input space this is a finding about '
            f'the RESIDUAL -- it carries no structure predictable from '
            f'[window summaries, y_hat_CNN, sdf/D'
            f'{", xi" if mode == "region" else ""}] -- not a '
            f'checkpoint-selection detail.'
            if mode in ('replaced', 'region') else
            'val NLL was minimal at initialization and degraded over '
            'training (3rd occurrence of the epoch-0 selection pattern).')
        print(f"[gp-res] NLL-TRAJECTORY FINDING: {traj['verdict']}",
              flush=True)
    final['val_nll_trajectory'] = traj
    if ctx is not None:
        # final VERIFICATION of the frozen contract + persisted decay table
        if mode in ('replaced', 'region'):
            assert_replaced_frozen(gp, ctx_frozen['lengthscale_pix'],
                                   ctx_frozen['lengthscale_sd'],
                                   ctx_frozen['outputscale'], 'final')
            if ntab is not None:
                ntab.assert_frozen('final')
        else:
            assert_ctx_frozen(gp, ctx_frozen['lengthscale_sd'],
                              ctx_frozen['outputscale'], 'final')
        decay = ctx_decay_check(gp, ctx, ctx_frozen['lengthscale_sd'],
                                ctx_frozen['outputscale'], outdir=outdir,
                                whiten=(rep.whiten_ctx if rep is not None
                                        else None))
        final['ctx'] = {'frozen_verified': True,
                        'lengthscale_sd': ctx_frozen['lengthscale_sd'],
                        'outputscale': ctx_frozen['outputscale'],
                        'near_med_kctx_over_out':
                            decay['near_med_kctx_over_out'],
                        'names_kept': ctx.describe()['names_kept']}
        if mode in ('replaced', 'region'):
            # measured full-kernel ID-val coverage (per-pixel; reported,
            # not gated -- see replaced_full_coverage docstring)
            cov = replaced_full_coverage(gp, cnn, val_ds, args.device, bc,
                                         ctx, rep)
            final['ctx']['lengthscale_pix'] = ctx_frozen['lengthscale_pix']
            final['ctx']['full_coverage'] = cov
            print(f"[gp-res] full-kernel ID-val coverage: kmax/out med "
                  f"{cov['full_kernel_kmax_med']:.3f} p05 "
                  f"{cov['full_kernel_kmax_p05']:.3f} "
                  f"({cov['n_px']} px)", flush=True)
    if ntab is not None:
        # ---- built-in CALIBRATION VERIFICATION (val z^2 per bin) -------- #
        # at BOTH selected states: last (current) and best (reloaded)
        cal = {'last': sigma_calibration_table(
            gp, lik, cnn, val_ds, args.device, bc, args.gp_chunk, ctx, rep,
            ntab)}
        bck = torch.load(outdir / 'best.pt', map_location='cpu',
                         weights_only=False)
        gp_b, lik_b, _ = load_gp_from_ckpt(bck, args.device)
        cal['best'] = sigma_calibration_table(
            gp_b, lik_b, cnn, val_ds, args.device, bc, args.gp_chunk, ctx,
            rep, ntab)
        final['sigma_calibration_val'] = cal
        for tag in ('best', 'last'):
            print(f"[gp-res] sigma calibration ({tag}.pt): global mean z^2 "
                  f"{cal[tag]['global_mean_z2']:.3f}; worst per-(region, "
                  f"bin) |mean z^2 - 1| = {cal[tag]['worst_bin_dev']}",
                  flush=True)
    with open(outdir / 'final.yaml', 'w') as f:
        yaml.safe_dump(final, f, sort_keys=False)
    if mode in ('replaced', 'region'):
        print(f"[gp-res] done; best val NLL {best_nll:.4e} at epoch "
              f"{best_ep} (last {nlls[-1]:.4e}); FROZEN metric verified: "
              f"ls_pix {ctx_frozen['lengthscale_pix']:.3f} ls_ctx "
              f"{ctx_frozen['lengthscale_sd']:.3f} outputscale "
              f"{ctx_frozen['outputscale']:.3e}"
              + (f"; noise table frozen "
                 f"[{info['noise_table']['min']:.3e}, "
                 f"{info['noise_table']['max']:.3e}]"
                 if ntab is not None else ''))
    else:
        print(f"[gp-res] done; best val NLL {best_nll:.4e}; ARD verdict: "
              f"pred_std {ard[F_dim]:.2f} zeta {ard[F_dim + 1]:.2f} "
              f"zdot {ard[F_dim + 2]:.2f} sdf {ard[F_dim + 3]:.2f}")


def batches_one(ds, i):
    s = ds[i]
    b = {k: s[k].unsqueeze(0) for k in
         ('x', 'y', 'mask', 'zeta', 'zeta_dot', 'lap', 'psi', 'reg',
          'sigc') if k in s}
    b['run'] = torch.tensor([int(s['run'])])
    b['frame'] = torch.tensor([int(s['frame'])])
    return b


if __name__ == '__main__':
    main()
