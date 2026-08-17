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

--pool-cnn-ckpts (H1 test, 2026-08-16) fits the SAME GP on residuals pooled
over several CNN states along one training trajectory, to ask whether a GP
that has only ever seen a CONVERGED CNN's residual is the reason v_GP carries
no novelty signal (UQ_PLAN_OOD_2026-08-10 R2/R8). GP inputs stay in the
reference checkpoint's feature frame, so the encoder geometry is held fixed
and the run is a single-factor test — see pooled_inputs_and_residual.

zeta/zeta_dot/Pi_hat
are information-redundant with the FiLM-conditioned features (Sanaa 2026-07-22
discussion) — kept as explicit ARD axes; their trained lengthscales are the
verdict on whether the kernel wanted them.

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


def batches(ds, batch_crops):
    idx = np.arange(len(ds))
    for i0 in range(0, len(idx), batch_crops):
        sel = idx[i0:i0 + batch_crops]
        items = [ds[int(i)] for i in sel]
        keys = [k for k in ('x', 'y', 'mask', 'zeta', 'zeta_dot', 'lap', 'psi',
                            'reg', 'sigc') if k in items[0]]
        yield {k: torch.stack([it[k] for it in items]) for k in keys}


@torch.no_grad()
def gp_inputs_and_residual(cnn, b, device):
    """One frozen-CNN forward per batch -> (z (P,20), r (P,)). The head output
    is derived from the SAME feature tensor (no second CNN pass)."""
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
    z = torch.cat([fh, pred_std.unsqueeze(-1), zcol, zdn, s], dim=-1)
    r = y / cnn.sigma_loc(x, rg, sc) - pred_std
    return z[mask], r[mask], pred_std[mask]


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
def pooled_inputs_and_residual(cnns, b, device):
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
    z, r, _ = gp_inputs_and_residual(cnns[0], b, device)
    if len(cnns) == 1:
        return z, r
    zs, rs = [z], [r]
    for c in cnns[1:]:
        _, rk, _ = gp_inputs_and_residual(c, b, device)
        if rk.shape != r.shape:
            raise SystemExit(f'pooled ckpt residual shape {tuple(rk.shape)} '
                             f'!= reference {tuple(r.shape)}: the pool must '
                             f'share the mask population')
        zs.append(z)
        rs.append(rk)
    return torch.cat(zs), torch.cat(rs)


@torch.no_grad()
def evaluate(gp, lik, cnn, ds, device, bc, chunk):
    gp.eval(); lik.eval()
    nll_s, n = 0.0, 0
    sse_std = 0.0
    cov68 = cov95 = 0
    sig_s = 0.0
    vgp_s = 0.0
    for b in batches(ds, bc):
        z, r, _ = gp_inputs_and_residual(cnn, b, device)
        if r.numel() == 0:
            continue
        for i0 in range(0, z.shape[0], chunk):
            zz, rr = z[i0:i0 + chunk], r[i0:i0 + chunk]
            post = gp(zz)
            pred = lik(post)
            mu, var = pred.mean, pred.variance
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
    # noise share of the PREDICTIVE VARIANCE at the mean v_GP -- the Stage 1
    # acceptance quantity (UQ_PLAN_OOD_2026-08-10 §3: below ~50%). Filled by
    # the caller, which owns the likelihood.
    return out


def main():
    ap = argparse.ArgumentParser(description="residual-GP head on a frozen CNN")
    ap.add_argument('--cnn-ckpt', required=True,
                    help='plateaued PiffCNN checkpoint (frozen)')
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1.0e-3)
    ap.add_argument('--n-inducing', type=int, default=512)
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
    gp_dim = F_dim + GP_EXTRA
    info.update({'cnn_ckpt': str(args.cnn_ckpt),
                 'cnn_ckpt_epoch': int(wck.get('epoch', -1)),
                 'gp_dim': gp_dim, 'n_inducing': args.n_inducing,
                 'ELBO_num_data': N, 'lr': args.lr, 'epochs': args.epochs,
                 'holdout_run': args.holdout_run,
                 'pooled_cnn_ckpts': pool_info})

    # ---- k-means inducing init + residual stats (sampled, f64) ------------ #
    rng = np.random.default_rng(args.seed)
    feats, resids, have = [], [], 0
    for i in rng.permutation(len(train_ds)):
        z, r = pooled_inputs_and_residual(cnns, batches_one(train_ds, int(i)),
                                          args.device)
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
    if pts.shape[0] < args.n_inducing:
        raise ValueError(f"only {pts.shape[0]} pixels for k-means")
    centers = _kmeans(pts, args.n_inducing, iters=50, seed=args.seed)
    gp = ResidualSVGP(centers.to(args.device)).to(args.device)
    lik = gpytorch.likelihoods.GaussianLikelihood().to(args.device)
    nf = args.init_noise_frac
    gp.mean_module.constant.data.fill_(r_mean)
    gp.covar_module.outputscale = (1.0 - nf) * r_var
    # G4 LOW-MEDIUM 2026-07-22: GaussianLikelihood noise_constraint floor is
    # 1e-4; a very low CNN plateau (r_var <= 1e-3 at nf=0.1) would NaN the
    # raw_noise inverse-transform and burn the submission. Floor it.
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
                                              args.device)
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
    else:
        info['noise_contract'] = {'mode': 'free (ELBO-fitted)',
                                  'init': float(lik.noise)}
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
    if noise_fixed is not None and n_frozen != 1:
        raise SystemExit(f'noise was fixed but {n_frozen} params are frozen '
                         f'(expected exactly raw_noise)')
    print(f"[gp-res] optimizer: {len(trainable)} trainable tensors, "
          f"{n_frozen} frozen", flush=True)
    opt = torch.optim.Adam(trainable, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5)

    bc = int(conf['data']['batch_crops'])
    hist = {k: [] for k in ('train_elbo', 'val_nll', 'val_loss', 'cov68',
                            'cov95', 'mean_sigma_std', 'zeta_ls', 'lr',
                            'noise_share', 'outputscale', 'mean_vgp')}
    best_nll = np.inf
    nan_streak = 0
    zeta_dim = F_dim + 1     # z layout: [f0..f(F-1), pred_std, zeta, zdot, sdf]

    for ep in range(args.epochs):
        t0 = time.time()
        train_ds.set_epoch(ep)
        gp.train(); lik.train()
        elbos = []
        for b in batches(train_ds, bc):
            z, r = pooled_inputs_and_residual(cnns, b, args.device)
            if r.numel() == 0:
                continue
            opt.zero_grad(set_to_none=True)
            loss = -mll(gp(z), r)
            loss.backward()
            opt.step()
            elbos.append(-float(loss))
        sched.step()
        vm = evaluate(gp, lik, cnn, val_ds, args.device, bc, args.gp_chunk)
        nz = float(lik.noise.detach().cpu().reshape(-1)[0])
        vm['noise'] = nz
        vm['noise_share'] = nz / max(nz + vm['mean_vgp'], 1e-30)
        vm['outputscale'] = float(gp.covar_module.outputscale.detach().cpu())
        tr = float(np.mean(elbos)) if elbos else float('nan')
        ls = gp.covar_module.base_kernel.lengthscale.detach().cpu().reshape(-1)
        zls = float(ls[zeta_dim])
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
                 'gp_dim': gp_dim, 'n_inducing': args.n_inducing,
                 'residual_stats': info['residual_stats'], 'seed': args.seed,
                 'holdout_run': args.holdout_run,
                 'pooled_cnn_ckpts': pool_info}
        torch.save(state, outdir / 'last.pt')
        if vm['nll'] < best_nll:
            best_nll = vm['nll']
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
    ard = gp.covar_module.base_kernel.lengthscale.detach().cpu().reshape(-1)
    final = {'best_val_nll': float(best_nll),
             'ard_lengthscales': {'features': [float(v) for v in ard[:F_dim]],
                                  'pred_std': float(ard[F_dim]),
                                  'zeta': float(ard[F_dim + 1]),
                                  'zeta_dot': float(ard[F_dim + 2]),
                                  'sdf_D': float(ard[F_dim + 3])}}
    with open(outdir / 'final.yaml', 'w') as f:
        yaml.safe_dump(final, f, sort_keys=False)
    print(f"[gp-res] done; best val NLL {best_nll:.4e}; ARD verdict: "
          f"pred_std {ard[F_dim]:.2f} zeta {ard[F_dim + 1]:.2f} "
          f"zdot {ard[F_dim + 2]:.2f} sdf {ard[F_dim + 3]:.2f}")


def batches_one(ds, i):
    s = ds[i]
    return {k: s[k].unsqueeze(0) for k in
            ('x', 'y', 'mask', 'zeta', 'zeta_dot', 'lap', 'psi', 'reg',
             'sigc') if k in s}


if __name__ == '__main__':
    main()
