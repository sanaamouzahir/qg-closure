"""
Post-hoc GP-sigma calibration (Sanaa order 2026-08-03) -- MANDATORY final
pipeline stage after train_gp_residual (the L3 promotion of the
sigma-overestimate diagnosis: marginal likelihood inflates noise to cover
heavy tails -> sigma too big everywhere, structurally, every fit).

Ladder (all fit on HELD-OUT frames, valid-mask population -- L001):
  1. lambda_global:  lambda^2 = mean(z^2),  z = (y - mu)/sigma
  2. lambda_region:  same per region (near/far/wake + far as deploy proxy)
  3. lambda(sigma):  binned recalibration curve, lambda_b^2 = mean(z^2 | b)
                     over sigma deciles (monotone-ized = poor-man isotonic)

Verification products: z-histogram vs N(0,1) per region (before/after),
reliability diagram (empirical coverage of +-k sigma vs Gaussian nominal),
coverage per |Pi| decile bin, mean(z^2) table with per-member scatter.

Population caution (Sanaa): calibrate on the population sigma will be USED
on. z is computed on the RAW CNN+GP prediction (no pred taper) because
sigma describes the raw model output; all pixels are valid-masked.

Writes calibration.npz + calibration.yaml NEXT TO THE CKPT (eval and
rollout auto-discover it) + figures/CSV in --outdir.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import gpytorch  # noqa: F401

from ctx_features import ContextProvider
from dataset_piff import load_conf, build_runs, split_frames, _f  # noqa: F401
from model_cnn import PiffCNN
from train_gp_residual import (apply_likelihood, gp_inputs_and_residual,
                               load_gp_from_ckpt, region_noise_table,
                               replaced_projector)

HERE = Path(__file__).resolve().parent
PENDING = Path(os.environ.get(
    'QG_PENDING_MAIL',
    '/gdata/projects/ml_scope/Closure_modeling/QG-closure/reporting/pending_mail'))

try:
    from member_naming import member_stamp, member_dirname, geometry_name
except ImportError:
    member_stamp = None

from eval_cnn import _stamp  # noqa: F401

REGION_KEYS = ('all', 'near', 'far', 'wake')
COV_KS = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
COV_NOMINAL = np.array([0.3829, 0.6827, 0.8664, 0.9545, 0.9876, 0.9973])


def main():
    ap = argparse.ArgumentParser(description='post-hoc GP sigma calibration')
    ap.add_argument('--ckpt', required=True, help='train_gp_residual best.pt')
    ap.add_argument('--split', default='val', choices=['val', 'train'],
                    help='fit population; val (held-out) is the standard')
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--eval-split-D', type=float, default=None)
    ap.add_argument('--gp-chunk', type=int, default=65536)
    ap.add_argument('--device',
                    default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--subsample-per-member', type=int, default=2_000_000,
                    help='pixel subsample cap per member for the pooled '
                         'z/sigma/|y| arrays (fit itself uses exact sums)')
    ap.add_argument('--n-sigma-bins', type=int, default=10)
    ap.add_argument('--no-mail', action='store_true')
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    run_name = Path(args.ckpt).resolve().parent.name
    dc = conf['data']
    split_D = _f(args.eval_split_D if args.eval_split_D is not None
                 else dc.get('eval_split_D', 1.25))

    cnn = PiffCNN(conf).to(args.device)
    cnn.load_state_dict(ck['cnn'])
    cnn.eval()
    # PRODUCTION loader (L004): production ResidualSVGP or hybrid-ctx GP,
    # rebuilt from the checkpoint's own metadata
    gp, lik, ctx_meta = load_gp_from_ckpt(ck, args.device)
    rep = replaced_projector(ctx_meta, int(cnn.cnn.out_dim))
    # region checkpoints: FROZEN heteroscedastic noise table -- predictive
    # variance = v_GP + sigma_n^2(region, xi) per point (never the stored
    # placeholder noise)
    ntab = region_noise_table(ck)
    if ctx_meta is not None:
        kind = ('REGION-resolved' if ntab is not None else
                'REPLACED-input' if rep is not None else 'hybrid-ctx')
        print(f"[cal] {kind}"
              f" checkpoint: {int(ctx_meta['n_ctx'])} "
              f"context axes, window_frames "
              f"{int(ctx_meta['window_frames'])}; calibrating with the "
              f"context join active", flush=True)

    runs = build_runs(conf)
    siblings = [r.name for r in runs]
    geom = (geometry_name(runs[0].name) if member_stamp is not None
            else 'flow_past_cylinder')
    outdir = Path(args.outdir) if args.outdir else (
        HERE / 'results' / geom.replace(' ', '_') / run_name /
        f'calibration_{args.split}')
    outdir.mkdir(parents=True, exist_ok=True)

    frames_by_run = {}
    for ri, fi in split_frames(runs, args.split, conf):
        frames_by_run.setdefault(ri, []).append(fi)

    # exact accumulators: [member][region] -> sums; pooled subsample arrays
    sums = {}          # (member, region) -> dict(sz2, n, cov[k] counts)
    pool_z, pool_sig, pool_ay, pool_reg = [], [], [], []
    rng = np.random.default_rng(0)

    for ri, frames in sorted(frames_by_run.items()):
        r = runs[ri]
        prov = (ContextProvider.for_member(r, frames, conf, ctx_meta,
                                           run_key=ri)
                if ctx_meta is not None else None)
        near_m = r.valid & (r.sdf <= split_D * r.D)
        far_m = r.valid & (r.sdf > split_D * r.D)
        xs = (np.arange(r.Nx) + 0.5) * r.dx
        ys = (np.arange(r.Ny) + 0.5) * r.dy
        wake_m = (r.valid
                  & (xs[None, :] >= r.x_c + _f(dc['wake_x_lo_D']) * r.D)
                  & (xs[None, :] <= r.x_c + _f(dc['wake_x_hi_D']) * r.D)
                  & (np.abs(ys[:, None] - r.y_c) <= _f(dc['wake_y_half_D']) * r.D))
        regions = {'all': r.valid, 'near': near_m, 'far': far_m,
                   'wake': wake_m}
        # region code map for the pooled arrays: 1 near, 2 far, 3 wake
        # (near/far partition valid; wake overlaps -> keep separate flag)
        reg_code = np.zeros(r.valid.shape, np.int8)
        reg_code[near_m] = 1
        reg_code[far_m] = 2
        for key in REGION_KEYS:
            sums[(r.name, key)] = dict(sz2=0.0, n=0,
                                       cov=np.zeros(len(COV_KS), np.int64))
        member_z, member_sig, member_ay, member_reg, member_wake = \
            [], [], [], [], []
        for fi in frames:
            x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                r.full_frame(fi)
            b = {'x': x[None], 'y': y[None], 'mask': m[None],
                 'zeta': zeta[None], 'zeta_dot': zeta_dot[None],
                 'run': torch.tensor([int(ri)]),
                 'frame': torch.tensor([int(fi)])}
            if lap_pl is not None:
                b['lap'] = lap_pl[None]
            if psi_pl is not None:
                b['psi'] = psi_pl[None]
            if reg_pl is not None:
                b['reg'] = reg_pl[None]
            if sigc_pl is not None:
                b['sigc'] = sigc_pl[None]
            with torch.no_grad():
                z, _, _ = gp_inputs_and_residual(cnn, b, args.device, prov,
                                                 rep)
                sn2_all = (ntab.noise_for_batch(b).to(args.device)
                           if ntab is not None else None)
                mu = torch.empty(z.shape[0], device=args.device)
                var = torch.empty(z.shape[0], device=args.device)
                for i0 in range(0, z.shape[0], args.gp_chunk):
                    sn2c = (sn2_all[i0:i0 + args.gp_chunk].float()
                            if sn2_all is not None else None)
                    p = apply_likelihood(lik, gp(z[i0:i0 + args.gp_chunk]),
                                         sn2c)
                    mu[i0:i0 + args.gp_chunk] = p.mean
                    var[i0:i0 + args.gp_chunk] = p.variance
                xg = x[None].to(args.device)
                rgg = (reg_pl[None].to(args.device)
                       if reg_pl is not None else None)
                scg = (sigc_pl[None].to(args.device)
                       if sigc_pl is not None else None)
                sig_full = cnn.sigma_loc(xg, rgg, scg)[0]
                pred_t = cnn.predict_physical(
                    xg, zeta[None].to(args.device),
                    zeta_dot[None].to(args.device) if cnn.use_zeta_dot else None,
                    lap_pl[None].to(args.device) if cnn.use_lap_input else None,
                    psi_pl[None].to(args.device)
                    if getattr(cnn, 'use_psi_input', False) else None,
                    rgg, scg
                )[0]
                mk = m[None].to(args.device)[0]
                pred_t[mk] = pred_t[mk] + mu * sig_full[mk]
                sig_t = torch.zeros_like(sig_full)
                sig_t[mk] = var.sqrt() * sig_full[mk]
            pred = pred_t.cpu().numpy().astype(np.float64)
            sig = sig_t.cpu().numpy().astype(np.float64)
            t = y.numpy().astype(np.float64)
            err = pred - t
            vv = r.valid & (sig > 0)
            zf = np.zeros_like(t)
            zf[vv] = err[vv] / sig[vv]
            az = np.abs(zf)
            for key in REGION_KEYS:
                sel = regions[key] & vv
                a = sums[(r.name, key)]
                a['sz2'] += float((zf[sel] ** 2).sum())
                a['n'] += int(sel.sum())
                for j, kk in enumerate(COV_KS):
                    a['cov'][j] += int((az[sel] <= kk).sum())
            member_z.append(zf[vv].astype(np.float32))
            member_sig.append(sig[vv].astype(np.float32))
            member_ay.append(np.abs(t[vv]).astype(np.float32))
            member_reg.append(reg_code[vv])
            member_wake.append(wake_m[vv])
        mz = np.concatenate(member_z)
        msig = np.concatenate(member_sig)
        may = np.concatenate(member_ay)
        mreg = np.concatenate(member_reg)
        mwake = np.concatenate(member_wake)
        if mz.size > args.subsample_per_member:
            idx = rng.choice(mz.size, args.subsample_per_member, replace=False)
            mz, msig, may = mz[idx], msig[idx], may[idx]
            mreg, mwake = mreg[idx], mwake[idx]
        pool_z.append(mz); pool_sig.append(msig); pool_ay.append(may)
        pool_reg.append(np.where(mwake, np.int8(3), mreg))
        print(f'[cal] {r.name}: {mz.size} px pooled, '
              f'mz2={float(np.mean(np.concatenate(member_z)**2)):.4f}',
              flush=True)

    Z = np.concatenate(pool_z)
    SG = np.concatenate(pool_sig)
    AY = np.concatenate(pool_ay)
    RG = np.concatenate(pool_reg)   # 1 near, 2 far, 3 wake(overrides)

    # persist the pooled subsample -- every later calibration question
    # (rank corr, isotonic, input-conditional) answerable OFFLINE
    np.savez_compressed(outdir / 'pooled_sample.npz',
                        z=Z, sigma=SG, abs_y=AY, region=RG)

    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        ra -= ra.mean(); rb -= rb.mean()
        return float((ra * rb).sum() /
                     max(np.sqrt((ra * ra).sum() * (rb * rb).sum()), 1e-30))

    # sigma-vs-|error| rank correlation per region (does sigma RANK risk?)
    abs_err = np.abs(Z) * SG
    srank = {'all': spearman(SG, abs_err)}
    for code, key in ((1, 'near'), (2, 'far'), (3, 'wake')):
        sel = RG == code
        srank[key] = spearman(SG[sel], abs_err[sel]) if sel.any() else np.nan

    # ---- ladder fits (pooled over members = one calibration per ckpt) ----
    # exact global fit from the sums (not the subsample)
    tot_sz2 = sum(sums[(m, 'all')]['sz2'] for m in {k[0] for k in sums})
    tot_n = sum(sums[(m, 'all')]['n'] for m in {k[0] for k in sums})
    lam_global = float(np.sqrt(tot_sz2 / max(tot_n, 1)))
    lam_region = {}
    for key in ('near', 'far', 'wake'):
        s = sum(sums[(m, key)]['sz2'] for m in {k[0] for k in sums})
        n = sum(sums[(m, key)]['n'] for m in {k[0] for k in sums})
        lam_region[key] = float(np.sqrt(s / max(n, 1)))
    # binned lambda(sigma) on the pooled subsample, monotone-ized
    qs = np.quantile(SG, np.linspace(0, 1, args.n_sigma_bins + 1))
    qs[0], qs[-1] = 0.0, np.inf
    lam_bins = np.empty(args.n_sigma_bins)
    for bi in range(args.n_sigma_bins):
        sel = (SG >= qs[bi]) & (SG < qs[bi + 1])
        lam_bins[bi] = np.sqrt(np.mean(Z[sel] ** 2)) if sel.any() else np.nan
    lam_bins = np.fmax.accumulate(np.nan_to_num(lam_bins, nan=lam_global)) \
        if np.all(np.diff(np.nan_to_num(lam_bins, nan=lam_global)) >= -0.05) \
        else np.nan_to_num(lam_bins, nan=lam_global)

    # ---- verification: coverage before/after (global + region lambda) ----
    def coverage(zv):
        return np.array([(np.abs(zv) <= kk).mean() for kk in COV_KS])

    lam_rg_px = np.where(RG == 1, lam_region['near'],
                         np.where(RG == 3, lam_region['wake'],
                                  lam_region['far']))
    cov_raw = coverage(Z)
    cov_glob = coverage(Z / lam_global)
    cov_reg = coverage(Z / lam_rg_px)

    # ---- write calibration next to the ckpt (auto-discovery contract) ----
    ckdir = Path(args.ckpt).resolve().parent
    np.savez(ckdir / 'calibration.npz',
             lambda_global=lam_global,
             region_keys=np.array(['near', 'far', 'wake']),
             lambda_region=np.array([lam_region['near'], lam_region['far'],
                                     lam_region['wake']]),
             sigma_bin_edges=qs, lambda_bins=lam_bins,
             fit_split=args.split, fit_n_pixels=tot_n,
             mean_z2_raw=tot_sz2 / max(tot_n, 1))
    with open(ckdir / 'calibration.yaml', 'w') as f:
        f.write(f'# post-hoc sigma calibration ({args.split} frames, '
                f'valid-mask population, {tot_n} px)\n'
                f'lambda_global: {lam_global:.6f}\n'
                f'mean_z2_raw: {tot_sz2 / max(tot_n, 1):.6f}\n'
                f'lambda_region:\n')
        for key in ('near', 'far', 'wake'):
            f.write(f'  {key}: {lam_region[key]:.6f}\n')
        f.write('lambda_sigma_bins: ['
                + ', '.join(f'{v:.4f}' for v in lam_bins) + ']\n')

    # ---- per-member CSV ----
    rows = []
    for (mname, key), a in sorted(sums.items()):
        n = max(a['n'], 1)
        rows.append({'member': mname, 'region': key, 'n_pixels': a['n'],
                     'mean_z2_raw': a['sz2'] / n,
                     'lambda_member': float(np.sqrt(a['sz2'] / n)),
                     'cov68_raw': a['cov'][1] / n,
                     'cov95_raw': a['cov'][3] / n})
    with open(outdir / 'calibration_by_member.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow(row)

    # ---- figures ----
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    g = np.linspace(-5, 5, 200)
    gpdf = np.exp(-g * g / 2) / np.sqrt(2 * np.pi)
    for ax, (title, zv) in zip(
            axs[0], [('raw z', Z), (f'global  $\\lambda$={lam_global:.3f}',
                                    Z / lam_global),
                     ('per-region $\\lambda$', Z / lam_rg_px)]):
        ax.hist(np.clip(zv, -5, 5), bins=120, range=(-5, 5), density=True,
                alpha=0.75)
        ax.plot(g, gpdf, 'k-', lw=1)
        ax.set_title(f'{title}   mean(z$^2$)={np.mean(zv**2):.3f}',
                     fontsize=10)
        ax.grid(alpha=0.3)
    # per-region z-hist after global lambda (does one scalar suffice?)
    ax = axs[1, 0]
    for code, key, col in ((1, 'near', 'tab:red'), (2, 'far', 'tab:blue'),
                           (3, 'wake', 'tab:green')):
        sel = RG == code
        zv = Z[sel] / lam_global
        ax.hist(np.clip(zv, -5, 5), bins=100, range=(-5, 5), density=True,
                histtype='step', color=col,
                label=f'{key} mz2={np.mean(zv**2):.2f}')
    ax.plot(g, gpdf, 'k-', lw=1)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title('per-region z after GLOBAL lambda', fontsize=10)
    # reliability diagram
    ax = axs[1, 1]
    ax.plot(COV_NOMINAL, cov_raw, 'o-', label='raw')
    ax.plot(COV_NOMINAL, cov_glob, 's-', label='global lambda')
    ax.plot(COV_NOMINAL, cov_reg, '^-', label='region lambda')
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax.set_xlabel('nominal Gaussian coverage')
    ax.set_ylabel('empirical coverage')
    ax.set_title('reliability (k = 0.5..3 sigma)', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # coverage vs |Pi| decile (is calibration uniform over amplitude?)
    ax = axs[1, 2]
    aq = np.quantile(AY, np.linspace(0, 1, 11))
    aq[-1] = np.inf
    c68r, c68g = [], []
    for bi in range(10):
        sel = (AY >= aq[bi]) & (AY < aq[bi + 1])
        c68r.append((np.abs(Z[sel]) <= 1).mean())
        c68g.append((np.abs(Z[sel] / lam_global) <= 1).mean())
    ax.plot(range(10), c68r, 'o-', label='raw')
    ax.plot(range(10), c68g, 's-', label='global lambda')
    ax.axhline(0.6827, color='k', ls='--', lw=0.8)
    ax.set_xlabel(r'$|\Pi|$ decile'); ax.set_ylabel('cov68')
    ax.set_title('68% coverage per amplitude bin', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle(f'{run_name}  sigma calibration  (fit on {args.split}, '
                 f'valid px, N={tot_n})', fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / 'calibration_ladder.png', dpi=140)
    plt.close(fig)

    lines = [f'{run_name} sigma calibration ({args.split}, valid px, '
             f'N={tot_n})',
             f'lambda_global={lam_global:.4f}  mean_z2_raw='
             f'{tot_sz2 / max(tot_n, 1):.4f}',
             'spearman(sigma, |err|): ' + '  '.join(
                 f'{k}={v:.3f}' for k, v in srank.items()),
             'lambda_region: ' + '  '.join(
                 f'{k}={v:.4f}' for k, v in lam_region.items()),
             f'cov68 raw {cov_raw[1]:.3f} -> global {cov_glob[1]:.3f} '
             f'-> region {cov_reg[1]:.3f} (target 0.683)',
             f'cov95 raw {cov_raw[3]:.3f} -> global {cov_glob[3]:.3f} '
             f'-> region {cov_reg[3]:.3f} (target 0.955)',
             f'written: {ckdir / "calibration.npz"}']
    body = '\n'.join(lines)
    (outdir / 'summary.md').write_text(body + '\n')
    print(body)
    if not args.no_mail:
        try:
            PENDING.mkdir(parents=True, exist_ok=True)
            p = PENDING / f'cal_{int(time.time())}_{os.getpid()}.mail'
            p.write_text(f'To: sanaamz@mit.edu\nSubject: [QG][LANDED][sgs] '
                         f'{run_name} sigma calibration\n\n{body}\n\n'
                         f'figures: {outdir}\n')
        except OSError as e:
            print(f'[cal] mail spool failed ({e})')


if __name__ == '__main__':
    main()
