"""
Per-member eval of a residual-GP-over-frozen-CNN checkpoint (Sanaa order
2026-07-22). Same conventions as eval_cnn.py: PER MEMBER, ylp75 pred taper
standard, LINEAR error-% map with the 1e-2 truth floor, per-pixel rel error =
err_pixel/|truth_pixel|. Adds the GP's uncertainty products: per-pixel sigma
map and calibration (68/95 coverage) per member x region.

Prediction:  Pi_final = ( pred_std_CNN + m_GP ) * sigma_loc,  tapered;
             sigma    = sqrt(v_GP + noise) * sigma_loc.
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

import gpytorch  # noqa: F401  (needed for the model classes)

from ctx_features import ContextProvider
from dataset_piff import load_conf, build_runs, split_frames, _f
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

from eval_cnn import _stamp, _dirname, _imshow


def main():
    ap = argparse.ArgumentParser(description="per-member eval of CNN+residual-GP")
    ap.add_argument('--ckpt', required=True, help='train_gp_residual best.pt')
    ap.add_argument('--split', default='val', choices=['val', 'train'])
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--eval-split-D', type=float, default=None)
    ap.add_argument('--gp-chunk', type=int, default=65536)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--rel-floor', type=float, default=1.0e-2)
    ap.add_argument('--rel-map-vmax', type=float, default=200.0)
    ap.add_argument('--no-mail', action='store_true')
    ap.add_argument('--pred-filter', default='ylp75',
                    help='"+"-chain from eval_cnn.PRED_FILTERS applied to '
                         'BOTH the CNN-only and CNN+GP predictions; "none" '
                         '= raw (Sanaa 2026-08-03). Default ylp75 = legacy.')
    ap.add_argument('--cal-mode', default='auto',
                    choices=['auto', 'global', 'region', 'none'],
                    help='sigma calibration (calibrate_sigma.py writes '
                         'calibration.npz next to the ckpt): auto = global '
                         'lambda if the file exists, none otherwise. '
                         'Raw-sigma coverage is ALWAYS also reported.')
    args = ap.parse_args()
    filt_fns = []
    if args.pred_filter != 'none':
        from eval_cnn import PRED_FILTERS
        for fn in args.pred_filter.split('+'):
            if fn not in PRED_FILTERS:
                raise SystemExit(f'unknown pred-filter stage {fn!r}')
            filt_fns.append(PRED_FILTERS[fn])

    def apply_chain(f2d):
        for fn in filt_fns:
            f2d = fn(f2d)
        return f2d

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    run_name = Path(args.ckpt).resolve().parent.name
    split_D = _f(args.eval_split_D if args.eval_split_D is not None
                 else conf['data'].get('eval_split_D', 1.25))
    dc = conf['data']

    cnn = PiffCNN(conf).to(args.device)
    cnn.load_state_dict(ck['cnn'])
    cnn.eval()
    # PRODUCTION loader (L004): production ResidualSVGP or hybrid-ctx GP,
    # rebuilt from the checkpoint's own metadata (dim from the SAVED
    # inducing points, never the recorded scalar)
    gp, lik, ctx_meta = load_gp_from_ckpt(ck, args.device)
    rep = replaced_projector(ctx_meta, int(cnn.cnn.out_dim))
    # region checkpoints: predictive variance = v_GP + sigma_n^2(region, xi)
    ntab = region_noise_table(ck)
    if ctx_meta is not None:
        kind = ('REGION-resolved' if ntab is not None else
                'REPLACED-input' if rep is not None else 'hybrid-ctx')
        print(f"[eval-gp] {kind} "
              f"checkpoint: {int(ctx_meta['n_ctx'])} context axes, "
              f"window_frames {int(ctx_meta['window_frames'])}", flush=True)

    # sigma calibration (Sanaa 2026-08-03: mandatory pipeline stage; the
    # marginal likelihood structurally overestimates sigma on heavy tails)
    cal = None
    cal_path = Path(args.ckpt).resolve().parent / 'calibration.npz'
    if args.cal_mode != 'none' and cal_path.exists():
        cz = np.load(cal_path, allow_pickle=True)
        cal = {'global': float(cz['lambda_global']),
               'region': dict(zip([str(s) for s in cz['region_keys']],
                                  [float(v) for v in cz['lambda_region']])),
               'mode': ('global' if args.cal_mode in ('auto', 'global')
                        else 'region')}
        print(f'[eval-gp] sigma calibration ACTIVE ({cal["mode"]}): '
              f'lambda_global={cal["global"]:.4f} region={cal["region"]}')
    elif args.cal_mode in ('global', 'region'):
        raise SystemExit(f'--cal-mode {args.cal_mode} but {cal_path} missing '
                         f'-- run calibrate_sigma.py first')

    runs = build_runs(conf)
    siblings = [r.name for r in runs]
    geom = (geometry_name(runs[0].name) if member_stamp is not None
            else 'flow_past_cylinder')
    outdir = Path(args.outdir) if args.outdir else (
        HERE / 'results' / geom.replace(' ', '_') / run_name /
        ('evaluation' if args.pred_filter == 'none'
         else f'evaluation_predfilter_{args.pred_filter}'))
    outdir.mkdir(parents=True, exist_ok=True)

    frames_by_run = {}
    for ri, fi in split_frames(runs, args.split, conf):
        frames_by_run.setdefault(ri, []).append(fi)

    rows = []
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
        regions = (('all', r.valid), ('near', near_m), ('far', far_m),
                   ('wake', wake_m))
        lam_px = None
        if cal is not None:
            if cal['mode'] == 'global':
                lam_px = np.full(r.valid.shape, cal['global'])
            else:
                lam_px = np.where(near_m, cal['region']['near'],
                                  cal['region']['far'])
                lam_px = np.where(wake_m, cal['region']['wake'], lam_px)
        acc = {k: dict(sse=0.0, sy=0.0, sy2=0.0, n=0, c68=0, c95=0, sig=0.0,
                       sse_cnn=0.0, c68c=0, c95c=0, sigcal=0.0)
               for k, _ in regions}
        rel = {'near': [], 'far': [], 'wake': []}
        panel = None
        mid_fi = frames[len(frames) // 2]
        # pooled shell spectra: truth / CNN-only / CNN+GP (Sanaa 2026-08-03:
        # dashed-CNN spectra check -- does the GP move the spectrum?)
        _ky = np.fft.fftfreq(r.Ny) * r.Ny
        _kx = np.fft.fftfreq(r.Nx) * r.Nx
        _shell = np.rint(np.sqrt(_ky[:, None] ** 2 +
                                 _kx[None, :] ** 2)).astype(np.int64)
        _nsh = min(r.Ny, r.Nx) // 2 + 1
        _shell = np.minimum(_shell, _nsh - 1)
        S_t = np.zeros(_nsh); S_cnn = np.zeros(_nsh); S_gp = np.zeros(_nsh)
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
                z, _, pred_std_m = gp_inputs_and_residual(cnn, b, args.device,
                                                          prov, rep)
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
                # full-field CNN base (same object eval_cnn tapers) + GP
                # residual correction on valid pixels only
                pred_t = cnn.predict_physical(
                    xg, zeta[None].to(args.device),
                    zeta_dot[None].to(args.device) if cnn.use_zeta_dot else None,
                    lap_pl[None].to(args.device) if cnn.use_lap_input else None,
                    psi_pl[None].to(args.device)
                    if getattr(cnn, 'use_psi_input', False) else None,
                    rgg, scg
                )[0]
                sig_t = torch.zeros_like(sig_full)
                mk = m[None].to(args.device)[0]
                pred_t[mk] = pred_t[mk] + mu * sig_full[mk]
                sig_t[mk] = var.sqrt() * sig_full[mk]
            # CNN-only companion: pred_t currently holds base + GP on valid
            # px; reconstruct the base by subtracting the correction we just
            # added (mu*sig_full on mk) -- zero extra forwards.
            base_t = pred_t.clone()
            base_t[mk] = base_t[mk] - mu * sig_full[mk]
            pred = apply_chain(pred_t.cpu().numpy().astype(np.float64))
            pred_cnn = apply_chain(base_t.cpu().numpy().astype(np.float64))
            sig = sig_t.cpu().numpy().astype(np.float64)
            t = y.numpy().astype(np.float64)
            err = pred - t
            err_cnn = pred_cnn - t
            # VALID-masked spectra (Sanaa ruling: valid region only, m^2=m
            # indicator convention -- the budget population; unmasked FFTs
            # hid a misleading far-field-haze low-k plateau, 2026-08-03)
            _vm = r.valid.astype(np.float64)
            S_t += np.bincount(_shell.ravel(),
                               weights=(np.abs(np.fft.fft2(t * _vm)) ** 2).ravel(),
                               minlength=_nsh)[:_nsh]
            S_cnn += np.bincount(_shell.ravel(),
                                 weights=(np.abs(np.fft.fft2(pred_cnn * _vm)) ** 2).ravel(),
                                 minlength=_nsh)[:_nsh]
            S_gp += np.bincount(_shell.ravel(),
                                weights=(np.abs(np.fft.fft2(pred * _vm)) ** 2).ravel(),
                                minlength=_nsh)[:_nsh]
            zsc = np.zeros_like(t)
            vv = r.valid & (sig > 0)
            zsc[vv] = np.abs(err[vv]) / sig[vv]
            sig_cal = sig * lam_px if lam_px is not None else sig
            zsc_c = np.zeros_like(t)
            zsc_c[vv] = np.abs(err[vv]) / sig_cal[vv]
            for key, sel in regions:
                e, yy = err[sel], t[sel]
                a = acc[key]
                a['sse'] += float((e * e).sum())
                a['sse_cnn'] += float((err_cnn[sel] ** 2).sum())
                a['sy'] += float(yy.sum()); a['sy2'] += float((yy * yy).sum())
                a['n'] += int(yy.size)
                a['c68'] += int((zsc[sel] <= 1.0).sum())
                a['c95'] += int((zsc[sel] <= 2.0).sum())
                a['sig'] += float(sig[sel].sum())
                a['c68c'] += int((zsc_c[sel] <= 1.0).sum())
                a['c95c'] += int((zsc_c[sel] <= 2.0).sum())
                a['sigcal'] += float(sig_cal[sel].sum())
            for key in ('near', 'far', 'wake'):
                sel = dict(regions)[key]
                rel[key].append((np.abs(err[sel]) /
                                 np.abs(t[sel])).astype(np.float32))
            if fi == mid_fi:
                panel = (t, pred, err, sig_cal, float(r.times[fi]),
                         pred_cnn, err_cnn)

        stamp = _stamp(r, siblings)
        mdir = outdir / _dirname(r, siblings)
        mdir.mkdir(parents=True, exist_ok=True)
        for key, _ in regions:
            a = acc[key]
            n = max(a['n'], 1)               # G4 LOW: empty-region guard
            var_t = a['sy2'] / n - (a['sy'] / n) ** 2
            row = {'member': r.name, 'region': key, 'n_pixels': a['n'],
                   'rmse': float(np.sqrt(a['sse'] / n)),
                   'r2': float(1.0 - (a['sse'] / n) / max(var_t, 1e-30)),
                   'rmse_cnn': float(np.sqrt(a['sse_cnn'] / n)),
                   'r2_cnn': float(1.0 - (a['sse_cnn'] / n)
                                   / max(var_t, 1e-30)),
                   'cov68': a['c68'] / n, 'cov95': a['c95'] / n,
                   'mean_sigma': a['sig'] / n,
                   'cov68_cal': a['c68c'] / n, 'cov95_cal': a['c95c'] / n,
                   'mean_sigma_cal': a['sigcal'] / n}
            if key in rel:
                rv = np.concatenate(rel[key]) if rel[key] else np.array([])
                fin = np.isfinite(rv)
                if fin.any():
                    row.update(rel_median=float(np.median(rv[fin])),
                               rel_p90=float(np.percentile(rv[fin], 90)))
            rows.append(row)

        t, pred, err, sig, tt, pred_cnn, err_cnn = panel
        vm = float(np.percentile(np.abs(t[r.valid]), 99.5))
        at = np.abs(t)
        relmap = np.where(at >= args.rel_floor,
                          100.0 * np.abs(err) / np.maximum(at, args.rel_floor),
                          0.0)
        for f_ in (t, pred, err, sig, relmap, pred_cnn, err_cnn):
            f_[~r.valid] = np.nan
        # Sanaa 2026-08-03: CNN-only ALWAYS next to CNN+GP (fields + errors)
        fig, axs = plt.subplots(2, 5, figsize=(24, 9))
        _imshow(axs[0, 0], t, r'truth $\Pi_{FF}^*$', -vm, vm)
        _imshow(axs[0, 1], pred_cnn, r'CNN only $\hat\Pi$', -vm, vm)
        _imshow(axs[0, 2], pred, r'CNN+GP $\hat\Pi$', -vm, vm)
        _imshow(axs[0, 3], err_cnn, r'error CNN only (same scale)', -vm, vm)
        _imshow(axs[0, 4], err, r'error CNN+GP (same scale)', -vm, vm)
        _sigtitle = (r'predictive $\sigma$ (CALIBRATED, physical)'
                     if cal is not None else r'predictive $\sigma$ (physical)')
        _imshow(axs[1, 4], sig, _sigtitle, 0,
                float(np.nanpercentile(sig, 99.5)), cmap='viridis')
        _imshow(axs[1, 0], relmap,
                r'per-pixel error % ; 0 where $|\Pi|<$' + f'{args.rel_floor:g}',
                0.0, args.rel_map_vmax, cmap='viridis')
        ax = axs[1, 1]
        idx = np.flatnonzero(r.valid.ravel())
        sub = np.random.default_rng(0).choice(idx, size=min(20000, idx.size),
                                              replace=False)
        yt, yp = t.ravel()[sub], pred.ravel()[sub]
        ax.plot(yt, yp, '.', ms=1, alpha=0.3)
        ax.plot([-vm, vm], [-vm, vm], 'k-', lw=0.8)
        ax.set_xlim(-vm, vm); ax.set_ylim(-vm, vm)
        cc = np.corrcoef(yt, yp)[0, 1]
        ax.set_title(f'scatter (corr {cc:.3f})', fontsize=9); ax.grid(alpha=0.3)
        ax = axs[1, 2]
        for key, col in (('near', 'tab:red'), ('far', 'tab:blue'),
                         ('wake', 'tab:green')):
            rv = np.concatenate(rel[key]); rv = rv[np.isfinite(rv) & (rv > 0)]
            ax.hist(np.log10(rv), bins=80, histtype='step', density=True,
                    color=col, label=f'{key} (med {np.median(rv):.2f})')
        ax.set_xlabel(r'$\log_{10}$ rel err'); ax.legend(fontsize=8)
        ax.grid(alpha=0.3); ax.set_title('per-pixel relative error', fontsize=9)
        ax = axs[1, 3]
        zz = (err / np.where(sig > 0, sig, np.nan))[r.valid]
        zz = zz[np.isfinite(zz)]
        ax.hist(zz, bins=100, range=(-5, 5), density=True)
        g = np.linspace(-5, 5, 200)
        ax.plot(g, np.exp(-g * g / 2) / np.sqrt(2 * np.pi), 'k-', lw=1)
        ax.set_title('z = err/sigma vs N(0,1)'
                     + ('  [sigma calibrated]' if cal is not None
                        else '  (calibration)'), fontsize=9)
        ax.grid(alpha=0.3)
        fig.suptitle(f'{stamp}   t={tt:.2f}   {run_name}   [pred filter: {args.pred_filter}]',
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(mdir / f'fields_t{tt:.1f}.png', dpi=140)
        plt.close(fig)
        # pooled spectra: truth vs CNN-only (DASHED) vs CNN+GP -- the
        # does-the-GP-move-the-spectrum check (Sanaa 2026-08-03)
        fig2, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.5))
        k = np.arange(_nsh)
        axL.loglog(k[1:], S_t[1:], 'k-', lw=1.4, label='truth')
        axL.loglog(k[1:], S_cnn[1:], 'r--', lw=1.2, label='CNN only')
        axL.loglog(k[1:], S_gp[1:], 'b-', lw=1.0, label='CNN+GP')
        axL.set_xlabel('k shell'); axL.set_title(
            f'E(k) pooled over {args.split} frames [VALID-masked]'); axL.legend(fontsize=8)
        axR.semilogx(k[1:], S_cnn[1:] / np.maximum(S_t[1:], 1e-30), 'r--',
                     lw=1.2, label='CNN only / truth')
        axR.semilogx(k[1:], S_gp[1:] / np.maximum(S_t[1:], 1e-30), 'b-',
                     lw=1.0, label='CNN+GP / truth')
        axR.axhline(1.0, color='0.5', lw=0.8)
        axR.set_ylim(0, 2); axR.set_xlabel('k shell')
        axR.set_title('spectral ratio to truth'); axR.legend(fontsize=8)
        fig2.suptitle(f'{stamp}  {run_name}  [pred filter: '
                      f'{args.pred_filter}]', fontsize=10)
        fig2.tight_layout()
        fig2.savefig(mdir / 'spectra_cnn_vs_gp.png', dpi=140)
        plt.close(fig2)
        np.savez_compressed(mdir / 'spectra_cnn_vs_gp.npz',
                            k=k, S_truth=S_t, S_cnn=S_cnn, S_gp=S_gp)
        print(f'[eval-gp] {r.name} done')

    cols = ['member', 'region', 'n_pixels', 'rmse', 'r2', 'rmse_cnn',
            'r2_cnn', 'rel_median', 'rel_p90', 'cov68', 'cov95',
            'mean_sigma', 'cov68_cal', 'cov95_cal', 'mean_sigma_cal']
    with open(outdir / 'metrics_by_member.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, '') for c in cols})
    lines = [f'{run_name} - per-member eval CNN+residual-GP ({args.split}, '
             f'near/far at {split_D}D; coverage targets 0.68/0.95)', '']
    if cal is not None:
        lines.append(f'sigma calibration: {cal["mode"]} '
                     f'lambda_global={cal["global"]:.4f} '
                     f'region={cal["region"]}')
    lines.append(f"{'member':<14}{'region':<7}{'R2':>8}{'R2_cnn':>8}"
                 f"{'rel_med':>9}{'cov68':>7}{'cov95':>7}{'sigma':>10}"
                 f"{'c68cal':>8}{'c95cal':>8}")
    for row in rows:
        lines.append(f"{row['member']:<14}{row['region']:<7}{row['r2']:>8.4f}"
                     f"{row['r2_cnn']:>8.4f}"
                     f"{row.get('rel_median', float('nan')):>9.3f}"
                     f"{row['cov68']:>7.3f}{row['cov95']:>7.3f}"
                     f"{row['mean_sigma']:>10.3e}"
                     f"{row['cov68_cal']:>8.3f}{row['cov95_cal']:>8.3f}")
    body = '\n'.join(lines)
    (outdir / 'summary.md').write_text(body + '\n')
    print(body)
    if not args.no_mail:
        try:
            PENDING.mkdir(parents=True, exist_ok=True)
            p = PENDING / f'evalgp_{int(time.time())}_{os.getpid()}.mail'
            p.write_text(f'To: sanaamz@mit.edu\nSubject: [QG][LANDED][sgs] '
                         f'{run_name} CNN+residual-GP per-member eval\n\n'
                         f'{body}\n\nCSV+figures: {outdir}\n')
            print(f'[eval-gp] mail spooled: {p}')
        except OSError as e:
            print(f'[eval-gp] mail spool failed ({e})')


if __name__ == '__main__':
    main()
