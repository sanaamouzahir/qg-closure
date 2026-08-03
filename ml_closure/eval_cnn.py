"""
CNN-only Pi_FF closure evaluation (Sanaa order 2026-07-22). PER-MEMBER, never
pooled (reporting rule 2026-07-22): every metric and every figure is one
member, and the per-pixel relative error is ALWAYS err_pixel / |truth_pixel|
— the pixel's OWN truth, never an averaged denominator.

Per member (val split, full frames):
  - fields_<t>.png: truth Pi*, prediction, error (ONE shared linear scale,
    Sanaa 2026-07-20 ruling), per-pixel |err|/|truth| (log scale), pred-truth
    scatter (correlation panel per the eval-plot convention).
  - rel_err_hist.png: log10 |err|/|truth| histogram, near vs far.
  - metrics row (near / far / all): RMSE, R2, median + p90 of |err|/|truth|,
    and frac(|truth| < 1e-3 * member rms) — the context for the relative
    metric where the truth is near zero.
Writes metrics_by_member.csv + summary.md; spools the table as a
[QG][LANDED][sgs] mail (diagnostics-table convention).
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from dataset_piff import load_conf, build_runs, split_frames, _f
from model_cnn import PiffCNN

HERE = Path(__file__).resolve().parent
PENDING = Path(os.environ.get(
    'QG_PENDING_MAIL',
    '/gdata/projects/ml_scope/Closure_modeling/QG-closure/reporting/pending_mail'))

try:
    from member_naming import member_stamp, member_dirname, geometry_name
except ImportError:                       # keep the tool usable off-branch
    member_stamp = None


def _stamp(r, siblings):
    if member_stamp is None:
        return r.name
    try:
        return member_stamp(r.name, re_lo=float(r.Re_snap.min()),
                            re_hi=float(r.Re_snap.max()), siblings=siblings)
    except Exception:
        return r.name


def _dirname(r, siblings):
    if member_stamp is None:
        return r.name
    try:
        return member_dirname(r.name, plain=True, siblings=siblings)
    except Exception:
        return r.name


def _imshow(ax, fld, title, vmin, vmax, cmap='seismic', norm=None):
    # interpolation='nearest' (proof-check F1): the seam guard looks for a
    # ~1-px sigma_loc discontinuity at region borders — gaussian imshow
    # interpolation blurs exactly that out of the field panels
    im = ax.imshow(fld, origin='lower', cmap=cmap, norm=norm,
                   **({} if norm else {'vmin': vmin, 'vmax': vmax}),
                   aspect='equal', interpolation='nearest')
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


def ylp75_taper(field, lo=0.70, hi=0.80):
    """Global y-spectral cosine taper matching the ylp75 target build's gain:
    1 below lo*kN, 0 above hi*kN, cosine in between (build_ynotch_variant
    docstring: 'cut of k_y >= 0.75 k_Nyquist, cosine taper 0.70-0.80'). The
    build applied it only inside the quiescent band; globally on the TRUTH it
    is a measured near-no-op (printed per member)."""
    Ny = field.shape[0]
    fy = np.abs(np.fft.fftfreq(Ny) * Ny) / (Ny / 2.0)
    g = np.where(fy <= lo, 1.0,
                 np.where(fy >= hi, 0.0,
                          0.5 * (1.0 + np.cos(np.pi * (fy - lo) / (hi - lo)))))
    F = np.fft.fft(field, axis=0)  # population: filter operator, full-field by definition (L001 waiver)
    return np.fft.ifft(F * g[:, None], axis=0).real


def iso_taper(field, lo=0.85, hi=0.95):
    """A2 (Sanaa order 2026-07-27): mild ISOTROPIC cosine taper on the last
    radial shells — gain 1 below lo*k_Nyquist, 0 above hi*k_Nyquist. Kills the
    prediction's grid-scale spectral uptick, which SURVIVES ylp75 because that
    taper is k_y-only (pile-up risk online: Stoffer/Maulik failure mode).
    Post-processing only — never applied to targets or training. The removed
    TRUTH energy fraction is measured and printed per member exactly like the
    ylp75 line (must be << 1)."""
    Ny, Nx = field.shape
    fy = np.abs(np.fft.fftfreq(Ny) * Ny) / (Ny / 2.0)
    fx = np.abs(np.fft.fftfreq(Nx) * Nx) / (Nx / 2.0)
    km = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    g = np.where(km <= lo, 1.0,
                 np.where(km >= hi, 0.0,
                          0.5 * (1.0 + np.cos(np.pi * (km - lo) / (hi - lo)))))
    return np.fft.ifft2(np.fft.fft2(field) * g).real  # population: filter operator, full-field by definition (L001 waiver)


def lowk_taper(field, k1=6.0, k2=12.0, kill_k0=True):
    """ORDER H3 (Sanaa 2026-07-28, supersedes 'low-k projection stays OFF'):
    isotropic LOW-k cosine kill on the PREDICTION — gain 0 for radial shells
    k <= k1, cosine ramp up to 1 at k2, 1 above (k in integer mode units).
    Removes the loss-invisible large-scale haze (smooth ~1e-2 background
    where the true closure is ~0; sigma_loc makes it ~free in standardized
    space, so the remedy is post-processing, never a training change).
    kill_k0: include the mean in the kill band ONLY if the member's H2a gate
    says |<Pi_truth>| is negligible (< 1e-3 x wake RMS); else the band starts
    at k=1 and the mean is untouched. Composable with ylp75 + iso: the
    delivered closure is band-limited to the demonstrated-skill range."""
    ny, nx = field.shape
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.fftfreq(nx) * nx
    km = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    g = np.where(km <= k1, 0.0,
                 np.where(km >= k2, 1.0,
                          0.5 * (1.0 - np.cos(np.pi * (km - k1) / (k2 - k1)))))
    if not kill_k0:
        g[0, 0] = 1.0
    return np.fft.ifft2(np.fft.fft2(field) * g).real  # population: filter operator, full-field by definition (L001 waiver)


def soldlz_mask(field):
    """Solver-consistency dealias of the PREDICTION (Sanaa 2026-07-30,
    pre-registered): the EXACT alias mask the solver applies to its source —
    zero |k| > sqrt(2)*(2/3)*min(kNx, kNy), radial, sharp (matching
    derivative.py's in-place zeroing). Candidate REPLACEMENT for the A2 iso
    taper (0.85-0.95 kN) after the Pi'-retrain verdict: if the network,
    like the raw Jacobian of coarse fields, aliases above the solver cut,
    this mask is the consistent remedy everywhere; if the retrain shows
    clean 120-128 content, neither is needed. Until the verdict the ladder
    chain keeps iso."""
    ny, nx = field.shape
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.fftfreq(nx) * nx
    km = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    kcut = np.sqrt(2.0) * (2.0 / 3.0) * min(ny // 2, nx // 2)
    g = (km <= kcut).astype(np.float64)
    return np.fft.ifft2(np.fft.fft2(field) * g).real  # population: filter operator, full-field by definition (L001 waiver)


def sol23_mask(field):
    """STRICT 2/3 dealias of the PREDICTION (Sanaa 2026-08-01, filter-
    ablation study): radial sharp cut at (2/3)*min(kNy,kNx) = shell 171 on
    the 512^2 grid -- the per-axis-2/3-box-INSCRIBED radius, vs soldlz's
    circumscribed sqrt(2)*(2/3) = 241. Removes the whole 171-256 annulus
    where the prediction's white-noise floor lives (the near-body halo),
    which NO other stage touches below 218."""
    ny, nx = field.shape
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.fftfreq(nx) * nx
    km = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    kcut = (2.0 / 3.0) * min(ny // 2, nx // 2)
    g = (km <= kcut).astype(np.float64)
    return np.fft.ifft2(np.fft.fft2(field) * g).real  # population: filter operator, full-field by definition (L001 waiver)


PRED_FILTERS = {'ylp75': ylp75_taper, 'iso': iso_taper, 'lowk': lowk_taper,
                'soldlz': soldlz_mask, 'sol23': sol23_mask}


def main():
    ap = argparse.ArgumentParser(description="per-member eval of a CNN-only ckpt")
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', default=None,
                    help='override the ckpt-recorded config (e.g. other members)')
    ap.add_argument('--split', default='val', choices=['val', 'train'])
    ap.add_argument('--outdir', default=None,
                    help='default results/<geometry>/<run-name>/evaluation')
    ap.add_argument('--eval-split-D', type=float, default=None)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--pred-filter', default='none',
                    help='"+"-chain of filters applied to the PREDICTION (the '
                         'truth targets already carry the build-time filter); '
                         'stages from {ylp75, iso, lowk}, e.g. ylp75+iso+lowk. '
                         'lowk = ORDER H3 haze kill (k<=k1 zeroed, cosine to '
                         'k2; k0 kept unless the H2a gate clears it). ylp75: '
                         'the target-variant ky cosine taper 0.70-0.80 kNyq; '
                         'iso: isotropic last-shell taper 0.85-0.95 kNyquist '
                         '(A2 2026-07-27, kills the grid-scale uptick that '
                         'survives the ky-only ylp75). Composable with "+". '
                         'Each filter\'s removed-TRUTH-energy fraction is '
                         'printed per member (must be << 1, the proof the '
                         'comparison space is clean).')
    ap.add_argument('--lowk-k1', type=float, default=6.0,
                    help='H3: last fully-killed radial shell of the lowk '
                         'stage (mode units)')
    ap.add_argument('--lowk-k2', type=float, default=12.0,
                    help='H3: first fully-passed shell (cosine ramp k1..k2); '
                         'tune so removed TRUTH energy stays << 1 (H2b)')
    ap.add_argument('--rel-floor', type=float, default=1.0e-2,
                    help='|truth| below this (Pi* units): the error-%% map '
                         'shows 0 there (no divide-by-tiny blow-ups; Sanaa '
                         '2026-07-22; default 1e-2 per her ruling - mutes '
                         'nodal-line + weak-column ratio artifacts). '
                         'Table stats unaffected.')
    ap.add_argument('--rel-floor-frac', type=float, default=0.25,
                    help='member-RELATIVE map floor (Sanaa ruling 2026-07-22b): '
                         'show error-%% only where |truth| >= frac * wake rms '
                         '(the signal-carrying pixels; the energy-weighted '
                         'analysis showed the rest carries ~1-2%% of Pi^2). '
                         '0 disables -> absolute --rel-floor only.')
    ap.add_argument('--rel-map-vmax', type=float, default=200.0,
                    help='linear color cap of the error-%% map, in percent')
    ap.add_argument('--no-mail', action='store_true')
    args = ap.parse_args()
    if args.pred_filter != 'none':
        bad = [fn for fn in args.pred_filter.split('+')
               if fn not in PRED_FILTERS]
        if bad:
            raise SystemExit(f"--pred-filter: unknown stage(s) {bad}; "
                             f"known: {sorted(PRED_FILTERS)}")

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = load_conf(args.config) if args.config else ck['conf']
    if args.config:
        # G4 LOW 2026-07-22: an override conf with a different sdf_clip_D or
        # bin count silently shifts the sdf->sigma_loc mapping the ckpt's
        # recorded profile was built for (or crashes on sig_rms shape). Refuse.
        for sec, key in (('data', 'sdf_clip_D'), ('model', 'sigma_loc_bins')):
            a = _f(conf[sec].get(key, {'sdf_clip_D': 2.0, 'sigma_loc_bins': 24}[key]))
            b = _f(ck['conf'][sec].get(key, {'sdf_clip_D': 2.0, 'sigma_loc_bins': 24}[key]))
            if a != b:
                raise SystemExit(f"--config override {sec}.{key}={a} != ckpt "
                                 f"{b} — the recorded sigma_loc profile would "
                                 f"be misapplied; match the training value")
    run_name = Path(args.ckpt).resolve().parent.name
    split_D = _f(args.eval_split_D if args.eval_split_D is not None
                 else conf['data'].get('eval_split_D', 1.25))

    model = PiffCNN(conf).to(args.device)
    model.load_state_dict(ck['model'])
    model.eval()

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
    nt_by_member = {}            # A3: member -> (net mean, net/rms_truth)
    for ri, frames in sorted(frames_by_run.items()):
        r = runs[ri]
        near_m = r.valid & (r.sdf <= split_D * r.D)
        far_m = r.valid & (r.sdf > split_D * r.D)
        # wake band (2026-07-22): rel-error stats are only meaningful where
        # the truth is alive — outside the wake |Pi|~0 and |err|/|truth|
        # explodes regardless of skill. Same box as the crop sampler.
        dc = conf['data']
        xs = (np.arange(r.Nx) + 0.5) * r.dx
        ys = (np.arange(r.Ny) + 0.5) * r.dy
        wake_m = (r.valid
                  & (xs[None, :] >= r.x_c + _f(dc['wake_x_lo_D']) * r.D)
                  & (xs[None, :] <= r.x_c + _f(dc['wake_x_hi_D']) * r.D)
                  & (np.abs(ys[:, None] - r.y_c) <= _f(dc['wake_y_half_D']) * r.D))
        acc = {k: dict(sse=0.0, sy=0.0, sy2=0.0, n=0)
               for k in ('all', 'near', 'far', 'wake')}
        rel = {'near': [], 'far': [], 'wake': []}
        small = {'near': 0, 'far': 0, 'wake': 0}
        panel = None
        filt_names = ([] if args.pred_filter == 'none'
                      else args.pred_filter.split('+'))
        tt = {fn: [0.0, 0.0] for fn in filt_names}   # per-filter truth loss
        pp = {fn: [0.0, 0.0] for fn in filt_names}   # per-filter PRED loss (H3)
        nt_frames = []   # A3/H4: per-frame net transfer, raw AND filtered
        mid_fi = frames[len(frames) // 2]

        # ORDER H2 gate measurement (per member, precedes the H3 filter):
        # (a) |<Pi_truth>| over the valid domain in wake-RMS units — decides
        #     whether the lowk kill band may include k=0 (the mean);
        # (b) fraction of truth energy in shells k <= lowk_k2 — the bound on
        #     what lowk can cost the TRUTH (must be << 1). Both printed and
        #     recorded in the filter provenance.
        h2 = None
        if 'lowk' in filt_names:
            sum_t = np.float64(0.0); n_t = 0
            s2_wk = np.float64(0.0); n_wk = 0
            e_low = np.float64(0.0); e_tot = np.float64(0.0)
            ky_ = np.fft.fftfreq(r.Ny) * r.Ny
            kx_ = np.fft.fftfreq(r.Nx) * r.Nx
            km_ = np.sqrt(ky_[:, None] ** 2 + kx_[None, :] ** 2)
            low_m = km_ <= args.lowk_k2
            for fi in frames:
                U_ = _f(r.U_snap[fi])
                ts = r.pi[fi].astype(np.float64) * (r.D ** 2 / U_ ** 2)
                sum_t += ts[r.valid].sum(); n_t += int(r.valid.sum())
                s2_wk += (ts[wake_m] ** 2).sum(); n_wk += int(wake_m.sum())
                F = np.abs(np.fft.fft2(ts)) ** 2  # population: filter operator, full-field by definition (L001 waiver)
                e_low += F[low_m].sum(); e_tot += F.sum()
            wake_rms_h2 = float(np.sqrt(s2_wk / max(n_wk, 1)))
            h2 = {'mean_abs_over_wake_rms':
                  float(abs(sum_t / max(n_t, 1)) / max(wake_rms_h2, 1e-300)),
                  'truth_energy_frac_k_le_k2': float(e_low / max(e_tot, 1e-300))}
            h2['kill_k0'] = bool(h2['mean_abs_over_wake_rms'] < 1.0e-3)
            print(f"[H2] {r.name}: |<Pi_truth>|/wake_rms "
                  f"{h2['mean_abs_over_wake_rms']:.3e} -> "
                  f"{'k=0 IN kill band' if h2['kill_k0'] else 'k=0 KEPT'}; "
                  f"truth energy k<={args.lowk_k2:g}: "
                  f"{h2['truth_energy_frac_k_le_k2']:.3e}")

        def filt_fn(fn):
            if fn == 'lowk':
                return lambda a: lowk_taper(a, args.lowk_k1, args.lowk_k2,
                                            h2['kill_k0'])
            return PRED_FILTERS[fn]
        for fi in frames:
            x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                r.full_frame(fi)
            with torch.no_grad():
                pred = model.predict_physical(
                    x[None].to(args.device), zeta[None].to(args.device),
                    zeta_dot[None].to(args.device) if model.use_zeta_dot else None,
                    lap_pl[None].to(args.device) if model.use_lap_input else None,
                    psi_pl[None].to(args.device)
                    if getattr(model, 'use_psi_input', False) else None,
                    reg_pl[None].to(args.device) if reg_pl is not None else None,
                    sigc_pl[None].to(args.device) if sigc_pl is not None else None
                )[0].cpu().numpy().astype(np.float64)
            y = y.numpy().astype(np.float64)
            pred_raw = pred.copy()       # H4: A3 runs on raw AND filtered
            for fn in filt_names:
                f = filt_fn(fn)
                ty = f(y)
                tt[fn][0] += float(((y - ty) ** 2).sum())
                tt[fn][1] += float((y ** 2).sum())
                fp = f(pred)
                pp[fn][0] += float(((pred - fp) ** 2).sum())
                pp[fn][1] += float((pred ** 2).sum())
                pred = fp
            err = pred - y
            # A3 + ORDER H4 (2026-07-28, supersedes 'projection stays OFF'):
            # net transfer <pred>-<truth> over the valid domain, per frame,
            # on BOTH the raw and the filter-chain prediction — the
            # raw-vs-filtered delta IS the measured haze injection (paper
            # number). The lowk stage (H3) is the active fix; it only zeroes
            # the mean when the member's H2a gate cleared it.
            nt_frames.append((int(fi), float(r.times[fi]),
                              float(pred_raw[r.valid].mean()
                                    - y[r.valid].mean()),
                              float(pred[r.valid].mean() - y[r.valid].mean())))
            for key, sel in (('all', r.valid), ('near', near_m),
                             ('far', far_m), ('wake', wake_m)):
                e, yy = err[sel], y[sel]
                acc[key]['sse'] += float((e * e).sum())
                acc[key]['sy'] += float(yy.sum())
                acc[key]['sy2'] += float((yy * yy).sum())
                acc[key]['n'] += int(yy.size)
            for key, sel in (('near', near_m), ('far', far_m),
                             ('wake', wake_m)):
                rel[key].append((np.abs(err[sel]) /
                                 np.abs(y[sel])).astype(np.float32))
            if fi == mid_fi:
                panel = (y, pred, err, float(r.times[fi]))
        rms_y = np.sqrt(acc['all']['sy2'] / acc['all']['n'])
        for key, sel in (('near', near_m), ('far', far_m), ('wake', wake_m)):
            # truth-near-zero census for the relative metric (per member)
            tv = np.concatenate([np.abs(r.pi[fi][sel].astype(np.float64))
                                 * (r.D ** 2 / _f(r.U_snap[fi]) ** 2)
                                 for fi in frames])
            small[key] = float((tv < 1.0e-3 * rms_y).mean())

        for fn in filt_names:
            print(f'[filter] {r.name}: global {fn} taper removes '
                  f'{tt[fn][0] / max(tt[fn][1], 1e-300):.3e} of TRUTH energy '
                  f'(must be <<1 for a clean comparison) and '
                  f'{pp[fn][0] / max(pp[fn][1], 1e-300):.3e} of PREDICTION '
                  f'energy' + (' (H3: the haze)' if fn == 'lowk' else ''))
        ntr = np.array([v for _, _, v, _ in nt_frames])
        ntf = np.array([v for _, _, _, v in nt_frames])
        print(f'[net-transfer] {r.name}: RAW <pred>-<truth> mean '
              f'{ntr.mean():+.3e} median {np.median(ntr):+.3e} '
              f'max|.| {np.abs(ntr).max():.3e} '
              f'(/rms_truth {ntr.mean() / max(rms_y, 1e-300):+.3e})')
        if filt_names:
            print(f'[net-transfer] {r.name}: FILTERED ({args.pred_filter}) '
                  f'mean {ntf.mean():+.3e} '
                  f'(/rms_truth {ntf.mean() / max(rms_y, 1e-300):+.3e}); '
                  f'raw-filtered delta {ntr.mean() - ntf.mean():+.3e} '
                  f'= measured haze injection (H4)')
        nt_by_member[r.name] = (float(ntr.mean()),
                                float(ntr.mean() / max(rms_y, 1e-300)),
                                float(ntf.mean()),
                                float(ntf.mean() / max(rms_y, 1e-300)))
        with open(outdir / f'net_transfer_{r.name}.csv', 'w', newline='') as f:
            wnt = csv.writer(f)
            wnt.writerow(['frame', 't', 'net_transfer_raw',
                          'net_transfer_filtered', 'haze_injection',
                          'net_raw_over_rms_truth', 'net_filt_over_rms_truth'])
            for fi_, t_, vr_, vf_ in nt_frames:
                wnt.writerow([fi_, t_, vr_, vf_, vr_ - vf_,
                              vr_ / max(rms_y, 1e-300),
                              vf_ / max(rms_y, 1e-300)])
        # H4: chain composition + parameters recorded in the eval dir (same
        # discipline as the ylp75 provenance line)
        prov = {'member': r.name, 'pred_filter_chain': args.pred_filter,
                'lowk_k1': float(args.lowk_k1), 'lowk_k2': float(args.lowk_k2),
                'h2_gate': h2,
                'h2_caveat': ('full-field fft2 over a non-periodic '
                              'body/sponge domain — absolute shell-energy '
                              'fractions carry spectral-leakage bias '
                              '(symmetric pred/truth ratios unaffected)'),
                'removed_truth_energy_frac':
                    {fn: tt[fn][0] / max(tt[fn][1], 1e-300)
                     for fn in filt_names},
                'removed_pred_energy_frac':
                    {fn: pp[fn][0] / max(pp[fn][1], 1e-300)
                     for fn in filt_names}}
        with open(outdir / f'filter_provenance_{r.name}.json', 'w') as f:
            json.dump(prov, f, indent=1)
        stamp = _stamp(r, siblings)
        mdir = outdir / _dirname(r, siblings)
        mdir.mkdir(parents=True, exist_ok=True)
        for key in ('all', 'near', 'far', 'wake'):
            a = acc[key]
            var = a['sy2'] / a['n'] - (a['sy'] / a['n']) ** 2
            row = {'member': r.name, 'region': key, 'n_pixels': a['n'],
                   'rmse': float(np.sqrt(a['sse'] / a['n'])),
                   'r2': float(1.0 - (a['sse'] / a['n']) / max(var, 1e-30))}
            if key in rel:
                rv = np.concatenate(rel[key])
                # stats over FINITE ratios only (G4 MEDIUM 2026-07-22: exact-
                # zero truth pixels make |err|/|truth| = inf and np.percentile
                # then returns NaN, corrupting the mailed table). The dropped
                # fraction is reported, and frac_truth_lt_1e3rms carries the
                # near-zero-truth context.
                fin = np.isfinite(rv)
                rvf = rv[fin]
                row.update(rel_median=float(np.median(rvf)),
                           rel_p90=float(np.percentile(rvf, 90)),
                           frac_rel_nonfinite=float(1.0 - fin.mean()),
                           frac_truth_lt_1e3rms=small[key])
            rows.append(row)

        # ---- figures ------------------------------------------------------ #
        y, pred, err, t = panel
        vm = float(np.percentile(np.abs(y[r.valid]), 99.5))
        # error-%% map: LINEAR scale, zero where the truth is below the floor
        # (Sanaa 2026-07-22: log scale + near-zero-truth blow-ups made the
        # map unreadable). Table stats elsewhere are untouched by the floor.
        at = np.abs(y)
        rms_wake = float(np.sqrt(acc['wake']['sy2'] / max(acc['wake']['n'], 1)))
        floor_eff = max(args.rel_floor, args.rel_floor_frac * rms_wake)
        shown = float((at[wake_m] >= floor_eff).mean())
        relmap = np.where(at >= floor_eff,
                          100.0 * np.abs(err) / np.maximum(at, floor_eff),
                          0.0)
        relmap[~r.valid] = np.nan
        for f in (y, pred, err):
            f[~r.valid] = np.nan
        fig, axs = plt.subplots(2, 3, figsize=(16, 9))
        _imshow(axs[0, 0], y, r'truth $\Pi_{FF}^*$', -vm, vm)
        _imshow(axs[0, 1], pred, r'prediction $\hat\Pi_{FF}^*$', -vm, vm)
        _imshow(axs[0, 2], err, r'error $\hat\Pi-\Pi$ (same scale)', -vm, vm)
        _imshow(axs[1, 0], relmap,
                r'per-pixel error % ($100\,|\hat\Pi-\Pi|/|\Pi|$; '
                r'signal pixels only, $|\Pi|\geq$' + f'{floor_eff:.2f}'
                + f' = {100 * shown:.0f}% of wake px)',
                0.0, args.rel_map_vmax, cmap='viridis')
        ax = axs[1, 1]
        sel = r.valid.copy()
        idx = np.flatnonzero(sel.ravel())
        sub = np.random.default_rng(0).choice(idx, size=min(20000, idx.size),
                                              replace=False)
        yt, yp = y.ravel()[sub], pred.ravel()[sub]
        ax.plot(yt, yp, '.', ms=1, alpha=0.3)
        lim = vm
        ax.plot([-lim, lim], [-lim, lim], 'k-', lw=0.8)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel(r'$\Pi_{FF}^*$'); ax.set_ylabel(r'$\hat\Pi_{FF}^*$')
        cc = np.corrcoef(yt, yp)[0, 1]
        ax.set_title(f'scatter (corr {cc:.3f})', fontsize=9)
        ax.grid(alpha=0.3)
        ax = axs[1, 2]
        for key, col in (('near', 'tab:red'), ('far', 'tab:blue')):
            rv = np.concatenate(rel[key])
            rv = rv[np.isfinite(rv) & (rv > 0)]
            ax.hist(np.log10(rv), bins=80, histtype='step', density=True,
                    color=col, label=f'{key} (med {np.median(rv):.2f})')
        ax.set_xlabel(r'$\log_{10}\,|\hat\Pi-\Pi|/|\Pi|$')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.set_title('per-pixel relative error', fontsize=9)
        # REGION-SEAM GUARD, check 1 of the order (Sanaa 2026-07-28):
        # sigma_loc is continuous along each region's binning coordinate but
        # DISCONTINUOUS across region borders — an O(1) jump multiplying the
        # physical prediction. Overlay the borders on every field panel: a
        # seam = a visible line artifact along the border. If seen ->
        # partition-of-unity blending (cosine, ~bin width), SAME field in
        # loss + eval + online, blend recorded in the manifest.
        seam_check = bool(getattr(model, 'use_region_sigma', False))
        if seam_check:
            bcols = [((r.x_c + b * r.D) / r.dx - 0.5)
                     for b in r.region_bounds]
            for ax in (axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0]):
                for c0 in bcols:
                    ax.axvline(c0, color='k', lw=0.6, ls='--', alpha=0.7)
        note = ('   [RAW prediction — no filter chain]'
                if args.pred_filter == 'none'
                else f'   [pred {args.pred_filter}-filtered]')
        if seam_check:
            note += '   [region borders dashed]'
        fig.suptitle(f'{stamp}   t={t:.2f}   {run_name}{note}', fontsize=11)
        fig.tight_layout()
        fig.savefig(mdir / f'fields_t{t:.1f}.png', dpi=140)
        plt.close(fig)

        # REGION-SEAM GUARD, check 2: 1-D transects of prediction and truth
        # crossing every region border (centerline + off-body line). A
        # sigma_loc seam shows as a jump in the PREDICTION at a border with
        # no matching jump in the truth.
        if seam_check:
            jc = int(round(r.y_c / r.dy - 0.5))            # centerline row
            # off-body row: y_c + 2D, flipped to y_c - 2D if it overruns the
            # domain (cape: y_c near the top; a modulo would wrap the
            # transect to the opposite wall — closure-reviewer F2)
            yo = r.y_c + 2.0 * r.D
            if yo >= r.Ny * r.dy:
                yo = r.y_c - 2.0 * r.D
            jo = min(max(int(round(yo / r.dy - 0.5)), 0), r.Ny - 1)
            xs_D = ((np.arange(r.Nx) + 0.5) * r.dx - r.x_c) / r.D
            figt, axt = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
            off_lab = ('off-body y=y_c+2D' if yo > r.y_c
                       else 'off-body y=y_c-2D')
            for ax2, j, lab in ((axt[0], jc, 'centerline y=y_c'),
                                (axt[1], jo, off_lab)):
                yy_t = np.where(r.valid[j], y[j], np.nan)
                yy_p = np.where(r.valid[j], pred[j], np.nan)
                ax2.plot(xs_D, yy_t, lw=0.9, label='truth')
                ax2.plot(xs_D, yy_p, lw=0.9, label='prediction')
                for b in r.region_bounds:
                    ax2.axvline(b, color='k', lw=0.7, ls='--', alpha=0.8)
                ax2.set_ylabel(r'$\Pi_{FF}^*$')
                ax2.set_title(f'{lab} — dashed: region borders '
                              f'{r.region_bounds} (x/D)', fontsize=9)
                ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
            axt[1].set_xlabel('x/D (obstacle units)')
            figt.suptitle(f'{stamp}  region-seam transects  t={t:.2f}  '
                          f'{run_name}', fontsize=11)
            figt.tight_layout()
            figt.savefig(mdir / f'seam_transects_t{t:.1f}.png', dpi=140)
            plt.close(figt)
        print(f'[eval] {r.name}: ' + '  '.join(
            f"{q['region']} R2 {q['r2']:.4f} relmed "
            f"{q.get('rel_median', float('nan')):.3f}"
            for q in rows[-4:]))

    # ---- table + mail ----------------------------------------------------- #
    cols = ['member', 'region', 'n_pixels', 'rmse', 'r2', 'rel_median',
            'rel_p90', 'frac_rel_nonfinite', 'frac_truth_lt_1e3rms',
            'net_transfer_mean', 'net_transfer_over_rms',
            'net_transfer_filtered_mean', 'net_transfer_filtered_over_rms']
    with open(outdir / 'metrics_by_member.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            if row['region'] == 'all' and row['member'] in nt_by_member:
                nt4 = nt_by_member[row['member']]
                row = dict(row,
                           net_transfer_mean=nt4[0],
                           net_transfer_over_rms=nt4[1],
                           net_transfer_filtered_mean=nt4[2],
                           net_transfer_filtered_over_rms=nt4[3])
            w.writerow({c: row.get(c, '') for c in cols})
    lines = [f'{run_name} — per-member eval ({args.split} split, '
             f'near/far at {split_D}D)', '']
    hdr = f"{'member':<14}{'region':<7}{'R2':>8}{'RMSE':>11}{'rel_med':>9}{'rel_p90':>9}"
    lines.append(hdr)
    for row in rows:
        lines.append(f"{row['member']:<14}{row['region']:<7}{row['r2']:>8.4f}"
                     f"{row['rmse']:>11.3e}"
                     f"{row.get('rel_median', float('nan')):>9.3f}"
                     f"{row.get('rel_p90', float('nan')):>9.3f}")
    body = '\n'.join(lines)
    (outdir / 'summary.md').write_text(body + '\n')
    print(body)
    if not args.no_mail:
        try:
            PENDING.mkdir(parents=True, exist_ok=True)
            p = PENDING / f'evalcnn_{int(time.time())}_{os.getpid()}.mail'
            p.write_text(f'To: sanaamz@mit.edu\n'
                         f'Subject: [QG][LANDED][sgs] {run_name} per-member '
                         f'eval table\n\n{body}\n\nCSV+figures: {outdir}\n')
            print(f'[eval] mail spooled: {p}')
        except OSError as e:
            print(f'[eval] mail spool failed ({e}) — table above is authoritative')


if __name__ == '__main__':
    main()
