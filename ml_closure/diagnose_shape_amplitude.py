"""
Shape-vs-amplitude decomposition of a CNN-only Pi_FF checkpoint (Sanaa
question 2026-07-22: "is it the shape that is mostly wrong, or the amplitude,
or both?"). PER MEMBER, never pooled.

Two exact decompositions over the val split:

1. MURPHY (per frame, per region near/wake, medians over frames):
       MSE = bias^2 + (sigma_p - sigma_t)^2 + 2 sigma_p sigma_t (1 - rho)
   The three terms ARE bias / AMPLITUDE error / SHAPE error and sum exactly
   to the measured MSE. Also reported: amplitude ratio sigma_p/sigma_t and
   pattern correlation rho.

2. SPECTRAL (pooled over frames, full periodic field, radial shells):
       amp_ratio(k) = sqrt(S_pp(k) / S_tt(k))         [amplitude per scale]
       coherence(k) = Re S_pt(k) / sqrt(S_pp S_tt)    [shape per scale]
   S_ab(k) = sum over shell of A(k) conj(B(k)), accumulated f64 over frames.
   Localizes WHERE (in scale) shape is lost vs merely damped.

Outputs per member: one 3-panel figure + rows in shape_amplitude.csv +
printed table; spools the table as [QG][LANDED][sgs] mail.
CPU-friendly (FFT2 512^2 x ~45 frames x 5 members).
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

from dataset_piff import load_conf, build_runs, split_frames, _f
from model_cnn import PiffCNN

HERE = Path(__file__).resolve().parent
PENDING = Path(os.environ.get(
    'QG_PENDING_MAIL',
    '/gdata/projects/ml_scope/Closure_modeling/QG-closure/reporting/pending_mail'))


def murphy(p, t):
    """Exact MSE decomposition on 1-D pixel arrays. Returns dict; terms sum
    to mse to round-off (asserted by the caller's self-check)."""
    bias = float(p.mean() - t.mean())
    sp, st = float(p.std()), float(t.std())
    rho = float(np.corrcoef(p, t)[0, 1]) if p.size > 1 else np.nan
    mse = float(((p - t) ** 2).mean())
    return {'mse': mse, 'bias2': bias * bias, 'amp': (sp - st) ** 2,
            'shape': 2.0 * sp * st * (1.0 - rho),
            'amp_ratio': sp / st if st > 0 else np.nan, 'rho': rho}


def main():
    ap = argparse.ArgumentParser(description="shape vs amplitude decomposition")
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', default='val', choices=['val', 'train'])
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--no-mail', action='store_true')
    ap.add_argument('--pred-filter', default='none',
                    help='"+"-chain from eval_cnn.PRED_FILTERS applied to the '
                         'PREDICTION before Murphy + spectra (filter-ablation '
                         'study, Sanaa 2026-08-01). Default none = legacy '
                         'bit-identical path. Output dir gets a '
                         '_predfilter_<chain> suffix.')
    args = ap.parse_args()
    filt_fns = []
    if args.pred_filter != 'none':
        from eval_cnn import PRED_FILTERS
        for fn in args.pred_filter.split('+'):
            if fn not in PRED_FILTERS:
                raise SystemExit(f'unknown pred-filter stage {fn!r}')
            filt_fns.append(PRED_FILTERS[fn])

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    run_name = Path(args.ckpt).resolve().parent.name
    split_D = _f(conf['data'].get('eval_split_D', 1.25))
    dc = conf['data']

    # GP-residual ckpts store the CNN under 'cnn' (+ 'gp'/'lik'). These
    # spectra are of the deterministic mean field; the CNN base is the right
    # object here, and the GP's per-pixel residual + sigma stay the business
    # of eval_residual_gp (Sanaa 2026-08-01: gpres eval plots).
    is_gp = 'model' not in ck and 'cnn' in ck
    model = PiffCNN(conf).to(args.device)
    model.load_state_dict(ck['cnn'] if is_gp else ck['model'])
    model.eval()
    if is_gp:
        print('[shape_amplitude] GP-residual ckpt: spectra of the CNN BASE '
              'mean (GP residual not added -- eval_residual_gp reports the '
              'corrected mean + sigma)', flush=True)
    runs = build_runs(conf)

    outdir = Path(args.outdir) if args.outdir else (
        HERE / 'results' / 'flow_past_cylinder' / run_name /
        ('shape_amplitude' if args.pred_filter == 'none'
         else f'shape_amplitude_predfilter_{args.pred_filter}'))
    outdir.mkdir(parents=True, exist_ok=True)

    frames_by_run = {}
    for ri, fi in split_frames(runs, args.split, conf):
        frames_by_run.setdefault(ri, []).append(fi)

    rows, lines = [], []
    for ri, frames in sorted(frames_by_run.items()):
        r = runs[ri]
        near_m = r.valid & (r.sdf <= split_D * r.D)
        xs = (np.arange(r.Nx) + 0.5) * r.dx
        ys = (np.arange(r.Ny) + 0.5) * r.dy
        wake_m = (r.valid
                  & (xs[None, :] >= r.x_c + _f(dc['wake_x_lo_D']) * r.D)
                  & (xs[None, :] <= r.x_c + _f(dc['wake_x_hi_D']) * r.D)
                  & (np.abs(ys[:, None] - r.y_c) <= _f(dc['wake_y_half_D']) * r.D))

        per_frame = {'near': [], 'wake': []}
        # spectral accumulators (f64), radial integer shells to N/2
        nsh = min(r.Ny, r.Nx) // 2
        ky = np.fft.fftfreq(r.Ny) * r.Ny
        kx = np.fft.fftfreq(r.Nx) * r.Nx
        kmag = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        shell = np.minimum(kmag.astype(np.int64), nsh)
        S_pp = np.zeros(nsh + 1); S_tt = np.zeros(nsh + 1); S_pt = np.zeros(nsh + 1)
        S_pp_raw = np.zeros(nsh + 1)   # A1: UNMASKED pred spectrum (kept —
        #                                the online solver receives the haze)
        S_pt_raw = np.zeros(nsh + 1)   # proof-check F3: UNMASKED cross-
        # spectrum — the dead-px mask injects sharp edges the truth lacks,
        # ringing the masked coherence/amp at high k; the raw companion is
        # the control that separates mask artifact from genuine shape loss

        # A1 (Sanaa order 2026-07-27): dead pixel = |truth| < 1e-3 * member
        # WAKE rms (truth never exactly 0 in float). The PREDICTION is zeroed
        # there before spectra + Murphy so the plots are not polluted by the
        # NN's far-field haze; truth untouched. PLOTTING/diagnostic choice
        # only — never applied to online predictions, training or eval tables.
        _s2 = _n = 0.0
        for fi in frames:
            U_ = _f(r.U_snap[fi])
            tw = r.pi[fi][wake_m].astype(np.float64) * (r.D ** 2 / U_ ** 2)
            _s2 += float((tw ** 2).sum()); _n += tw.size
        wake_rms = float(np.sqrt(_s2 / max(_n, 1)))
        dead_thr = 1.0e-3 * wake_rms
        dead_fracs = []

        for fi in frames:
            x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                r.full_frame(fi)
            with torch.no_grad():
                pred = model.predict_physical(
                    x[None].to(args.device), zeta[None].to(args.device),
                    zeta_dot[None].to(args.device) if model.use_zeta_dot else None,
                    lap_pl[None].to(args.device) if getattr(model, 'use_lap_input', False) else None,
                    psi_pl[None].to(args.device) if getattr(model, 'use_psi_input', False) else None,
                    reg_pl[None].to(args.device) if reg_pl is not None else None,
                    sigc_pl[None].to(args.device) if sigc_pl is not None else None
                )[0].cpu().numpy().astype(np.float64)
            for _f_fn in filt_fns:          # filter-ablation chain (pred only)
                pred = _f_fn(pred)
            t = y.numpy().astype(np.float64)
            dead = np.abs(t) < dead_thr
            dead_fracs.append(float(dead.mean()))
            pred_m = np.where(dead, 0.0, pred)     # A1 masked pair (t untouched)
            for key, sel in (('near', near_m), ('wake', wake_m)):
                per_frame[key].append(murphy(pred_m[sel], t[sel]))
            P = np.fft.fft2(pred_m); T = np.fft.fft2(t)  # population: A1 dead-mask + raw pair both labeled (L001 waiver)
            Praw = np.fft.fft2(pred)  # population: A1 dead-mask + raw pair both labeled (L001 waiver)
            S_pp += np.bincount(shell.ravel(), weights=np.abs(P.ravel()) ** 2,
                                minlength=nsh + 1)
            S_pp_raw += np.bincount(shell.ravel(),
                                    weights=np.abs(Praw.ravel()) ** 2,
                                    minlength=nsh + 1)
            S_tt += np.bincount(shell.ravel(), weights=np.abs(T.ravel()) ** 2,
                                minlength=nsh + 1)
            S_pt += np.bincount(shell.ravel(),
                                weights=(P * np.conj(T)).real.ravel(),
                                minlength=nsh + 1)
            S_pt_raw += np.bincount(shell.ravel(),
                                    weights=(Praw * np.conj(T)).real.ravel(),
                                    minlength=nsh + 1)

        # self-check (verify-before-reporting): terms sum to mse per frame
        for key in ('near', 'wake'):
            for d in per_frame[key]:
                assert abs(d['bias2'] + d['amp'] + d['shape'] - d['mse']) \
                    <= 1e-9 * max(d['mse'], 1e-30), 'murphy terms do not sum'

        for key in ('near', 'wake'):
            med = {q: float(np.median([d[q] for d in per_frame[key]]))
                   for q in ('mse', 'bias2', 'amp', 'shape', 'amp_ratio', 'rho')}
            tot = max(med['bias2'] + med['amp'] + med['shape'], 1e-30)
            rows.append({'member': r.name, 'region': key, **med,
                         'share_bias': med['bias2'] / tot,
                         'share_amp': med['amp'] / tot,
                         'share_shape': med['shape'] / tot,
                         'dead_thr': dead_thr,
                         'dead_frac': float(np.mean(dead_fracs))})

        with np.errstate(invalid='ignore', divide='ignore'):
            amp_k = np.sqrt(S_pp / S_tt)
            coh_k = S_pt / np.sqrt(S_pp * S_tt)
            amp_k_raw = np.sqrt(S_pp_raw / S_tt)
            coh_k_raw = S_pt_raw / np.sqrt(S_pp_raw * S_tt)
        dead_frac = float(np.mean(dead_fracs))
        np.savez(outdir / f'spectral_{r.name}.npz', amp_ratio_k=amp_k,
                 coherence_k=coh_k, S_pp=S_pp, S_tt=S_tt, S_pt=S_pt,
                 S_pp_raw=S_pp_raw, S_pt_raw=S_pt_raw,
                 amp_ratio_k_raw=amp_k_raw, coherence_k_raw=coh_k_raw,
                 dead_thr=dead_thr, dead_frac=dead_frac)

        fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
        ax = axs[0]
        for key, col in (('near', 'tab:red'), ('wake', 'tab:blue')):
            d = [q for q in rows if q['member'] == r.name and q['region'] == key][0]
            ax.bar([f'bias\n{key}', f'amp\n{key}', f'shape\n{key}'],
                   [d['share_bias'], d['share_amp'], d['share_shape']],
                   color=col, alpha=0.6)
        ax.set_title('MSE share: bias / amplitude / shape', fontsize=9)
        ax.grid(alpha=0.3, axis='y')
        ax = axs[1]
        k = np.arange(nsh + 1)
        ax.loglog(k[1:], S_tt[1:] / len(frames), 'k-', label=r'$E_{truth}(k)$')
        ax.loglog(k[1:], S_pp[1:] / len(frames), 'r--',
                  label=r'$E_{pred}(k)$ [dead-px masked]')
        # A1: unmasked curve KEPT — the online solver receives the haze, so
        # the raw low-k curve remains the honest guard
        ax.loglog(k[1:], S_pp_raw[1:] / len(frames), 'r:', alpha=0.6,
                  label=r'$E_{pred}(k)$ unmasked')
        ax.set_xlabel('k shell'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.set_title('spectra (pooled frames)', fontsize=9)
        ax = axs[2]
        ax.semilogx(k[1:], coh_k[1:], 'b-', label='coherence (shape)')
        ax.semilogx(k[1:], amp_k[1:], 'r--', label='amp ratio')
        # F3: unmasked companions — where masked and raw curves diverge, the
        # divergence is the dead-px mask's own spectral footprint, not physics
        ax.semilogx(k[1:], coh_k_raw[1:], 'b:', alpha=0.5,
                    label='coherence unmasked')
        ax.semilogx(k[1:], amp_k_raw[1:], 'r:', alpha=0.5,
                    label='amp ratio unmasked')
        ax.axhline(1.0, color='k', lw=0.5)
        ax.set_ylim(-0.1, 1.5); ax.set_xlabel('k shell')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.set_title('per-scale: shape vs amplitude', fontsize=9)
        fig.suptitle(
            f'{r.name}  shape-vs-amplitude  {run_name}  [dead-px masked: '
            f'|truth|<{dead_thr:.2e} ({100 * dead_frac:.0f}% of px)]',
            fontsize=10)
        fig.tight_layout()
        fig.savefig(outdir / f'shape_amplitude_{r.name}.png', dpi=140)
        plt.close(fig)

    cols = ['member', 'region', 'rho', 'amp_ratio', 'share_shape', 'share_amp',
            'share_bias', 'mse', 'dead_thr', 'dead_frac']
    with open(outdir / 'shape_amplitude.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow(row)
    lines.append(f'{run_name} — shape vs amplitude ({args.split}; medians '
                 f'over frames) [dead-px masked pred: |truth| < 1e-3 * wake '
                 f'rms per member; unmasked spectrum kept in panels/npz]')
    lines.append(f"{'member':<14}{'region':<7}{'rho':>7}{'amp_ratio':>11}"
                 f"{'shape%':>8}{'amp%':>7}{'bias%':>7}")
    for row in rows:
        lines.append(f"{row['member']:<14}{row['region']:<7}{row['rho']:>7.3f}"
                     f"{row['amp_ratio']:>11.3f}{100 * row['share_shape']:>8.1f}"
                     f"{100 * row['share_amp']:>7.1f}{100 * row['share_bias']:>7.1f}")
    body = '\n'.join(lines)
    (outdir / 'summary.md').write_text(body + '\n')
    print(body)
    if not args.no_mail:
        try:
            PENDING.mkdir(parents=True, exist_ok=True)
            p = PENDING / f'shapeamp_{int(time.time())}_{os.getpid()}.mail'
            p.write_text(f'To: sanaamz@mit.edu\nSubject: [QG][LANDED][sgs] '
                         f'{run_name} shape-vs-amplitude decomposition\n\n'
                         f'{body}\n\nFigures+npz: {outdir}\n')
            print(f'[diag] mail spooled: {p}')
        except OSError as e:
            print(f'[diag] mail spool failed ({e})')


if __name__ == '__main__':
    main()
