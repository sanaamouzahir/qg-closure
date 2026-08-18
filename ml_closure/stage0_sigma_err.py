"""
stage0_sigma_err.py -- per-pixel TOTAL predictive sigma and CNN residual for
the region-heteroscedastic residual-GP checkpoints (paper-figure feed,
Sanaa order 2026-08-18).

WHY THIS SCRIPT EXISTS. stage0_vgp_ood.py reads the aleatoric noise from
`lik.noise` -- correct for homoscedastic checkpoints, but a region
checkpoint's likelihood is a FixedNoiseGaussianLikelihood whose stored
buffer is a UNIT placeholder (1.0), so its rebuilt total sigma is
sqrt(v_GP + 1) ~ 1.03, ~3-4x the checkpoint's own val mean_sigma_std and
noise share 1/(1+v_GP) ~ 0.95 -- the recorded MISMATCH. Here the total
variance is v_GP + sigma_n^2(region, xi) from the checkpoint's FROZEN
noise table via region_noise_table(ck).noise_for_batch (the trainer's own
read, L004), and the consistency check against the ckpt-recorded val
mean_sigma_std (an independently produced number, L003/L008) must land in
the stage0 population band [0.8, 1.25] or nothing here is reportable.

Everything else follows stage0_vgp_ood exactly: production loaders
(load_gp_from_ckpt, replaced_projector, ContextProvider), the residual
from gp_inputs_and_residual (r = y/sigma_loc - pred_std, NONDIM
standardized units -- L002: sigma lives in the same units, so |r| vs
sigma is unit-consistent by construction), population m_train =
RunData.valid (L001), frame window + fallback from frame_indices.

Outputs per checkpoint (--out):
  sigma_err_header.yaml     provenance + consistency check + populations
  sigma_err_binned.npz      exact per-(member, sigma_tot bin) n / sum|r| /
                            sum r^2 over ALL masked pixels of all frames
  sigma_err_pairs.npz       seeded random subsample of (sigma_tot, r)
                            pairs per member (for local median curves)
  map__<member>.npz         per-pixel TIME-accumulated fields for the
                            --map-members: SIGNED mean-over-frames r,
                            mean r^2 (-> RMS), mean sigma_tot, mean
                            v_GP, valid mask, sdf

SNAPSHOT EXTENSION (Sanaa orders 2026-08-18g). With --snap-times the
per-frame dump now also carries, for each snapshot frame:
  snap_sigma_gp     sqrt(v_GP) -- the EPISTEMIC std alone (latent
                    posterior, no noise term), for the epistemic sigma
                    map figures; the stage0_vgp arrays are the same
                    quantity, so the two probes cross-check (L003).
  snap_pred_std     the CNN head output in standardized units.
  snap_ystd         the standardized target y/sigma_loc = r + pred_std.
  snap_sigma_loc    the sigma_loc plane from the trainer's OWN
                    cnn.sigma_loc(x, reg, sigc) read (L004) -- lets the
                    stripe diagnosis rebuild the RAW-units residual
                    r * sigma_loc without a second code path.
Orders 2026-08-18h add two more per-frame snapshot planes:
  snap_mean_gp      the SVGP posterior mean mu at each snapshot frame --
                    the SAME latent-posterior read as the variance
                    (gp(z).mean, pre-likelihood; L004 reuse), for the
                    [r | r_hat_SVGP | sigma_SVGP] figure set.
  snap_sigma_n      sqrt(sigma_n^2(region, xi)) from the frozen noise
                    table read the probe already performs
                    (ntab.noise_for_batch, L004) -- the noise-floor
                    panel of the sigma decomposition figure.
Run FROM ml_closure/ (flat sibling imports), same contract as stage0.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

import gpytorch  # noqa: F401

from ctx_features import ContextProvider
from dataset_piff import build_runs, _f
from metrics import safe_ratio
from model_cnn import PiffCNN
from stage0_vgp_ood import frame_indices
from train_gp_residual import (gp_inputs_and_residual, load_gp_from_ckpt,
                               prior_variance, region_noise_table,
                               replaced_projector)


def main():
    ap = argparse.ArgumentParser(
        description='per-pixel total sigma (frozen noise table) + residual')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', default=None)
    ap.add_argument('--map-members', nargs='+', default=[],
                    help='members whose per-pixel time-accumulated maps '
                         'are written')
    ap.add_argument('--snap-times', type=float, nargs='+', default=[],
                    help='for each map-member, ALSO dump the per-frame '
                         'SNAPSHOT r and sigma_tot fields at the stored '
                         'frames nearest these times (Sanaa 2026-08-18c '
                         'snapshot figure; targets in raw run time)')
    ap.add_argument('--t-lo', type=float, default=None)
    ap.add_argument('--t-hi', type=float, default=None)
    ap.add_argument('--n-frames', type=int, default=40)
    ap.add_argument('--fallback-tail-frac', type=float, default=0.2)
    ap.add_argument('--n-pairs', type=int, default=200000,
                    help='subsampled (sigma, r) pairs per member')
    ap.add_argument('--n-bins', type=int, default=30)
    ap.add_argument('--gp-chunk', type=int, default=65536)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available()
                    else 'cpu')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        raise SystemExit('--labels must match --runs in length')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    dc = conf['data']
    run_name = Path(args.ckpt).resolve().parent.name

    cnn = PiffCNN(conf).to(args.device)
    cnn.load_state_dict(ck['cnn'])
    cnn.eval()
    gp, lik, ctx_meta = load_gp_from_ckpt(ck, args.device)
    rep = replaced_projector(ctx_meta, int(cnn.cnn.out_dim))
    ntab = region_noise_table(ck)
    if ntab is None:
        raise SystemExit('this probe is for region-heteroscedastic '
                         'checkpoints only (no noise_table in ckpt)')
    ntab.assert_frozen('stage0_sigma_err')
    outscale = prior_variance(gp)
    sn2_tab = ntab.table.numpy()
    sn2_lo = float(np.nanmin(np.where(ntab.n_px > 0, sn2_tab, np.nan)))
    sn2_hi = float(np.nanmax(np.where(ntab.n_px > 0, sn2_tab, np.nan)))
    # common sigma_tot bin edges from the checkpoint's own scales: the
    # floor is the quietest filled noise bin (v_GP >= 0), the ceiling the
    # loudest bin plus the kernel prior (v_GP <= outputscale)
    edges = np.linspace(np.sqrt(sn2_lo) * 0.95,
                        np.sqrt(sn2_hi + outscale) * 1.05,
                        args.n_bins + 1)

    t_lo = args.t_lo if args.t_lo is not None else _f(dc['t_val_lo'])
    t_hi = args.t_hi if args.t_hi is not None else _f(dc['t_val_hi'])
    trained_on = [Path(p).name for p in dc['runs']]

    hdr = {'ckpt': str(args.ckpt), 'run_name': run_name,
           'ckpt_epoch': int(ck.get('epoch', -1)),
           'gp_kind': str(ck.get('gp_kind', 'production')),
           'kernel_outputscale': outscale,
           'noise_table': {'shape': list(sn2_tab.shape),
                           'min': sn2_lo, 'max': sn2_hi,
                           'source': 'ck[noise_table] via '
                                     'region_noise_table (frozen, L004)'},
           'window': [t_lo, t_hi], 'n_frames': args.n_frames,
           'sigma_bin_edges': [float(e) for e in edges],
           'residual_units': 'NONDIM standardized (y/sigma_loc - '
                             'pred_std), the GP training target (L002)',
           'population': 'm_train = RunData.valid = (~strip) & (sdf>=0), '
                         'conf-derived from THIS checkpoint (L001)',
           'trained_on': trained_on, 'seed': args.seed}
    print('[s0sig]', json.dumps(hdr, indent=2), flush=True)

    binned = {'edges': edges}
    pairs = {}
    rows = []
    id_sig_sum, id_sig_n = 0.0, 0
    for k, rdir in enumerate(args.runs):
        conf_k = dict(conf)
        conf_k['data'] = dict(dc)
        conf_k['data']['runs'] = [rdir]
        conf_k['data']['per_run_windows'] = None
        conf_k['data']['lomo_holdout'] = None
        r = build_runs(conf_k)[0]
        label = args.labels[k] if args.labels else (
            'ID' if r.name in trained_on else 'OOD')
        fidx, f_all = frame_indices(r.times, t_lo, t_hi, args.n_frames,
                                    args.fallback_tail_frac, r.name)
        want_map = r.name in args.map_members
        # snapshot frames must be part of the frame list the context
        # provider is built on, or the (run, frame) lookup refuses them
        # (observed: job 20697106, frame 77 outside the window) -- a
        # target outside the probe window gets its own (possibly short)
        # ctx window, the provider's stated contract, never a substitute
        fis_snap = []
        if want_map and args.snap_times:
            tt = np.asarray(r.times, float)
            fis_snap = [int(np.argmin(np.abs(tt - T)))
                        for T in args.snap_times]
        f_prov = sorted(set(f_all) | set(fis_snap))
        prov = (ContextProvider.for_member(r, f_prov, conf_k, ctx_meta,
                                           run_key=0)
                if ctx_meta is not None else None)
        m2d = None
        acc = None
        n_b = np.zeros(args.n_bins, np.int64)
        s_absr = np.zeros(args.n_bins, np.float64)
        s_r2 = np.zeros(args.n_bins, np.float64)
        take = max(1, args.n_pairs // len(fidx))
        ps, pr = [], []
        z2_sum, npx_tot = 0.0, 0
        sig_sum = 0.0
        def frame_fields(fi, extras=False):
            """One frame through the trainer's own read: masked-flat r,
            v_GP, frozen-table sigma_n^2 and sigma_tot (+ the 2D mask).
            extras=True (snapshot dump) additionally returns masked-flat
            pred_std and the sigma_loc plane from the trainer's OWN
            cnn.sigma_loc(x, reg, sigc) call (L004)."""
            x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                r.full_frame(fi)
            b = {'x': x[None], 'y': y[None], 'mask': m[None],
                 'zeta': zeta[None], 'zeta_dot': zeta_dot[None],
                 'run': torch.tensor([0]), 'frame': torch.tensor([int(fi)])}
            for key, pl in (('lap', lap_pl), ('psi', psi_pl),
                            ('reg', reg_pl), ('sigc', sigc_pl)):
                if pl is not None:
                    b[key] = pl[None]
            with torch.no_grad():
                z, res, pred = gp_inputs_and_residual(cnn, b, args.device,
                                                      prov, rep)
                v = torch.empty(z.shape[0], device=args.device)
                # posterior MEAN only on snapshot frames (extras): the
                # same latent-posterior distribution object as the
                # variance read -- gp(z).mean, pre-likelihood (L004)
                mu = (torch.empty(z.shape[0], device=args.device)
                      if extras else None)
                for i0 in range(0, z.shape[0], args.gp_chunk):
                    dist = gp(z[i0:i0 + args.gp_chunk])
                    v[i0:i0 + args.gp_chunk] = dist.variance
                    if extras:
                        mu[i0:i0 + args.gp_chunk] = dist.mean
                # the ONE correct total variance: frozen table, the
                # trainer's own per-point read (masked flat in the SAME
                # row-major order as z and res -- noise_for_batch contract)
                sn2 = ntab.noise_for_batch(b).to(args.device)
            v64 = v.detach().cpu().numpy().astype(np.float64)
            r64 = res.detach().cpu().numpy().astype(np.float64)
            sn264 = sn2.detach().cpu().numpy().astype(np.float64)
            if not (np.isfinite(v64).all() and np.isfinite(r64).all()
                    and np.isfinite(sn264).all()):            # L016/L018
                raise SystemExit(f'{r.name} frame {fi}: non-finite output')
            base = (m, r64, v64, sn264, np.sqrt(v64 + sn264))
            if not extras:
                return base
            # trainer's own sigma_loc read, mirrored argument logic from
            # gp_inputs_and_residual (rg/sc presence conditions) -- L004
            with torch.no_grad():
                xg = b['x'].to(args.device)
                rg = (b['reg'].to(args.device)
                      if (getattr(cnn, 'use_region_input', False)
                          or getattr(cnn, 'use_region_sigma', False))
                      and 'reg' in b else None)
                sc = (b['sigc'].to(args.device)
                      if getattr(cnn, 'use_region_sigma', False)
                      and 'sigc' in b else None)
                sloc = cnn.sigma_loc(xg, rg, sc)
            p64 = pred.detach().cpu().numpy().astype(np.float64)
            sl64 = sloc[0].detach().cpu().numpy().astype(np.float64)
            mu64 = mu.detach().cpu().numpy().astype(np.float64)
            if not (np.isfinite(p64).all() and np.isfinite(sl64).all()
                    and np.isfinite(mu64).all()):
                raise SystemExit(f'{r.name} frame {fi}: non-finite extras')
            return base + (p64, sl64, mu64)

        for fi in fidx:
            m, r64, v64, sn264, sig = frame_fields(fi)
            z2_sum += float((r64 ** 2 / (v64 + sn264)).sum())
            sig_sum += float(sig.sum())
            npx_tot += r64.size
            bi = np.clip(np.digitize(sig, edges) - 1, 0, args.n_bins - 1)
            np.add.at(n_b, bi, 1)
            np.add.at(s_absr, bi, np.abs(r64))
            np.add.at(s_r2, bi, r64 ** 2)
            sel = rng.choice(r64.size, size=min(take, r64.size),
                             replace=False)
            ps.append(sig[sel].astype(np.float32))
            pr.append(r64[sel].astype(np.float32))
            if want_map:
                if m2d is None:
                    m2d = m.numpy().astype(bool)
                    acc = {q: np.zeros(m2d.shape, np.float64)
                           for q in ('r', 'r2', 'sig', 'vgp')}
                tmp = np.zeros(m2d.shape, np.float64)
                tmp[m2d] = r64
                acc['r'] += tmp                     # SIGNED time-mean
                tmp = np.zeros(m2d.shape, np.float64)
                tmp[m2d] = r64 ** 2
                acc['r2'] += tmp
                tmp = np.zeros(m2d.shape, np.float64)
                tmp[m2d] = sig
                acc['sig'] += tmp
                tmp = np.zeros(m2d.shape, np.float64)
                tmp[m2d] = v64
                acc['vgp'] += tmp
        binned[f'{r.name}__n'] = n_b
        binned[f'{r.name}__sum_absr'] = s_absr
        binned[f'{r.name}__sum_r2'] = s_r2
        pairs[f'{r.name}__sigma'] = np.concatenate(ps)
        pairs[f'{r.name}__r'] = np.concatenate(pr)
        mean_sig = sig_sum / npx_tot
        if label == 'ID':
            id_sig_sum += sig_sum
            id_sig_n += npx_tot
        rows.append({'member': r.name, 'label': label,
                     'n_frames': len(fidx), 'n_px_total': int(npx_tot),
                     't_first': float(r.times[fidx[0]]),
                     't_last': float(r.times[fidx[-1]]),
                     'mean_sigma_tot': mean_sig,
                     'mean_z2': z2_sum / npx_tot})
        print(f"[s0sig] {r.name:<22} {label:<4} n_px {npx_tot:>9} "
              f"mean sigma_tot {mean_sig:.4f} mean z^2 "
              f"{z2_sum / npx_tot:.4f}", flush=True)
        snap = {}
        if want_map and args.snap_times:
            # SNAPSHOT dump (Sanaa 2026-08-18c): the stored frame NEAREST
            # each requested time, scored through the SAME frame_fields
            # path as the accumulators.  Targets may fall outside the
            # stored record; the ACTUAL frame times ship next to the
            # targets so no canvas can claim a time that was not scored.
            fis = fis_snap
            snap['snap_times_target'] = np.asarray(args.snap_times, float)
            snap['snap_times_actual'] = np.asarray(
                [float(r.times[fi]) for fi in fis])
            snap['snap_frames'] = np.asarray(fis, np.int64)
            rr2d, ss2d = [], []
            gg2d, pp2d, yy2d, ll2d = [], [], [], []
            mm2d, nn2d = [], []
            for fi in fis:
                m_s, r64_s, v64_s, sn264_s, sig_s, p64_s, sl2d_s, mu64_s = \
                    frame_fields(fi, extras=True)
                m2 = m_s.numpy().astype(bool)

                def _to2d(flat):
                    a = np.full(m2.shape, np.nan, np.float32)
                    a[m2] = flat
                    return a

                rr2d.append(_to2d(r64_s))
                ss2d.append(_to2d(sig_s))
                gg2d.append(_to2d(np.sqrt(v64_s)))     # EPISTEMIC std
                pp2d.append(_to2d(p64_s))              # CNN pred_std
                yy2d.append(_to2d(r64_s + p64_s))      # y/sigma_loc
                ll2d.append(sl2d_s.astype(np.float32))  # sigma_loc plane
                mm2d.append(_to2d(mu64_s))             # SVGP posterior mean
                nn2d.append(_to2d(np.sqrt(sn264_s)))   # frozen-table floor
                print(f'[s0sig] {r.name} snapshot: target t='
                      f'{args.snap_times[len(rr2d)-1]:.4f} -> stored '
                      f'frame {fi} t={float(r.times[fi]):.4f} | '
                      f'mean_gp valid-px mean {mu64_s.mean():+.4f} '
                      f'sd {mu64_s.std():.4f}', flush=True)
            snap['snap_r'] = np.stack(rr2d)
            snap['snap_sigma_tot'] = np.stack(ss2d)
            snap['snap_sigma_gp'] = np.stack(gg2d)
            snap['snap_pred_std'] = np.stack(pp2d)
            snap['snap_ystd'] = np.stack(yy2d)
            snap['snap_sigma_loc'] = np.stack(ll2d)
            snap['snap_mean_gp'] = np.stack(mm2d)
            snap['snap_sigma_n'] = np.stack(nn2d)
        if want_map:
            nf = float(len(fidx))
            np.savez_compressed(
                out / f'map__{r.name}.npz',
                mean_r=(acc['r'] / nf).astype(np.float32),
                rms_err=np.sqrt(acc['r2'] / nf).astype(np.float32),
                mean_sigma_tot=(acc['sig'] / nf).astype(np.float32),
                mean_vgp=(acc['vgp'] / nf).astype(np.float32),
                valid=m2d, sdf=r.sdf.astype(np.float32),
                n_frames=np.int64(len(fidx)),
                times=r.times[fidx].astype(np.float64), **snap)
            print(f'[s0sig] wrote map__{r.name}.npz '
                  f'({m2d.shape[0]}x{m2d.shape[1]}, {len(fidx)} frames)',
                  flush=True)

    # CONSISTENCY (L003/L008): rebuilt mean sqrt(v_GP + sigma_n^2) pooled
    # over the ID members vs the ckpt-recorded val mean_sigma_std -- two
    # independently produced numbers. Population differences (whole shared
    # window here vs per-member val crops in the trainer) put the band at
    # [0.8, 1.25], the stage0 precedent.
    ck_sig = float(ck['val']['mean_sigma_std'])
    mine = id_sig_sum / max(id_sig_n, 1)
    ratio = float(safe_ratio(mine, ck_sig, floor=1.0e-6,
                             floor_label='ckpt mean_sigma_std')[0])
    verdict = 'OK' if 0.8 <= ratio <= 1.25 else 'MISMATCH -- STOP'
    print(f"[s0sig] CONSISTENCY CHECK: rebuilt mean sigma_tot (frozen "
          f"table) = {mine:.4f} over {id_sig_n} pooled ID px vs "
          f"ckpt val mean_sigma_std {ck_sig:.4f} -> ratio {ratio:.3f} "
          f"({verdict})", flush=True)
    hdr['consistency_check'] = {
        'ckpt_val_mean_sigma_std': ck_sig,
        'rebuilt_mean_sigma_std_frozen_table': mine,
        'ratio': ratio, 'verdict': verdict, 'n_px_pooled': int(id_sig_n)}
    hdr['members'] = rows
    with open(out / 'sigma_err_header.yaml', 'w') as f:
        yaml.safe_dump(hdr, f, sort_keys=False)
    np.savez_compressed(out / 'sigma_err_binned.npz', **binned)
    np.savez_compressed(out / 'sigma_err_pairs.npz', **pairs)
    if verdict != 'OK':
        raise SystemExit('[s0sig] consistency MISMATCH -- outputs written '
                         'but NOT reportable (L003)')
    print(f'[s0sig] wrote {out}', flush=True)


if __name__ == '__main__':
    main()
