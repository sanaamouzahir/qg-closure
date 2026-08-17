"""
STAGE 0 (Sanaa order 2026-08-10): does the residual-GP kernel carry OOD signal?

Evaluates the EPISTEMIC component alone -- v_GP = the SVGP latent posterior
variance with the homoscedastic likelihood noise EXCLUDED -- on in-distribution
vs out-of-distribution members, from checkpoints that already exist. No
training, no rollouts.

    lik(gp(z)).variance  ==  v_GP + noise      <- what eval_residual_gp reports
    gp(z).variance       ==  v_GP              <- what THIS script reports

v_GP grows away from the inducing points and is the "have I seen inputs like
this?" signal; `noise` is aleatoric, global and constant, and at the trained
fixed point it is 91-98% of the total, so total sigma cannot detect novelty by
construction. The question here is whether the 2-9% underneath is informative.

POPULATION (CONVENTIONS S2, L001): every statistic is on the TRAINING mask
m_train = dataset_piff.RunData.valid = (~strip) & (sdf >= 0), i.e. the pixels
the model was trained on and is assessed on. Its per-member pixel count is
written into the CSV and printed. NOTE m_train is conf-derived
(upstream_mask_x_lo_D, sponge_thresh come from the CHECKPOINT's conf), so a
cross-geometry evaluation carries the source geometry's cut -- stated per row,
never implicit.

Reports per member: median/quantiles of v_GP, the spread WITHIN the member
(IQR/median), the likelihood noise, and the noise share -- so an OOD/ID ratio
is always read against its own within-member scatter (item 3 of the order).

INSTRUMENT VALIDATION (L008: independently-produced operands; L011: positive
control, so a flat result cannot be an instrument bug). Both checked on a
synthetic ResidualSVGP with the measured hyperparameters (noise 0.0815,
outputscale 0.00230):
  * decomposition identity  max |lik(gp(z)).variance - (gp(z).variance +
    noise)| = 7.4e-9  -- v_GP and noise are exactly the two additive parts.
  * positive control        a CONFIDENT variational posterior gives median
    v_GP/outputscale 0.116 near the inducing points vs 1.043 far from them
    (9x). The probe does separate novelty when novelty is there to separate.
  * degenerate control      a whitened S = I (an UNTRAINED kernel) gives
    v_GP == the prior == outputscale everywhere, exactly flat. So
    v_GP/outputscale ~ 1 on an in-distribution member means the kernel is
    already at its ceiling and NO OOD member can raise it -- report that as a
    structural null, never as evidence that the members are alike.

Run FROM ml_closure/ (flat sibling imports), same contract as eval_residual_gp.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

import gpytorch  # noqa: F401  (model classes)

from ctx_features import ContextProvider
from dataset_piff import build_runs, _f
from metrics import safe_ratio
from model_cnn import PiffCNN
from train_gp_residual import (gp_inputs_and_residual, load_gp_from_ckpt,
                               pixel_kernel, prior_variance,
                               replaced_projector)

HERE = Path(__file__).resolve().parent


def frame_indices(times, t_lo, t_hi, n_max, tail_frac, name):
    """Frames in [t_lo, t_hi], evenly thinned to n_max. Returns
    (thinned frames, FULL unthinned frame list) -- the full list is the
    window population the hybrid ckpt's context provider is built on, so the
    frame->window join is the gate's own chunking over the member's actual
    frame sequence, never over the thinned subset.

    OOD members are not guaranteed to span the checkpoint's val window (the
    noreflection ensemble truncates members at their NaN onset, L018). When the
    requested window is empty the member's OWN last `tail_frac` of frames is
    used instead and the substitution is printed AND recorded (t_first/t_last
    are in every CSV row), never silently applied -- a different physical time
    window is a stated caveat, not a hidden one."""
    sel = np.flatnonzero((times >= t_lo) & (times <= t_hi))
    if sel.size == 0:
        if tail_frac <= 0:
            raise ValueError(f"{name}: no frames in [{t_lo}, {t_hi}]; span "
                             f"[{times.min():.2f}, {times.max():.2f}]")
        k0 = int(len(times) * (1.0 - tail_frac))
        sel = np.arange(k0, len(times))
        print(f"[stage0] WARNING {name}: window [{t_lo}, {t_hi}] empty "
              f"(member span [{times.min():.2f}, {times.max():.2f}]) -- "
              f"falling back to its own last {tail_frac:.0%} of frames, "
              f"t in [{times[k0]:.2f}, {times[-1]:.2f}]", flush=True)
    full = [int(i) for i in sel]
    if sel.size > n_max:
        sel = sel[np.rint(np.linspace(0, sel.size - 1, n_max)).astype(int)]
    return [int(i) for i in sel], full


def main():
    ap = argparse.ArgumentParser(
        description="epistemic-only (v_GP, noise excluded) OOD probe")
    ap.add_argument('--ckpt', required=True, help='train_gp_residual best.pt')
    ap.add_argument('--runs', nargs='+', required=True,
                    help='member run dirs to evaluate (ID and OOD alike)')
    ap.add_argument('--labels', nargs='+', default=None,
                    help='ID/OOD label per run, same order (free text)')
    ap.add_argument('--t-lo', type=float, default=None,
                    help='default = the ckpt conf t_val_lo')
    ap.add_argument('--t-hi', type=float, default=None)
    ap.add_argument('--n-frames', type=int, default=8,
                    help='frames per member, evenly spaced in the window')
    ap.add_argument('--fallback-tail-frac', type=float, default=0.2,
                    help='if the requested window is empty for a member, use '
                         'its own last fraction of frames (0 = hard-fail)')
    ap.add_argument('--gp-chunk', type=int, default=65536)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available()
                    else 'cpu')
    ap.add_argument('--out', required=True, help='output dir')
    args = ap.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        raise SystemExit('--labels must match --runs in length')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    ck_epoch = int(ck.get('epoch', -1))
    run_name = Path(args.ckpt).resolve().parent.name

    cnn = PiffCNN(conf).to(args.device)
    cnn.load_state_dict(ck['cnn'])
    cnn.eval()
    M = int(ck['n_inducing'])
    gp_dim = int(ck['gp']['variational_strategy.inducing_points'].shape[-1])
    # PRODUCTION loader (L004): rebuilds ResidualSVGP or HybridResidualSVGP
    # from the checkpoint's own metadata -- never hard-code the class here
    gp, lik, ctx_meta = load_gp_from_ckpt(ck, args.device)
    # REPLACED-input checkpoints need the projector on every z (L004: the
    # projection is the trainer's own object, rebuilt from the ckpt)
    rep = replaced_projector(ctx_meta, int(cnn.cnn.out_dim))

    noise = float(lik.noise.detach().cpu().reshape(-1)[0])
    # v_GP ceiling = k(x,x): outputscale (production/replaced) or the SUM of
    # the two additive outputscales (hybrid). Every /outputscale reading
    # uses this.
    outscale = prior_variance(gp)
    outscale_pix = float(pixel_kernel(gp).outputscale.detach().cpu())
    outscale_ctx = (float(gp.k_ctx.outputscale.detach().cpu())
                    if (ctx_meta is not None and rep is None) else 0.0)
    ls = pixel_kernel(gp).base_kernel.lengthscale.detach().cpu().reshape(-1)
    ls = [float(v) for v in ls]
    n_ctx = int(ctx_meta['n_ctx']) if ctx_meta is not None else 0
    if rep is not None:
        F_dim = int(cnn.cnn.out_dim)
        ard = {'frozen_group_lengthscales': True,
               'pix': ls[:gp.n_pix], 'ctx': ls[gp.n_pix:],
               'axes': [str(s) for s in ctx_meta['pix_names']]
               + [f'w{j}' for j in range(n_ctx)]}
    else:
        F_dim = gp_dim - 4 - n_ctx
        ard = {'features': ls[:F_dim], 'pred_std': ls[F_dim],
               'zeta': ls[F_dim + 1],
               'zeta_dot': ls[F_dim + 2], 'sdf_D': ls[F_dim + 3]}

    dc = conf['data']
    t_lo = args.t_lo if args.t_lo is not None else _f(dc['t_val_lo'])
    t_hi = args.t_hi if args.t_hi is not None else _f(dc['t_val_hi'])
    trained_on = [Path(p).name for p in dc['runs']]

    hdr = {'ckpt': str(args.ckpt), 'run_name': run_name,
           'ckpt_epoch': ck_epoch, 'gp_dim': gp_dim, 'n_inducing': M,
           'variant': str(dc.get('variant') or ''), 'scale': int(dc['scale']),
           'trained_on': trained_on,
           'noise_aleatoric': noise, 'kernel_outputscale': outscale,
           'gp_kind': str(ck.get('gp_kind', 'production')),
           'outputscale_pix': outscale_pix, 'outputscale_ctx': outscale_ctx,
           'ctx_block': ({'n_ctx': n_ctx,
                          'window_frames': int(ctx_meta['window_frames']),
                          'names_kept': [str(s)
                                         for s in ctx_meta['names_kept']],
                          'lengthscale_sd':
                              float(ctx_meta['lengthscale_sd']),
                          'population': str(ctx_meta['population'])}
                         if ctx_meta is not None else None),
           'window': [t_lo, t_hi], 'n_frames': args.n_frames,
           'population': 'm_train = RunData.valid = (~strip) & (sdf>=0), '
                         'conf-derived from THIS checkpoint',
           'upstream_mask_x_lo_D': dc.get('upstream_mask_x_lo_D'),
           'sponge_thresh': dc.get('sponge_thresh'),
           'ard_lengthscales': ard}
    print('[stage0]', json.dumps({k: v for k, v in hdr.items()
                                  if k != 'ard_lengthscales'}, indent=2),
          flush=True)
    if rep is not None:
        print(f"[stage0] REPLACED input space ({gp_dim} dims); frozen "
              f"group lengthscales pix {ard['pix']} ctx "
              f"{ard['ctx'][0]:.3f} (x{len(ard['ctx'])})", flush=True)
    else:
        print(f"[stage0] ARD: pred_std {ard['pred_std']:.3f} "
              f"zeta {ard['zeta']:.3f}"
              f" zdot {ard['zeta_dot']:.3f} sdf {ard['sdf_D']:.3f}; "
              f"features min {min(ard['features']):.3f} "
              f"max {max(ard['features']):.3f}", flush=True)

    rows = []
    per_member_v = {}
    for k, rd in enumerate(args.runs):
        conf_k = dict(conf)
        conf_k['data'] = dict(dc)
        conf_k['data']['runs'] = [rd]
        conf_k['data']['per_run_windows'] = None
        conf_k['data']['lomo_holdout'] = None
        r = build_runs(conf_k)[0]
        label = args.labels[k] if args.labels else (
            'ID' if r.name in trained_on else 'OOD')
        fidx, f_all = frame_indices(r.times, t_lo, t_hi, args.n_frames,
                                    args.fallback_tail_frac, r.name)
        prov = None
        ctx_diag = {}
        if ctx_meta is not None:
            # context windows over the member's FULL frame sequence in the
            # scored range (gate chunking); scored frames join by membership
            prov = ContextProvider.for_member(r, f_all, conf_k, ctx_meta,
                                              run_key=0)
            # per-member context geometry vs the FITTED inducing set: the
            # "does k_ctx decay over the OOD members' feature range" reading
            # on REAL member data (population: this member's windows,
            # standardized by the ckpt's TRAIN scaler)
            Zc = gp.variational_strategy.inducing_points.detach() \
                .cpu().double()[:, gp.n_pix:]
            # region-resolved providers: rows are (n_win, N_REGIONS, C) --
            # flatten to the (window, region) row population the kernel sees
            V = prov.rows.reshape(-1, prov.rows.shape[-1]).double()
            if rep is not None:
                # replaced ckpt: the kernel measures ctx distance in the
                # WHITENED coordinates -- map the member's standardized
                # rows through the ckpt's own whitener
                V = rep.whiten_ctx(V).double()
            lsc = float(ctx_meta['lengthscale_sd'])
            d2 = torch.cdist(V, Zc) ** 2
            kmax = torch.exp(-d2 / (2.0 * lsc * lsc)).max(dim=1).values
            dmin = d2.min(dim=1).values.sqrt()
            ctx_diag = {'ctx_n_windows': int(V.shape[0]),
                        'ctx_dist_min_med': float(dmin.median()),
                        'ctx_kmax_med': float(kmax.median()),
                        'ctx_kmax_max': float(kmax.max())}
        n_valid_px = int(r.valid.sum())
        vals = []
        for fi in fidx:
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
                z, _, _ = gp_inputs_and_residual(cnn, b, args.device, prov,
                                                 rep)
                v = torch.empty(z.shape[0], device=args.device)
                for i0 in range(0, z.shape[0], args.gp_chunk):
                    # LATENT posterior only -- lik() is deliberately NOT
                    # applied, so `noise` is excluded. This is the whole test.
                    v[i0:i0 + args.gp_chunk] = gp(z[i0:i0 + args.gp_chunk]).variance
            vals.append(v.detach().cpu().numpy().astype(np.float64))
        vv = np.concatenate(vals)
        if not np.isfinite(vv).all():                       # L016
            raise SystemExit(f'{r.name}: non-finite v_GP')
        per_member_v[r.name] = vv
        # PER-FRAME medians. A pixel-level AUROC is not comparable with the
        # input-feature gate's, which scores one number per WINDOW: v_GP's
        # within-member IQR/med can be ~0.01, so a pixel-level AUROC is a step
        # function whose effective sample size is the frame count, not the
        # pixel count. Store the frame-level scalar so the two AUROCs are
        # computed on like units (ood_recut._auroc / stage0_feature_
        # mahalanobis.auroc consume this directly).
        per_member_v[r.name + '__frame_med'] = np.array(
            [float(np.median(a)) for a in vals], dtype=np.float64)
        q = np.percentile(vv, [5, 25, 50, 75, 95])
        row = {'member': r.name, 'label': label, 'ckpt': run_name,
               'ckpt_epoch': ck_epoch, 'population': 'm_train',
               'n_px_per_frame': n_valid_px, 'n_frames': len(fidx),
               'n_px_total': int(vv.size),
               't_first': float(r.times[fidx[0]]),
               't_last': float(r.times[fidx[-1]]),
               'vgp_p05': q[0], 'vgp_p25': q[1], 'vgp_med': q[2],
               'vgp_p75': q[3], 'vgp_p95': q[4], 'vgp_mean': float(vv.mean()),
               'vgp_max': float(vv.max()),
               'iqr_over_med': float((q[3] - q[1]) / max(q[2], 1e-30)),
               # RBF => v_GP is bounded above by the outputscale (the prior
               # variance, reached far from every inducing point), so this
               # column IS the headroom: at 1.00 the kernel is already at its
               # ceiling on THIS member and cannot rise on any OOD member --
               # a structural null, distinguishable from an empirical one.
               'outputscale': outscale,
               'vgp_med_over_outputscale': float(q[2] / max(outscale, 1e-30)),
               'noise': noise,
               'noise_share_at_med': float(noise / (noise + q[2])),
               'sigma_tot_med': float(np.sqrt(noise + q[2]))}
        row.update(ctx_diag)     # hybrid ckpt: per-member context geometry
        rows.append(row)
        print(f"[stage0] {r.name:<22} {label:<4} n_px/frame {n_valid_px:>8} "
              f"x{len(fidx)}  v_GP med {q[2]:.4e} "
              f"[p25 {q[1]:.3e}, p75 {q[3]:.3e}]  IQR/med "
              f"{row['iqr_over_med']:.3f}  noise share {row['noise_share_at_med']:.4f}"
              + (f"  ctx dist_min med {ctx_diag['ctx_dist_min_med']:.2f} "
                 f"k_ctx/out med {ctx_diag['ctx_kmax_med']:.3f} "
                 f"({ctx_diag['ctx_n_windows']} win)"
                 if ctx_diag else ''),
              flush=True)

    cols = list(rows[0].keys())
    with open(out / 'vgp_by_member.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rw in rows:
            w.writerow(rw)
    with open(out / 'vgp_header.yaml', 'w') as f:
        yaml.safe_dump(hdr, f, sort_keys=False)
    np.savez_compressed(out / 'vgp_samples.npz',
                        **{k: v.astype(np.float32)
                           for k, v in per_member_v.items()})

    # ratio table: every OOD member against every ID member of this ckpt
    ids = [rw for rw in rows if rw['label'] == 'ID']
    oods = [rw for rw in rows if rw['label'] != 'ID']
    rat = []
    for o in oods:
        for i in ids:
            # CONVENTIONS S12: the DENOMINATOR's absolute magnitude travels
            # with every ratio (id_vgp_med / id_vgp_p95 columns below), and
            # the ratio is only quotable where it is a meaningful fraction of
            # the kernel's own scale -- compare it against outputscale.
            rat.append({'ckpt': run_name, 'ood': o['member'],
                        'id': i['member'],
                        'ood_vgp_med': o['vgp_med'], 'id_vgp_med': i['vgp_med'],
                        'id_vgp_p95': i['vgp_p95'],
                        'kernel_outputscale': outscale,
                        'id_vgp_med_over_outputscale':
                            i['vgp_med'] / outscale,
                        'ratio_med': o['vgp_med'] / i['vgp_med'],
                        'ratio_p95': o['vgp_p95'] / i['vgp_p95'],
                        'ood_iqr_over_med': o['iqr_over_med'],
                        'id_iqr_over_med': i['iqr_over_med']})
            print(f"[stage0] RATIO {o['member']} / {i['member']}: "
                  f"med {rat[-1]['ratio_med']:.3f}  p95 "
                  f"{rat[-1]['ratio_p95']:.3f}  (within-member IQR/med "
                  f"{o['iqr_over_med']:.2f} vs {i['iqr_over_med']:.2f})",
                  flush=True)
    if rat:
        with open(out / 'vgp_ratios.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rat[0].keys()))
            w.writeheader()
            for rw in rat:
                w.writerow(rw)

    # CONSISTENCY CHECK (L003): the total predictive sigma rebuilt here from
    # v_GP + noise must reproduce the checkpoint's OWN recorded val
    # mean_sigma_std -- an independently produced number (train_gp_residual.
    # evaluate, likelihood applied, val split). A disagreement means this
    # script's decomposition of Var is wrong and NOTHING here is reportable.
    ck_sig = None
    try:
        ck_sig = float(ck['val']['mean_sigma_std'])
    except (KeyError, TypeError):
        pass
    if ids and ck_sig is not None:
        # POOL OVER EVERY ID MEMBER PRESENT (fix 2026-08-10). This compared the
        # FIRST id member alone against a statistic the trainer averaged over
        # ALL its training members' val splits -- different populations, so the
        # gate fired on a correct decomposition: 0.774 on cape (6 members) and
        # 0.801 on FPC (4), while the submarine, whose checkpoint has exactly
        # ONE training member and therefore matching populations, closed to
        # 0.999. Pooling moves cape to 0.873 and FPC to 0.882, both inside the
        # band, in the direction and by the magnitude the population
        # explanation predicts. The submarine single-member case is the control
        # that shows the Var = v_GP + noise split itself is right.
        #
        # A residual gap of ~12% is expected and is NOT slack in the
        # decomposition: the trainer's val statistic is over random CROPS
        # inside each member's own val time-window, weighted by that member's
        # val pixel count, while this probe uses whole frames in one shared
        # window with equal frames per member. The band stays 0.8-1.25 for that
        # reason, and the pooled members are listed so the population is never
        # implicit.
        v_id = np.concatenate([per_member_v[r['member']] for r in ids])
        mine = float(np.sqrt(v_id + noise).mean())
        ratio = float(safe_ratio(mine, ck_sig, floor=1.0e-6,
                                 floor_label='ckpt mean_sigma_std')[0])
        if not np.isfinite(ratio):                          # L016
            raise SystemExit(f'ckpt mean_sigma_std={ck_sig} below the stated '
                             f'floor -- unusable as a consistency denominator')
        print(f"[stage0] CONSISTENCY CHECK vs ckpt val mean_sigma_std: "
              f"rebuilt sqrt(v_GP+noise) mean = {mine:.4e} pooled over "
              f"{len(ids)} ID member(s) [{', '.join(r['member'] for r in ids)}]"
              f" ({v_id.size} px) vs ckpt-recorded {ck_sig:.4e} "
              f"-> ratio {ratio:.3f} "
              f"({'OK' if 0.8 <= ratio <= 1.25 else 'MISMATCH -- STOP'})",
              flush=True)
        hdr['consistency_check'] = {
            'ckpt_val_mean_sigma_std': ck_sig,
            'rebuilt_mean_sigma_std': mine, 'ratio': ratio,
            'id_members_pooled': [r['member'] for r in ids],
            'n_px_pooled': int(v_id.size)}
        with open(out / 'vgp_header.yaml', 'w') as f:
            yaml.safe_dump(hdr, f, sort_keys=False)
    print(f'[stage0] wrote {out}', flush=True)


if __name__ == '__main__':
    main()
