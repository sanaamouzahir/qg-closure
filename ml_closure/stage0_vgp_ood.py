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

from dataset_piff import build_runs, _f
from model_cnn import PiffCNN
from train_gp_residual import ResidualSVGP, gp_inputs_and_residual

HERE = Path(__file__).resolve().parent


def frame_indices(times, t_lo, t_hi, n_max):
    sel = np.flatnonzero((times >= t_lo) & (times <= t_hi))
    if sel.size == 0:
        raise ValueError(f"no frames in [{t_lo}, {t_hi}]; "
                         f"member t-span [{times.min():.2f}, {times.max():.2f}]")
    if sel.size > n_max:
        sel = sel[np.rint(np.linspace(0, sel.size - 1, n_max)).astype(int)]
    return [int(i) for i in sel]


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
    gp = ResidualSVGP(torch.zeros(M, gp_dim)).to(args.device)
    gp.load_state_dict(ck['gp'])
    lik = gpytorch.likelihoods.GaussianLikelihood().to(args.device)
    lik.load_state_dict(ck['lik'])
    gp.eval(); lik.eval()

    noise = float(lik.noise.detach().cpu().reshape(-1)[0])
    outscale = float(gp.covar_module.outputscale.detach().cpu())
    ls = gp.covar_module.base_kernel.lengthscale.detach().cpu().reshape(-1)
    ls = [float(v) for v in ls]
    F_dim = gp_dim - 4
    ard = {'features': ls[:F_dim], 'pred_std': ls[F_dim], 'zeta': ls[F_dim + 1],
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
           'window': [t_lo, t_hi], 'n_frames': args.n_frames,
           'population': 'm_train = RunData.valid = (~strip) & (sdf>=0), '
                         'conf-derived from THIS checkpoint',
           'upstream_mask_x_lo_D': dc.get('upstream_mask_x_lo_D'),
           'sponge_thresh': dc.get('sponge_thresh'),
           'ard_lengthscales': ard}
    print('[stage0]', json.dumps({k: v for k, v in hdr.items()
                                  if k != 'ard_lengthscales'}, indent=2),
          flush=True)
    print(f"[stage0] ARD: pred_std {ard['pred_std']:.3f} zeta {ard['zeta']:.3f}"
          f" zdot {ard['zeta_dot']:.3f} sdf {ard['sdf_D']:.3f}; "
          f"features min {min(ard['features']):.3f} "
          f"max {max(ard['features']):.3f}", flush=True)

    rows = []
    per_member_v = {}
    for k, rd in enumerate(args.runs):
        c2 = json.loads(json.dumps({'data': {}}))  # placeholder, keep linter calm
        del c2
        conf_k = dict(conf)
        conf_k['data'] = dict(dc)
        conf_k['data']['runs'] = [rd]
        conf_k['data']['per_run_windows'] = None
        conf_k['data']['lomo_holdout'] = None
        r = build_runs(conf_k)[0]
        label = args.labels[k] if args.labels else (
            'ID' if r.name in trained_on else 'OOD')
        fidx = frame_indices(r.times, t_lo, t_hi, args.n_frames)
        n_valid_px = int(r.valid.sum())
        vals = []
        for fi in fidx:
            x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                r.full_frame(fi)
            b = {'x': x[None], 'y': y[None], 'mask': m[None],
                 'zeta': zeta[None], 'zeta_dot': zeta_dot[None]}
            for key, pl in (('lap', lap_pl), ('psi', psi_pl),
                            ('reg', reg_pl), ('sigc', sigc_pl)):
                if pl is not None:
                    b[key] = pl[None]
            with torch.no_grad():
                z, _, _ = gp_inputs_and_residual(cnn, b, args.device)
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
               'noise': noise,
               'noise_share_at_med': float(noise / (noise + q[2])),
               'sigma_tot_med': float(np.sqrt(noise + q[2]))}
        rows.append(row)
        print(f"[stage0] {r.name:<22} {label:<4} n_px/frame {n_valid_px:>8} "
              f"x{len(fidx)}  v_GP med {q[2]:.4e} "
              f"[p25 {q[1]:.3e}, p75 {q[3]:.3e}]  IQR/med "
              f"{row['iqr_over_med']:.3f}  noise share {row['noise_share_at_med']:.4f}",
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
            rat.append({'ckpt': run_name, 'ood': o['member'],
                        'id': i['member'],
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
    print(f'[stage0] wrote {out}', flush=True)


if __name__ == '__main__':
    main()
