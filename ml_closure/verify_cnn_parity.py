"""verify_cnn_parity.py -- L004 byte-identity check of the snapshot
probe's CNN forward against the ORIGINAL production a-priori code path
(Sanaa challenge 2026-08-18: "we did not have them [the stripes] in
y_CNN" -- prove the probe forward IS the production forward before any
figure ships).

Path A (production): nr_apriori_diag.predict_frame -- the function the
  paper's a-priori suite calls -- which runs model.predict_physical =
  forward(x, zeta, ...) * sigma_loc(x, reg, sigc).
Path B (probe): stage0_sigma_err's frame_fields read, replicated call
  for call: gp_inputs_and_residual(cnn, b, device, prov, rep) ->
  pred_std, plus the trainer's own cnn.sigma_loc read (the extras
  block). SAME checkpoint, SAME frame, SAME RunData.full_frame batch.

Compared (all as float64 casts of the on-device tensors):
  1. pred_std_A (cnn.forward) vs pred_std_B (gp_inputs_and_residual)
     on valid px -- expect max|diff| == 0.0 EXACTLY (identical op
     sequence: cnn.cnn(features_in(x,..), _cond) -> head).
  2. sigma_loc_A vs sigma_loc_B -- expect 0.0 exactly (same method).
  3. y_hat physical: predict_frame's output vs the f32 product
     pred_std_B * sigma_loc_B (matching predict_physical's op order)
     -- expect 0.0 exactly.
Anything nonzero on 1-3 = probe bug -> STOP (exit 1), no figure ships.

Run FROM ml_closure/ (flat sibling imports).
"""
import argparse

import numpy as np
import torch

from ctx_features import ContextProvider
from dataset_piff import build_runs
from model_cnn import PiffCNN
from nr_apriori_diag import predict_frame
from train_gp_residual import (gp_inputs_and_residual, load_gp_from_ckpt,
                               replaced_projector)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--run', required=True, help='member run dir')
    ap.add_argument('--t-snap', type=float, required=True,
                    help='snapshot time; nearest stored frame is used '
                         '(the probe convention)')
    ap.add_argument('--device', default='cuda'
                    if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    conf_k = dict(conf)
    conf_k['data'] = dict(conf['data'])
    conf_k['data']['runs'] = [args.run]
    conf_k['data']['per_run_windows'] = None
    conf_k['data']['lomo_holdout'] = None
    r = build_runs(conf_k)[0]
    tt = np.asarray(r.times, float)
    fi = int(np.argmin(np.abs(tt - args.t_snap)))
    print(f'[parity] {r.name} target t={args.t_snap} -> frame {fi} '
          f't={tt[fi]:.4f}', flush=True)

    cnn = PiffCNN(conf).to(args.device)
    cnn.load_state_dict(ck['cnn'])
    cnn.eval()

    # ---- Path A: the production a-priori function, verbatim ----------
    yhatA, y, m, _, _, _ = predict_frame(cnn, r, fi, args.device)

    # forward alone (the op predict_physical wraps), for check 1
    x, _, m_t, zeta, zdot, _, lap, psi, reg, sigc = r.full_frame(fi)
    with torch.no_grad():
        dv = args.device
        predA = cnn.forward(
            x[None].to(dv), zeta[None].to(dv),
            zdot[None].to(dv) if cnn.use_zeta_dot else None,
            lap[None].to(dv) if (lap is not None and cnn.use_lap_input)
            else None,
            psi[None].to(dv) if psi is not None else None,
            reg[None].to(dv) if reg is not None else None)[0]
        slocA = cnn.sigma_loc(
            x[None].to(dv),
            reg[None].to(dv) if reg is not None else None,
            sigc[None].to(dv) if sigc is not None else None)[0]

    # ---- Path B: the probe's frame_fields read, replicated -----------
    gp, lik, ctx_meta = load_gp_from_ckpt(ck, args.device)
    rep = replaced_projector(ctx_meta, int(cnn.cnn.out_dim))
    prov = (ContextProvider.for_member(r, [fi], conf_k, ctx_meta,
                                       run_key=0)
            if ctx_meta is not None else None)
    b = {'x': x[None], 'y': r.full_frame(fi)[1][None], 'mask': m_t[None],
         'zeta': zeta[None], 'zeta_dot': zdot[None],
         'run': torch.tensor([0]), 'frame': torch.tensor([int(fi)])}
    for key, pl in (('lap', lap), ('psi', psi), ('reg', reg),
                    ('sigc', sigc)):
        if pl is not None:
            b[key] = pl[None]
    with torch.no_grad():
        _, _, predB_flat = gp_inputs_and_residual(cnn, b, args.device,
                                                  prov, rep)
        xg = b['x'].to(dv)
        rg = (b['reg'].to(dv)
              if (getattr(cnn, 'use_region_input', False)
                  or getattr(cnn, 'use_region_sigma', False))
              and 'reg' in b else None)
        sc = (b['sigc'].to(dv)
              if getattr(cnn, 'use_region_sigma', False)
              and 'sigc' in b else None)
        slocB = cnn.sigma_loc(xg, rg, sc)[0]

    mask = m_t.to(dv).bool()
    predB = torch.full_like(predA, float('nan'))
    predB[mask] = predB_flat
    yhatB = (predB * slocB).double()          # predict_physical op order

    d1 = float((predA[mask].double()
                - predB[mask].double()).abs().max())
    d2 = float((slocA.double() - slocB.double()).abs().max())
    d3 = float((yhatA[mask] - yhatB[mask]).abs().max())
    scale = float(predA[mask].double().abs().max())
    print(f'[parity] 1. max|pred_std A-B| = {d1:.3e} '
          f'(scale max|pred_std| = {scale:.3e})')
    print(f'[parity] 2. max|sigma_loc A-B| = {d2:.3e}')
    print(f'[parity] 3. max|yhat_phys A-B| = {d3:.3e}')
    if d1 == 0.0 and d2 == 0.0 and d3 == 0.0:
        print('[parity] VERDICT: BYTE-IDENTICAL (all three exactly 0.0) '
              '-- the probe forward IS the production a-priori forward')
    else:
        raise SystemExit('[parity] VERDICT: MISMATCH -- probe bug, STOP '
                         '(no figure ships until diagnosed)')


if __name__ == '__main__':
    main()
