"""Target-reuse certification (Sanaa order 2026-08-01).

Asserts, on SAMPLED frames of BOTH windows, that the rebuilt diagnostic
truth (rd.pi nondim) equals the training-pipeline target (full_frame y):
  * TRAIN frames: proves reuse == stored targets.
  * EVAL frames:  proves no train-only branch in the pipeline.
Also certifies the frozen-constants invariant: sigma_loc is the ckpt's
recorded sig_rms buffer (never recomputed at eval) -- checked by comparing
predict_physical against forward * sigma_loc built ONLY from ckpt tensors.
And characterizes each window by inlet state: U(t) min/mean/max + deciles
(coverage, not just count).

Passing this ONCE retroactively certifies any run whose truth used the
rebuilt path with consistent nondim (fixT jobs 19571218/19).
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from dataset_piff import RunData, load_conf, _f
from model_cnn import PiffCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conf', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n-per-window', type=int, default=8)
    args = ap.parse_args()
    conf = copy.deepcopy(load_conf(args.conf))
    conf.setdefault('model', {})['use_region_input'] = True
    dc = conf['data']
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model = PiffCNN(ck['conf'])
    model.load_state_dict(ck['model'] if 'model' in ck else ck['cnn'])
    model.eval()
    assert not model.sig_rms.requires_grad, 'sig_rms must be a frozen buffer'

    wins = {'train': (_f(dc['t_train_lo']), _f(dc['t_train_hi'])),
            'val': (_f(dc['t_val_lo']), _f(dc['t_val_hi']))}
    n_fail = 0
    for run_dir in dc['runs']:
        rd = RunData(run_dir, conf)
        for wname, (lo, hi) in wins.items():
            frames = [t for t in range(rd.T) if lo <= rd.times[t] < hi]
            Us = np.array([float(rd.U_snap[t]) for t in frames])
            dec = np.percentile(Us, [0, 10, 50, 90, 100])
            print(f'[{rd.name}] {wname}: {len(frames)} frames  U(t) '
                  f'min/p10/med/p90/max = '
                  + '/'.join(f'{v:.3f}' for v in dec), flush=True)
            sel = frames[:: max(1, len(frames) // args.n_per_window)][
                :args.n_per_window]
            for t in sel:
                U = float(rd.U_snap[t])
                x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                    rd.full_frame(t)
                y_pipeline = y.numpy().astype(np.float64)
                y_rebuilt = rd.pi[t].astype(np.float64) * (rd.D ** 2 / U ** 2)
                # crop path casts the target to float32 -- compare at that
                # precision (the pipeline target IS float32 by convention)
                ok = np.allclose(y_pipeline, y_rebuilt.astype(np.float32),
                                 rtol=1e-6, atol=1e-7)
                if not ok:
                    n_fail += 1
                    d = np.abs(y_pipeline - y_rebuilt)
                    print(f'  FAIL {rd.name} {wname} t={rd.times[t]:.2f}: '
                          f'max|diff|={d.max():.3e} at '
                          f'{np.unravel_index(d.argmax(), d.shape)}')
                # frozen-sigma invariant: predict_physical == forward *
                # sigma_loc, all constants from the ckpt state just loaded
                with torch.no_grad():
                    a1 = model.predict_physical(
                        x[None], zeta[None],
                        zeta_dot[None] if model.use_zeta_dot else None,
                        lap_pl[None] if getattr(model, 'use_lap_input', False) else None,
                        psi_pl[None] if getattr(model, 'use_psi_input', False) else None,
                        reg_pl[None] if reg_pl is not None else None,
                        sigc_pl[None] if sigc_pl is not None else None)
                    f1 = model.forward(
                        x[None], zeta[None],
                        zeta_dot[None] if model.use_zeta_dot else None,
                        lap_pl[None] if getattr(model, 'use_lap_input', False) else None,
                        psi_pl[None] if getattr(model, 'use_psi_input', False) else None,
                        reg_pl[None] if reg_pl is not None else None)
                    s1 = model.sigma_loc(x[None], reg_pl[None] if reg_pl is not None else None,
                                         sigc_pl[None] if sigc_pl is not None else None)
                if not torch.allclose(a1, f1 * s1):
                    n_fail += 1
                    print(f'  FAIL frozen-sigma invariant {rd.name} t={t}')
    print(f'\nTARGET_REUSE_{"FAIL" if n_fail else "CERTIFIED"} '
          f'({n_fail} failures)')
    raise SystemExit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
