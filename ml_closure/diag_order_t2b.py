"""ORDER T follow-up (Sanaa ruling 2026-08-01: apples to apples -- ALL
spectral comparisons on the VALID region only; every curve states its pixel
population).

b(k) = Re S_tp / S_tt of the (Pi_truth, Pi_pred) pair on THREE stated
populations of the SAME frames (train+val window, per-frame (U,D) nondim):
  valid : indicator-masked by the training valid mask (m^2 = m -> shell sums
          equal the valid-region inner products exactly; the SAME population
          as the budget co-spectra ratios)
  deadm : prediction+truth zeroed at |Pi_t| < 1e-3 * wake rms (the
          shape_amplitude A1 convention -- for reconciling with its curves)
  raw   : unmasked full periodic domain (the ORDER-T mistake, kept as the
          labeled control)
Also prints the k-sum(20..100) T_Z pred/truth ratio on valid (the budget
number) next to valid-b for the corrected T2 acceptance.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import yaml

from dataset_piff import RunData, load_conf, _f
from model_cnn import PiffCNN
from diag_transfer_budgets import build_shells

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conf', required=True)
    ap.add_argument('--ckpt', required=True)
    args = ap.parse_args()
    conf = copy.deepcopy(load_conf(args.conf))
    conf.setdefault('model', {})['use_region_input'] = True
    dc = conf['data']
    t_lo, t_hi = _f(dc['t_train_lo']), _f(dc['t_val_hi'])
    geom = Path(args.conf).stem.replace('conf_piff_', '').replace('_cnn_v3r', '')

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model = PiffCNN(ck['conf'])
    model.load_state_dict(ck['model'])
    model.eval()

    POPS = ('valid', 'deadm', 'raw')
    S = {p: None for p in POPS}
    TZ_t = TZ_p = None

    for run_dir in dc['runs']:
        rd = RunData(run_dir, conf)
        shell, nsh, dk = build_shells(rd.Ny, rd.Nx, rd.dy, rd.dx)
        if S['valid'] is None:
            for p in POPS:
                S[p] = dict(tt=np.zeros(nsh + 1), pp=np.zeros(nsh + 1),
                            tp=np.zeros(nsh + 1))
            TZ_t = np.zeros(nsh + 1); TZ_p = np.zeros(nsh + 1)
        vm = rd.valid.astype(np.float64)
        # wake rms dead threshold (A1 convention, train window)
        xs = (np.arange(rd.Nx) + 0.5) * rd.dx
        ys = (np.arange(rd.Ny) + 0.5) * rd.dy
        wake_m = (rd.valid
                  & (xs[None, :] >= rd.x_c + _f(dc['wake_x_lo_D']) * rd.D)
                  & (xs[None, :] <= rd.x_c + _f(dc['wake_x_hi_D']) * rd.D)
                  & (np.abs(ys[:, None] - rd.y_c) <= _f(dc['wake_y_half_D']) * rd.D))
        frames = [t for t in range(rd.T) if t_lo <= rd.times[t] < t_hi]
        _s2 = _n = 0.0
        for t in frames:
            U = float(rd.U_snap[t])
            tw = rd.pi[t][wake_m].astype(np.float64) * (rd.D ** 2 / U ** 2)
            _s2 += float((tw ** 2).sum()); _n += tw.size
        dead_thr = 1.0e-3 * float(np.sqrt(_s2 / max(_n, 1.0)))

        ky = 2.0 * np.pi * np.fft.fftfreq(rd.Ny, d=rd.dy)
        kx = 2.0 * np.pi * np.fft.fftfreq(rd.Nx, d=rd.dx)
        k2 = ky[:, None] ** 2 + kx[None, :] ** 2
        invlap = np.zeros_like(k2)
        invlap[k2 > 0] = -1.0 / k2[k2 > 0]

        for t in frames:
            U = float(rd.U_snap[t])
            om_s = rd.omega[t].astype(np.float64) * (rd.D / U)
            # truth === training target by REUSE (lessons-diagnostic-
            # integrity; certified reuse==rebuild, jobs 19572816/17)
            x, pit_t, _, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                rd.full_frame(t)
            pit = pit_t.numpy().astype(np.float64)
            with torch.no_grad():
                pip = model.predict_physical(
                    x[None], zeta[None],
                    zeta_dot[None] if model.use_zeta_dot else None,
                    lap_pl[None] if getattr(model, 'use_lap_input', False) else None,
                    psi_pl[None] if getattr(model, 'use_psi_input', False) else None,
                    reg_pl[None] if reg_pl is not None else None,
                    sigc_pl[None] if sigc_pl is not None else None
                )[0].numpy().astype(np.float64)  # Pi_hat* ALREADY nondim (unit-bug fix 2026-08-01)
            live = (np.abs(pit) >= dead_thr).astype(np.float64)
            fields = {'valid': (pit * vm, pip * vm),
                      'deadm': (pit, pip * live),
                      'raw': (pit, pip)}
            for p, (ft, fp) in fields.items():
                Ft = np.fft.fft2(ft); Fp = np.fft.fft2(fp)  # population: masked upstream (vm products) (L001 waiver)
                S[p]['tt'] += np.bincount(shell.ravel(),
                                          weights=(np.abs(Ft) ** 2).ravel(),
                                          minlength=nsh + 1)
                S[p]['pp'] += np.bincount(shell.ravel(),
                                          weights=(np.abs(Fp) ** 2).ravel(),
                                          minlength=nsh + 1)
                S[p]['tp'] += np.bincount(shell.ravel(),
                                          weights=(Fp * np.conj(Ft)).real.ravel(),
                                          minlength=nsh + 1)
            # valid-masked T_Z co-spectra (budget population)
            Fo = np.fft.fft2(om_s * vm)  # population: masked upstream (vm products) (L001 waiver)
            Ft = np.fft.fft2(pit * vm); Fp = np.fft.fft2(pip * vm)  # population: masked upstream (vm products) (L001 waiver)
            TZ_t += np.bincount(shell.ravel(),
                                weights=(Ft * np.conj(Fo)).real.ravel(),
                                minlength=nsh + 1)
            TZ_p += np.bincount(shell.ravel(),
                                weights=(Fp * np.conj(Fo)).real.ravel(),
                                minlength=nsh + 1)
        print(f'[{rd.name}] done', flush=True)

    sl = slice(20, 101)
    print(f'\n== b(k)=ReS_tp/S_tt, mean k 20-100, POPULATION-LABELED ({geom}) ==')
    out = {'geom': geom}
    for p in POPS:
        b = np.where(S[p]['tt'] > 0, S[p]['tp'] / np.maximum(S[p]['tt'], 1e-30),
                     np.nan)
        coh = S[p]['tp'] / np.maximum(
            np.sqrt(S[p]['tt'] * S[p]['pp']), 1e-30)
        out[f'b_{p}'] = float(np.nanmean(b[sl]))
        out[f'coh_{p}'] = float(np.nanmean(coh[sl]))
        print(f'  {p:5s}: b = {out[f"b_{p}"]:.3f}   coh = {out[f"coh_{p}"]:.3f}')
    rz = float(np.nansum(TZ_p[sl]) / np.nansum(TZ_t[sl]))
    out['TZ_ratio_valid'] = rz
    print(f'  valid T_Z pred/truth (k-sum 20-100): {rz:.3f}')
    print(f'  corrected T2 acceptance |ratio - b_valid| < 0.15: '
          f'{"PASS" if abs(rz - out["b_valid"]) < 0.15 else "FAIL"}')
    od = Path('yamls') / f'order_t2b_{geom}'
    od.mkdir(parents=True, exist_ok=True)
    with open(od / 'summary.yaml', 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(f'[order_t2b] -> {od}/summary.yaml')


if __name__ == '__main__':
    main()
