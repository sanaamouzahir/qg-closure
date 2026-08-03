"""ORDER T (Sanaa 2026-08-01) -- transfer-gap reconciliation. beta stays 0.1,
alpha stays 0 until this closes.

ONE frame loop, ONE code path, ONE normalization; every table states its
pixel population. Per geometry conf + ckpt:

T1  training-time trf expression (verbatim semantics of train_cnn.py's
    --transfer-beta block: per-region batch-pooled one-sided intensity
    matching, relu products, truth-scale normalization) evaluated on FULL
    frames -- per-frame terms (pooling unit = frame) AND all-frames-pooled
    terms (pooling unit = window), train window and val window separately.
    Report against trf-crops (training log) and the budget deficit.
T2  truth AND pred transfer co-spectra from the SAME call site
    (frame_budgets, Parseval-asserted per frame per field) -- no reuse of
    any stored curve. Acceptance: member-mean T_Z ratio pred/truth at
    k in [20,100] ~= b(k) = Re S_tp / S_tt (coh x amp regression slope),
    computed from the same frames. Flat 0.5 with b ~= 1 -> STOP, escalate.
T3  one-sided budget parts split dead vs live px (dead: |Pi_truth| <
    1e-3 * member WAKE rms -- the A1 convention), truth vs pred, per region.
    Dead-px share of the true budget reported (>30% overturns the
    ignore-the-ripple doctrine; expectation 10-15%).

Outputs: yamls/order_t_reconcile_<geom>/summary.yaml + printed tables.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from dataset_piff import RunData, load_conf, _f
from model_cnn import PiffCNN
from diag_transfer_budgets import build_shells, frame_budgets, \
    DOMAIN_NAMES, REGION_NAMES

QUANT = ('Z', 'E')          # Z: om*Pi products; E: -psi*Pi products
SIGNS = ('pos', 'neg')


def trf_terms(prods_p, prods_t, masks, region_names):
    """Training-exact term per (region, quantity): batch-pooled one-sided
    intensity matching. Returns {(<region>,<Q>): term} for one pooling unit
    (the masks/products supplied)."""
    out = {}
    for rn in region_names:
        m = masks[rn]
        npx = float(m.sum())
        if npx < 1.0:
            continue
        for q in QUANT:
            qp, qt = prods_p[q], prods_t[q]
            pp = float(np.maximum(qp, 0.0)[m].sum()) / npx
            pn = float(np.maximum(-qp, 0.0)[m].sum()) / npx
            tp = float(np.maximum(qt, 0.0)[m].sum()) / npx
            tn = float(np.maximum(-qt, 0.0)[m].sum()) / npx
            out[(rn, q)] = (abs(pp - tp) + abs(pn - tn)) / (tp + tn + 1e-12)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conf', required=True)
    ap.add_argument('--ckpt', required=True)
    args = ap.parse_args()

    conf = copy.deepcopy(load_conf(args.conf))
    conf.setdefault('model', {})['use_region_input'] = True
    dc = conf['data']
    if not dc.get('dealias_correct_pi', False):
        raise ValueError('ORDER T runs on corrected Pi-prime confs only')
    t_tr_lo, t_tr_hi = _f(dc['t_train_lo']), _f(dc['t_train_hi'])
    t_v_lo, t_v_hi = _f(dc['t_val_lo']), _f(dc['t_val_hi'])
    geom = Path(args.conf).stem.replace('conf_piff_', '').replace('_cnn_v3r', '')

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model = PiffCNN(ck['conf'])
    model.load_state_dict(ck['model'])
    model.eval()

    # accumulators ---------------------------------------------------------
    trf_frame = {'train': [], 'val': []}      # per-frame mean-of-terms
    pool = {w: {} for w in ('train', 'val')}  # window-pooled sums
    spec_t = {d: [] for d in DOMAIN_NAMES}    # truth co-spectra (per frame)
    spec_p = {d: [] for d in DOMAIN_NAMES}    # pred  co-spectra (same call)
    scal_t = {d: [] for d in DOMAIN_NAMES}
    scal_p = {d: [] for d in DOMAIN_NAMES}
    S_tt = S_pp = S_tp = None                 # Pi-field spectra (b(k))
    dead_acc = []                             # T3 rows

    for run_dir in dc['runs']:
        rd = RunData(run_dir, conf)
        shell, nsh, dk = build_shells(rd.Ny, rd.Nx, rd.dy, rd.dx)
        ntot = rd.Ny * rd.Nx
        if S_tt is None:
            S_tt = np.zeros(nsh + 1); S_pp = np.zeros(nsh + 1)
            S_tp = np.zeros(nsh + 1); n_sp = 0
        ky = 2.0 * np.pi * np.fft.fftfreq(rd.Ny, d=rd.dy)
        kx = 2.0 * np.pi * np.fft.fftfreq(rd.Nx, d=rd.dx)
        k2 = ky[:, None] ** 2 + kx[None, :] ** 2
        invlap = np.zeros_like(k2)
        invlap[k2 > 0] = -1.0 / k2[k2 > 0]

        masks = {'full': rd.valid}
        for i, rn in enumerate(REGION_NAMES):
            masks[rn] = (rd.region == i) & rd.valid
        npix = {n: int(m.sum()) for n, m in masks.items()}

        # A1 wake rms for the dead threshold (T3), truth Pi', train window
        xs = (np.arange(rd.Nx) + 0.5) * rd.dx
        ys = (np.arange(rd.Ny) + 0.5) * rd.dy
        wake_m = (rd.valid
                  & (xs[None, :] >= rd.x_c + _f(dc['wake_x_lo_D']) * rd.D)
                  & (xs[None, :] <= rd.x_c + _f(dc['wake_x_hi_D']) * rd.D)
                  & (np.abs(ys[:, None] - rd.y_c) <= _f(dc['wake_y_half_D']) * rd.D))
        fr_train = [t for t in range(rd.T) if t_tr_lo <= rd.times[t] < t_tr_hi]
        _s2 = _n = 0.0
        for t in fr_train:
            U = float(rd.U_snap[t])
            tw = rd.pi[t][wake_m].astype(np.float64) * (rd.D ** 2 / U ** 2)
            _s2 += float((tw ** 2).sum()); _n += tw.size
        dead_thr = 1.0e-3 * float(np.sqrt(_s2 / max(_n, 1.0)))

        windows = {'train': fr_train,
                   'val': [t for t in range(rd.T)
                           if t_v_lo <= rd.times[t] < t_v_hi]}
        for wname, frames in windows.items():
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
                # population: invlap psi operator (L001 waiver)
                psi_s = np.fft.ifft2(np.fft.fft2(om_s) * invlap).real \
                    / (rd.D * rd.D)
                prods_t = {'Z': om_s * pit, 'E': -psi_s * pit}
                prods_p = {'Z': om_s * pip, 'E': -psi_s * pip}
                # T1 per-frame (pooling unit = frame)
                terms = trf_terms(prods_p, prods_t, masks, REGION_NAMES)
                if terms:
                    trf_frame[wname].append(float(np.mean(list(terms.values()))))
                # T1 window-pooled accumulators
                P = pool[wname]
                for rn in REGION_NAMES:
                    m = masks[rn]
                    for q in QUANT:
                        key = (rn, q)
                        acc = P.setdefault(key, dict(pp=0., pn=0., tp=0.,
                                                     tn=0., n=0.))
                        acc['pp'] += float(np.maximum(prods_p[q], 0)[m].sum())
                        acc['pn'] += float(np.maximum(-prods_p[q], 0)[m].sum())
                        acc['tp'] += float(np.maximum(prods_t[q], 0)[m].sum())
                        acc['tn'] += float(np.maximum(-prods_t[q], 0)[m].sum())
                        acc['n'] += float(m.sum())
                # T2: BOTH fields through the SAME call site
                sc_t, sp_t = frame_budgets(om_s, psi_s, pit, masks, npix,
                                           shell, nsh, ntot)
                sc_p, sp_p = frame_budgets(om_s, psi_s, pip, masks, npix,
                                           shell, nsh, ntot)
                for d in DOMAIN_NAMES:
                    spec_t[d].append(sp_t[d]); spec_p[d].append(sp_p[d])
                    scal_t[d].append(sc_t[d]); scal_p[d].append(sc_p[d])
                # b(k) from the same frames: Pi-field cross spectra (full dom)
                Ft = np.fft.fft2(pit); Fp = np.fft.fft2(pip)  # population: invlap psi operator (L001 waiver)
                S_tt += np.bincount(shell.ravel(),
                                    weights=(np.abs(Ft) ** 2).ravel(),
                                    minlength=nsh + 1)
                S_pp += np.bincount(shell.ravel(),
                                    weights=(np.abs(Fp) ** 2).ravel(),
                                    minlength=nsh + 1)
                S_tp += np.bincount(shell.ravel(),
                                    weights=(Fp * np.conj(Ft)).real.ravel(),
                                    minlength=nsh + 1)
                n_sp += 1
                # T3: dead/live one-sided split (train window only)
                if wname == 'train':
                    dead = np.abs(pit) < dead_thr
                    for rn in REGION_NAMES:
                        for pop, pm in (('dead', dead), ('live', ~dead)):
                            m = masks[rn] & pm
                            npx2 = float(m.sum())
                            if npx2 < 1:
                                continue
                            dead_acc.append(dict(
                                member=rd.name, region=rn, pop=pop,
                                npx=npx2, frame=int(t),
                                Zt_pos=float(np.maximum(prods_t['Z'], 0)[m].sum()),
                                Zt_neg=float(np.maximum(-prods_t['Z'], 0)[m].sum()),
                                Zp_pos=float(np.maximum(prods_p['Z'], 0)[m].sum()),
                                Zp_neg=float(np.maximum(-prods_p['Z'], 0)[m].sum()),
                                Et_pos=float(np.maximum(prods_t['E'], 0)[m].sum()),
                                Et_neg=float(np.maximum(-prods_t['E'], 0)[m].sum()),
                                Ep_pos=float(np.maximum(prods_p['E'], 0)[m].sum()),
                                Ep_neg=float(np.maximum(-prods_p['E'], 0)[m].sum()),
                            ))
        print(f'[{rd.name}] done ({len(windows["train"])} train '
              f'+ {len(windows["val"])} val frames)', flush=True)

    # ---- T1 report -------------------------------------------------------
    out = {'geom': geom, 'ckpt': args.ckpt}
    print('\n== T1: training-time trf expression, FULL frames '
          '(population: valid px per region; pooling unit stated) ==')
    for w in ('train', 'val'):
        pf = float(np.mean(trf_frame[w]))
        P = pool[w]
        terms_pooled = []
        for key, a in P.items():
            pp, pn = a['pp'] / a['n'], a['pn'] / a['n']
            tp, tn = a['tp'] / a['n'], a['tn'] / a['n']
            terms_pooled.append((abs(pp - tp) + abs(pn - tn)) / (tp + tn + 1e-12))
        wp = float(np.mean(terms_pooled))
        out[f'trf_fullframe_perframe_{w}'] = pf
        out[f'trf_fullframe_windowpooled_{w}'] = wp
        print(f'  {w:5s}: per-frame-pooled {pf:.4f}   window-pooled {wp:.4f}')

    # ---- T2 report -------------------------------------------------------
    ratios, bks = {}, None
    b_k = np.where(S_tt > 0, S_tp / np.maximum(S_tt, 1e-30), np.nan)
    sl = slice(20, 101)
    for d in DOMAIN_NAMES:
        Tt = np.mean([s['TZ'] for s in spec_t[d]], axis=0)
        Tp = np.mean([s['TZ'] for s in spec_p[d]], axis=0)
        num, den = np.nansum(Tp[sl]), np.nansum(Tt[sl])
        ratios[d] = float(num / den) if abs(den) > 0 else float('nan')
    out['T2_TZ_ratio_k20_100'] = ratios
    out['T2_b_k_mean_20_100'] = float(np.nanmean(b_k[sl]))
    print('\n== T2: one-call co-spectra (population: full valid domain + '
          'regions; member+frame mean; k-sum 20..100) ==')
    print('  T_Z pred/truth: '
          + '  '.join(f'{d}={ratios[d]:.3f}' for d in DOMAIN_NAMES))
    print(f'  b(k)=ReS_tp/S_tt mean over k 20-100: '
          f'{out["T2_b_k_mean_20_100"]:.3f}')
    verdict = ('PASS' if abs(ratios['full'] - out['T2_b_k_mean_20_100']) < 0.15
               else 'FAIL-ESCALATE')
    out['T2_verdict'] = verdict
    print(f'  acceptance |ratio - b| < 0.15: {verdict}')

    # ---- T3 report -------------------------------------------------------
    print('\n== T3: one-sided budget split, dead (|Pi_t|<1e-3*wake rms) vs '
          'live px (population stated per row; train window) ==')
    t3 = {}
    for rn in REGION_NAMES:
        for pop in ('dead', 'live'):
            rows = [r for r in dead_acc if r['region'] == rn and r['pop'] == pop]
            if not rows:
                continue
            n = sum(r['npx'] for r in rows)
            e = {k: sum(r[k] for r in rows) / n for k in
                 ('Zt_pos', 'Zt_neg', 'Zp_pos', 'Zp_neg',
                  'Et_pos', 'Et_neg', 'Ep_pos', 'Ep_neg')}
            t3[f'{rn}_{pop}'] = dict(npx_mean_per_frame=n / max(len(rows), 1),
                                     **e)
            print(f'  {rn:>9s} {pop:4s} (px/frame~{n/max(len(rows),1):9.0f}): '
                  f'Z_pos t/p {e["Zt_pos"]:.4f}/{e["Zp_pos"]:.4f}  '
                  f'Z_neg t/p {e["Zt_neg"]:.4f}/{e["Zp_neg"]:.4f}  '
                  f'E_pos t/p {e["Et_pos"]:.4f}/{e["Ep_pos"]:.4f}')
    # dead share of the true budget (sum over regions)
    for q in ('Zt_pos', 'Zt_neg', 'Et_pos'):
        dead_sum = sum(t3[f'{rn}_dead'][q] * t3[f'{rn}_dead']['npx_mean_per_frame']
                       for rn in REGION_NAMES if f'{rn}_dead' in t3)
        live_sum = sum(t3[f'{rn}_live'][q] * t3[f'{rn}_live']['npx_mean_per_frame']
                       for rn in REGION_NAMES if f'{rn}_live' in t3)
        share = dead_sum / (dead_sum + live_sum + 1e-30)
        out[f'T3_dead_share_{q}'] = float(share)
        print(f'  dead-px share of TRUE {q}: {share:.3f} '
              f'({"OVERTURNS ignore-the-ripple" if share > 0.30 else "ok"})')
    out['T3'] = t3

    od = Path('yamls') / f'order_t_reconcile_{geom}'
    od.mkdir(parents=True, exist_ok=True)
    with open(od / 'summary.yaml', 'w') as f:
        yaml.safe_dump(json.loads(json.dumps(out)), f, sort_keys=False)
    print(f'\n[order_t] summary -> {od}/summary.yaml')


if __name__ == '__main__':
    main()
