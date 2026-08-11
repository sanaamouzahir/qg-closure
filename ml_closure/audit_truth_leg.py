"""audit_truth_leg.py -- PROVE, numerically, that every delivered truth leg
is the STORED product, and that the arm IC is that product's frame.

Sanaa 2026-08-07: "Confirm nowhere are we comparing with twin, only true
stored fDNS."  A statement is not a confirmation.  This is the measurement.

WHAT IT DOES
------------
(A) TRUTH-LEG RECONSTRUCTION.  For every delivered arm bundle the caller
    ships a small `expect` record carrying (i) the product FRAME INDICES
    that bundle says its truth leg was summed over and (ii) high-entropy
    reductions of the bundle's own `truth_s_om`, `truth_s_om2`,
    `truth_s_Zk` -- the total, the sum of squares, and 24 fixed pixels
    drawn from a seeded RNG.  This script re-accumulates the SAME
    quantities directly from `<MEMBER>/DNS_LES_s8_specg_jac32_dl15.npz`
    over those frames and compares.

    L008: the two sides come from genuinely different producers -- the
    bundle was written on a different host by a different script from the
    arm's own stored snapshot fields, and this recomputation reads only
    the shipped product.  The check CAN fail: had the accumulator been
    summed over twin frames, `truth_s_om2` would differ in the fourth
    significant figure at best (two chaotic realisations of the same
    statistics agree in the MEAN, never pixel by pixel), and the 24-pixel
    probe is what makes that visible rather than hidden inside a mean.

(B) ARM IC.  For every mseas reference arm, the first stored field of
    `fields.npz` at `t = t_start` is compared against the product frame at
    the same time: correlation, relative L2, and max|difference| on
    `m_rig`.  `nr_ref_run.py` builds the coarse IC AS that product frame
    (`om0 = C.om_bar[i0]`, and `t_start` is asserted to BE a stored frame),
    so rho = 1 and eps = 0 at `t_start` hold BY CONSTRUCTION.  This check
    is therefore NOT a test of that identity -- it is a test of the path
    between it and the recorder: the state construction, the spectral
    round trip and the f32 dump all sit in between and any of them could
    break it.  It is reported as what it is.

(C) CADENCE.  The product frame spacing, the arm dump spacing, the first
    metric row time and its offset from `t_start`, per member and arm --
    the numbers behind "rho does not start at 1 because no row exists at
    t_start".
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import metrics as M                                            # noqa: E402


def shell_machinery(N):
    kx = np.fft.rfftfreq(N) * N
    ky = np.fft.fftfreq(N) * N
    idx = np.rint(np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)).astype(int)
    w = np.full(kx.shape, 2.0)
    w[0] = 1.0
    if N % 2 == 0:
        w[-1] = 1.0
    return idx, np.broadcast_to(w, idx.shape), int(idx.max()) + 1


def rel(a, b):
    d = max(abs(float(b)), 1e-300)
    return abs(float(a) - float(b)) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ens', required=True)
    ap.add_argument('--expect', required=True)
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    ap.add_argument('--arm', action='append', default=[],
                    help='MEMBER:TOKEN=<run dir name> (repeatable)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    EXP = json.load(open(a.expect))
    rec = {'what': 'truth-leg audit: every delivered truth leg vs the '
                   'STORED product, recomputed here',
           'product': a.product, 'members': {}}

    arms_by_member = {}
    for spec in a.arm:
        head, run = spec.split('=', 1)
        mem, tok = head.split(':', 1)
        arms_by_member.setdefault(mem, {})[tok] = run

    for member, exp in EXP.items():
        mdir = os.path.join(a.ens, member)
        P = np.load(os.path.join(mdir, a.product), allow_pickle=True)
        OM = np.asarray(P['omega_bar'])[0]
        t_p = np.asarray(P['times'], np.float64)
        co = np.asarray(P['chi_obs_bar'], np.float64)[0]
        cs = np.asarray(P['chi_sponge_bar'], np.float64)[0]
        m_rig = (co <= 0.5) & (cs <= 1e-2)
        N = int(co.shape[-1])
        IDX, W2, NSH = shell_machinery(N)
        mf = m_rig.astype(np.float64)
        px = np.asarray(exp['probe_px'], int)
        out = {'product_frames': int(t_p.size),
               'product_frame_dt': float(np.median(np.diff(t_p))),
               'm_rig_px': int(m_rig.sum()), 'arms': {}}
        print(f'=== {member}: {t_p.size} product frames, dt '
              f'{out["product_frame_dt"]:.4f}', flush=True)

        for tok, d in exp['arms'].items():
            # the frames the bundle SAYS its truth leg used
            if 'truth_frame_index' in d:
                j = np.asarray(d['truth_frame_index'], int)
                how = 'bundle truth_frame_index'
            else:
                tt = np.asarray(d['truth_times'], np.float64)
                # L024: temporal selection goes through metrics.nearest_frame
                # with an explicit tolerance -- half the product frame
                # spacing, beyond which there IS no matching frame and
                # pairing silently across the gap is the two-fDNS-curve bug.
                tolp = 0.5 * out['product_frame_dt']
                j = np.array([M.nearest_frame(
                    t_p, x, tol=tolp,
                    where='%s/%s truth_times' % (member, tok))[0]
                    for x in tt])
                how = 'nearest product frame to bundle truth_times'
                off = float(np.abs(tt - t_p[j]).max())
            r = {'kind': d['kind'], 'truth_leg_declared': d['truth_leg'],
                 'n_stats': d['n_stats'], 'n_frames_used': int(j.size),
                 'frame_source': how,
                 'twin_keys_in_bundle': d['files_with_twin']}
            if 'truth_times' in d:
                r['max_time_offset_vs_product_grid'] = off
            assert int(j.size) == int(d['n_stats']), (
                f'{member}/{tok}: {j.size} frames against n_stats '
                f'{d["n_stats"]}')
            s_om = np.zeros((N, N)); s_om2 = np.zeros((N, N))
            s_Zk = np.zeros(NSH)
            for i in j:
                w = np.asarray(OM[i], np.float64)
                s_om += w
                s_om2 += w * w
                s_Zk += np.bincount(
                    IDX.ravel(),
                    (np.abs(np.fft.rfft2(w * mf, norm='forward')) ** 2
                     * W2).ravel(), minlength=NSH)[:NSH]
            for key, arr in (('truth_s_om', s_om), ('truth_s_om2', s_om2),
                             ('truth_s_Zk', s_Zk)):
                if key not in d:
                    continue
                e = d[key]
                c = {'rel_sum': rel(arr.sum(), e['sum']),
                     'rel_sumsq': rel((arr * arr).sum(), e['sumsq'])}
                if arr.ndim == 2 and 'probe' in e:
                    got = np.array([arr[i, k] for i, k in px])
                    want = np.asarray(e['probe'], np.float64)
                    sc = max(float(np.abs(want).max()), 1e-300)
                    c['probe_max_abs_diff'] = float(np.abs(got - want).max())
                    c['probe_max_rel'] = float(
                        np.abs(got - want).max() / sc)
                    c['probe_corr'] = float(np.corrcoef(got, want)[0, 1])
                if arr.ndim == 1 and 'head' in e:
                    got = arr[:12]
                    want = np.asarray(e['head'], np.float64)
                    sc = max(float(np.abs(want).max()), 1e-300)
                    c['head_max_rel'] = float(np.abs(got - want).max() / sc)
                c['MATCH'] = bool(max(c['rel_sum'], c['rel_sumsq'],
                                      c.get('probe_max_rel', 0.0),
                                      c.get('head_max_rel', 0.0)) < 1e-9)
                r[key] = c
            r['VERDICT'] = ('the truth leg IS the stored product over these '
                            'frames'
                            if all(r[k]['MATCH'] for k in
                                   ('truth_s_om', 'truth_s_om2',
                                    'truth_s_Zk') if k in r)
                            else 'MISMATCH -- NOT the stored product')
            out['arms'][tok] = r
            print(f'  [{tok}] {r["kind"]:9s} n={r["n_frames_used"]:4d}  '
                  f'{r["VERDICT"]}', flush=True)

        # ---- (B) the arm IC against the product frame at t_start --------
        for tok, run in arms_by_member.get(member, {}).items():
            d = os.path.join(mdir, run)
            fz = np.load(os.path.join(d, 'fields.npz'))
            mj = json.load(open(os.path.join(d, 'meta.json')))
            t0 = float(mj['t_start'])
            ta = np.asarray(fz['t'], np.float64).ravel()
            # L024: the arm IC must sit ON a product frame; tolerance is
            # half the product spacing, past which this is a different time.
            i0, _, _ = M.nearest_frame(
                t_p, t0, tol=0.5 * out['product_frame_dt'],
                where='%s arm-IC t_start' % member)
            wa = np.asarray(fz['omega'], np.float64)[0]
            wt = np.asarray(OM[i0], np.float64)
            v = m_rig
            aa, bb = wa[v] - wa[v].mean(), wt[v] - wt[v].mean()
            ic = {'run_dir': d, 't_start_meta': t0,
                  'first_dump_t': float(ta[0]),
                  'product_frame_index': i0,
                  'product_frame_t': float(t_p[i0]),
                  'first_dump_is_t_start': bool(abs(ta[0] - t0) < 1e-9),
                  'corr_on_m_rig': float((aa * bb).sum()
                                         / np.sqrt((aa * aa).sum()
                                                   * (bb * bb).sum())),
                  'rel_l2_on_m_rig': float(np.linalg.norm(wa[v] - wt[v])
                                           / np.linalg.norm(wt[v])),
                  'max_abs_diff_on_m_rig': float(np.abs(wa[v]
                                                        - wt[v]).max()),
                  'rms_truth_on_m_rig': float(np.sqrt((wt[v] ** 2).mean())),
                  'note': ('nr_ref_run builds the coarse IC AS this product '
                           'frame (om0 = C.om_bar[i0]) and asserts t_start '
                           'IS a stored frame, so rho = 1 / eps = 0 hold BY '
                           'CONSTRUCTION.  What this measures is the path '
                           'between that identity and the recorder -- state '
                           'construction, spectral round trip, f32 dump.'),
                  'arm_dump_dt': float(np.median(np.diff(ta)))
                  if ta.size > 2 else None}
            # ---- (C) cadence: the first metric row and its offset
            pcsv = os.path.join(d, 'progress.csv')
            if os.path.exists(pcsv):
                rows = list(csv.DictReader(open(pcsv)))
                tt = [float(x['t']) for x in rows if x.get('t')]
                if tt:
                    ic['first_metric_row_t'] = tt[0]
                    ic['first_metric_row_offset_from_t_start'] = tt[0] - t0
                    ic['metric_row_dt'] = (float(np.median(np.diff(tt)))
                                           if len(tt) > 2 else None)
                    ck = next((k for k in rows[0]
                               if k in ('corr', 'fdns_rig_corr')), None)
                    if ck:
                        ic['first_metric_row_corr'] = float(rows[0][ck])
            out.setdefault('ic', {})[tok] = ic
            print(f'  [IC {tok}] corr {ic["corr_on_m_rig"]:.12f}  relL2 '
                  f'{ic["rel_l2_on_m_rig"]:.3e}  first row t+'
                  f'{ic.get("first_metric_row_offset_from_t_start", float("nan")):.3f}',
                  flush=True)

        rec['members'][member] = out

    with open(a.out, 'w') as f:
        json.dump(rec, f, indent=1, default=float)
    print('[done] wrote ' + a.out, flush=True)


if __name__ == '__main__':
    main()
