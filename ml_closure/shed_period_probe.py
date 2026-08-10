"""Measure the WAKE SHEDDING PERIOD of one member from its own in-loop
records, and report it beside the DEFINED T_shed the figures are drawn in.

The two are different objects and the campaign has already been bitten by
conflating them (FINAL_ROLLOUT_PROVENANCE F2).  `T_shed` on an axis is a
NON-DIMENSIONALISATION -- D/(0.21 U) on a constant member, and the MEAN of
D/(0.21 U(t)) over [t_start, record end] on a modulated one
(nr_common.mean_shed_period).  The physical shedding period is a
MEASUREMENT, and on FPC-const it is 1.58x the defined value.

ON A MODULATED-INFLOW MEMBER A GLOBAL ARGMAX IS NOT A SHEDDING
MEASUREMENT.  The inflow itself carries power -- FPC-telS-A's telegraph
has a dwell of ~12 t.u. -- so the largest peak in C_L or in a wake probe
can be the FORCING, not the wake.  This script therefore reports, for
every signal, the periodogram argmax AND the inlet U(t)'s own spectrum on
the same window and estimator, so the two can be told apart; and it
reports the U-spectrum's argmax explicitly rather than leaving the reader
to assume the wake peak is a wake peak.  Nothing here decides anything:
it prints the numbers a verdict would have to be built on.

L009 -- `spectrum_peak` is IMPORTED from force_extraction.py, the module
that already rules this estimator (mean removed, Hanning window,
periodogram, argmax over bins 1..N/2).

    python shed_period_probe.py --member <dir> --t0 44.55 --t1 119.7 \
        --t-shed 2.815435513740509
"""
import argparse
import json
import os

import numpy as np

from force_extraction import spectrum_peak


def _peak(t, x, label):
    """argmax period, plus the half-power band and the peak-to-mean power
    so a BROAD peak cannot be quoted as a sharp one."""
    t = np.asarray(t, float).ravel()
    x = np.asarray(x, float)
    # scalars.npz stores some series with a trailing singleton axis; a
    # component series is taken as the FIRST column and the shape is
    # reported, never silently flattened across components.
    if x.ndim > 1:
        x = x.reshape(x.shape[0], -1)[:, 0]
    x = x.ravel()
    n = min(t.size, x.size)
    t, x = t[:n], x[:n]
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    if t.size < 16:
        return {'signal': label, 'why': 'fewer than 16 samples'}
    dt = float(np.median(np.diff(t)))
    span = float(t[-1] - t[0])
    # POPULATION (L001): this is a 1-D TIME series, not a field, so the
    # population is the TIME WINDOW -- [t0, t1] as passed, n samples, span
    # and df all returned below and printed with every number.  There is no
    # spatial mask to apply and none is implied: every signal here is a
    # domain integral (F, C) or a single inlet value that the producing run
    # already reduced.  The Hanning window is the SPECTRAL window and is
    # stated as such (L013): it is applied identically to every signal
    # including the inlet control, so the comparison between them is
    # like-for-like.
    y = x - x.mean()
    w = np.hanning(y.size)
    P = np.abs(np.fft.rfft(y * w)) ** 2
    f = np.fft.rfftfreq(y.size, dt)
    i = int(np.argmax(P[1:])) + 1
    half = np.where(P[1:] >= 0.5 * P[i])[0] + 1
    lo, hi = f[half.min()], f[half.max()]
    return {'signal': label, 'n': int(y.size), 'dt': dt, 'span': span,
            'df': 1.0 / span if span > 0 else None,
            'T_argmax': float(1.0 / f[i]) if f[i] > 0 else None,
            'half_power_T': [float(1.0 / hi) if hi > 0 else None,
                             float(1.0 / lo) if lo > 0 else None],
            'peak_over_mean_power': float(P[i] / P[1:].mean()),
            # force_extraction.spectrum_peak(x, t) -> (f_peak, f, P); the
            # ARGUMENT ORDER is (series, time) and the return is a TUPLE.
            # Both were got wrong here once; the value is the reciprocal of
            # element 0, and it must agree with T_argmax above -- two paths
            # to one number, so a disagreement is a defect (L009).
            'T_from_force_extraction': _fe_period(x, t)}


def _fe_period(x, t):
    f0 = spectrum_peak(x, t)[0]
    return float(1.0 / f0) if np.isfinite(f0) and f0 > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--t0', type=float, required=True)
    ap.add_argument('--t1', type=float, required=True)
    ap.add_argument('--t-shed', type=float, required=True)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    m = a.member
    out = {'member': os.path.basename(m.rstrip('/')),
           'window': [a.t0, a.t1], 'T_shed_defined': a.t_shed,
           'T_shed_definition': ('MEAN of D/(0.21 U(t)) over '
                                 '[t_start, record end] -- a '
                                 'NON-DIMENSIONALISATION, not a measurement'),
           'signals': []}

    z = np.load(os.path.join(m, 'scalars.npz'), allow_pickle=True)
    keys = list(z.files)
    out['scalars_keys'] = keys
    t = np.asarray(z['t'], float) if 't' in keys else None
    if t is not None:
        sel = (t >= a.t0) & (t <= a.t1)
        for k in ('Fy', 'Fx', 'Cl_inst', 'Cd_inst'):
            if k in keys:
                out['signals'].append(_peak(t[sel],
                                            np.asarray(z[k], float)[sel], k))

    tab = np.load(os.path.join(m, 'U_of_t.npz'), allow_pickle=True)
    tt, UU = np.asarray(tab['t'], float), np.asarray(tab['U'], float)
    s = (tt >= a.t0) & (tt <= a.t1)
    out['inlet'] = _peak(tt[s], UU[s], 'U(t) INLET -- the forcing itself')
    out['inlet_stats'] = {'min': float(UU[s].min()), 'max': float(UU[s].max()),
                          'mean': float(UU[s].mean()),
                          'n_switches': int((np.diff(UU[s]) != 0).sum())}
    # the defined T_shed, RE-DERIVED here from the inlet table (L008: the
    # rigs computed it independently and wrote it into their meta.json)
    D = None
    p = os.path.join(m, 'DNS_LES_s8_specg_jac32_dl15.npz')
    if os.path.exists(p):
        q = np.load(p, allow_pickle=True)
        co = np.asarray(q['chi_obs_bar'], float)[0]
        L = 25.132741228718345
        dxg = L / co.shape[-1]
        D = 2.0 * np.sqrt((co > 0.5).sum() * dxg * dxg / np.pi)
    if D is not None:
        out['D_from_coarse_chi'] = float(D)
        out['T_shed_recomputed'] = float(np.mean(D / (0.21 * UU[s])))
        out['T_shed_recomputed_minus_defined'] = float(
            out['T_shed_recomputed'] - a.t_shed)
        out['T_shed_from_mean_U'] = float(D / (0.21 * UU[s].mean()))
        out['T_shed_at_U_nominal_2'] = float(D / (0.21 * 2.0))
    print(json.dumps(out, indent=1))
    if a.out:
        open(a.out, 'w').write(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
