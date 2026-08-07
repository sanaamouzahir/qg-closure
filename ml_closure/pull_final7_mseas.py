"""Reduce the mseas coarse-reference rollout arms to one .npz per case.

Runs ON mseas (numpy only).  Reads only; writes to
$ROOT/nn_rollout_pull/final7/.

Two kinds of run live here and they are reduced differently, which is
the whole point of this file:

  (a) runs that carried the stats recorder (`stats.npz`) -- the NN arm.
      Their accumulators are copied VERBATIM, exactly as the ORCD
      lockstep arms are.  Nothing is recomputed (L009).

  (b) runs that stored only field dumps (`fields.npz`) -- the no-closure
      and Smagorinsky references.  For these the moment maps and shell
      spectra are BUILT HERE from the 48 stored dumps, and the truth leg
      is built from the same product the run's own progress metrics were
      measured against, at the frames nearest the dump times.  n = 48 is
      written into the output and must be printed on every curve so a
      48-frame average is never silently mixed with a 2259-frame one.
      This is a genuine time average over the full 20-period horizon, not
      a snapshot -- a single frame cannot support a column r.m.s. because
      the instantaneous wake is a chain of discrete cores and a column
      landing between two of them has a near-null r.m.s.

Spectral convention for (b) is taken from the production recorder
(nr_perfect_run.py) and its helpers are IMPORTED from metrics.py rather
than reimplemented (L011):

    s_Zk(k) = shellsum |rfft2(omega * m, norm='forward')|^2
    s_Zk_ap = the same on the Hann-apodised window (independent check)
    E(k)    = energy_from_enstrophy(s_Zk, k_phys)   <- the reported E,
              per the metric-v4 ruling; the sharp velocity s_Ek inflates
              up to 17x at Nyquist and is diagnostic only.

with m the training valid mask, valid-zeroed BEFORE the transform and
the SAME window on both legs (CONVENTIONS 2, L013), and the half-spectrum
weight w2 (=2 on the interior rfft columns) that the recorder uses.
Verified against the recorder by construction: the same helper functions,
the same weights, the same mask.

Velocity convention: the rig's dumps are ROTATIONAL (the run's own header
states the total streamwise velocity is u + U_inf, with U_inf stored per
dump).  The product's ubar/vbar convention is DETECTED here from the
far-upstream mean rather than assumed, and the detection result is
written into the output so the plotter can state it.
"""
import json
import os
import sys

import numpy as np

ROOT = '/gdata/projects/ml_scope/Closure_modeling/QG-closure'
CODE = os.path.join(ROOT, 'qg-sgs-closure', 'ml_closure')
ENS = os.path.join(ROOT, 'qg-simple-package-stable', 'src', 'qg', 'outputs',
                   'SGS_closure_ensemble_noreflection')
OUT = os.path.join(ROOT, 'nn_rollout_pull', 'final7')
sys.path.insert(0, CODE)
import metrics as M                                            # noqa: E402

MEMBER = 'FPC-const'
PRODUCT = 'DNS_LES_s8_specg_jac32_dl15.npz'
T_SHED = 2.9724018557226906
T_START = 45.09
PANEL_PERIODS = 3.0
D_OB = 1.24840877940353
L_DOM = 25.132741228718345
N = 256

# case tag -> (run dir, kind, description of the evidence used)
RUNS = [
    ('01_smagorinsky', 'NR_ref_smag_cs0.15_20p', 'dumps'),
    ('01_smagorinsky_houli', 'NR_ref_smag_cs0.15_houli_20p', 'dumps'),
    ('04_nn_houli', 'NR_ref_nn_houli', 'stats'),
    ('05_coarse_houli', 'NR_ref_none_houli', 'dumps'),
    ('05_companion_nofilter', 'NR_ref_none', 'dumps'),
]

MOMENT = ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv')
SHELL = ('s_Zk', 's_Ek', 's_Zk_ap', 's_Ek_ap', 's_TZ', 's_TE', 'E_from_Z')
SCALAR = ('n_stats', 'k_dealias_idx', 'taper_w2')
GRID = ('k_phys_shell', 'shell_count', 'valid', 'taper', 'stat_times',
        'U_series')


class Sheller(object):
    """Shell binning identical to the production recorder's."""

    def __init__(self, n, l_dom):
        ky = np.fft.fftfreq(n, 1.0 / n)[:, None]
        kx = np.fft.rfftfreq(n, 1.0 / n)[None, :]
        km = np.sqrt(ky ** 2 + kx ** 2)
        self.kint = np.rint(km).astype(np.int64)
        self.nk = int(self.kint.max()) + 1
        w2 = np.ones((n, n // 2 + 1))
        w2[:, 1:] = 2.0
        w2[:, -1] = 1.0
        self.w2 = w2
        self.flat = self.kint.ravel()
        self.count = np.bincount(self.flat, minlength=self.nk)[:self.nk]
        self.k_phys = np.arange(self.nk) * 2.0 * np.pi / l_dom

    def __call__(self, x2d):
        return np.bincount(self.flat, (x2d * self.w2).ravel(),
                           minlength=self.nk)[:self.nk]


def _truth_frames(prod, times):
    """Index of the product frame nearest each dump time, and the offsets."""
    tt = np.asarray(prod['times'], float)
    idx = np.array([int(np.argmin(np.abs(tt - t))) for t in times])
    return idx, tt[idx] - np.asarray(times, float)


def reduce_dumps(tag, run):
    d = os.path.join(ENS, MEMBER, run)
    meta = json.load(open(os.path.join(d, 'meta.json')))
    Z = np.load(os.path.join(d, 'fields.npz'))
    prod = np.load(os.path.join(ENS, MEMBER, PRODUCT), allow_pickle=True)

    t = np.asarray(Z['t'], float).ravel()
    valid = ((np.asarray(prod['chi_obs_bar'], float)[0] <= 0.5)
             & (np.asarray(prod['chi_sponge_bar'], float)[0] <= 1e-2))
    # the mask the run itself stored must be the mask used here (L008:
    # compare the recomputed value against the STORED artifact)
    assert (np.asarray(Z['valid'], bool) == valid).all(), \
        '%s: stored valid mask != mask recomputed from the product' % run

    idx, off = _truth_frames(prod, t)
    om_t = np.asarray(prod['omega_bar'], float)[0][idx]
    u_t = np.asarray(prod['ubar'], float)[0][idx]
    v_t = np.asarray(prod['vbar'], float)[0][idx]
    U = np.asarray(prod['U_snap'], float)[idx]

    # velocity convention of the product: detected, never assumed.
    up = valid.copy()
    up[:, 40:] = False                       # far-upstream valid columns
    u_up = float(u_t[:, up].mean())
    total = abs(u_up) > 0.5 * float(np.mean(U))
    if total:
        u_t = u_t - U[:, None, None]         # -> rotational, as the arm is

    om_a = np.asarray(Z['omega'], float)
    u_a = np.asarray(Z['u'], float)
    v_a = np.asarray(Z['v'], float)

    sh = Sheller(N, L_DOM)
    tap = M.taper_window(valid, M.taper_width_cells(D_OB, L_DOM / N))
    o = dict(case_tag=tag, run_dir=d, host='mseas', kind='dumps',
             meta_json=json.dumps(meta), member=MEMBER,
             T_shed=T_SHED, t_start=T_START, valid=valid, taper=tap,
             taper_w2=float((tap ** 2).mean()),
             k_phys_shell=sh.k_phys, shell_count=sh.count,
             n_stats=np.int64(len(t)), stat_times=t, U_series=U,
             truth_frame_index=idx, truth_time_offset=off,
             product_velocity_total=bool(total),
             product_upstream_u_mean=u_up)

    for leg, (om, uu, vv) in (('arm', (om_a, u_a, v_a)),
                              ('truth', (om_t, u_t, v_t))):
        acc = {k: np.zeros((N, N)) for k in MOMENT}
        zk = np.zeros(sh.nk)
        zk_ap = np.zeros(sh.nk)
        ek = np.zeros(sh.nk)
        for j in range(len(t)):
            w, a, b = om[j], uu[j], vv[j]
            acc['s_om'] += w
            acc['s_om2'] += w * w
            acc['s_u'] += a
            acc['s_u2'] += a * a
            acc['s_v'] += b
            acc['s_v2'] += b * b
            acc['s_uv'] += a * b
            zk += sh(np.abs(np.fft.rfft2(w * valid, norm='forward')) ** 2)
            zk_ap += sh(np.abs(np.fft.rfft2(w * tap, norm='forward')) ** 2)
            ek += sh(np.abs(np.fft.rfft2(a * valid, norm='forward')) ** 2
                     + np.abs(np.fft.rfft2(b * valid, norm='forward')) ** 2)
        for k, vv2 in acc.items():
            o['%s_%s' % (leg, k)] = vv2
        o['%s_s_Zk' % leg] = zk
        o['%s_s_Zk_ap' % leg] = zk_ap
        o['%s_s_Ek' % leg] = ek
        o['%s_E_from_Z' % leg] = M.energy_from_enstrophy(zk, sh.k_phys)

    # panels
    tp = T_START + PANEL_PERIODS * T_SHED
    js = int(np.argmin(np.abs(t - tp)))
    o['short_t'] = t[js]
    o['short_arm'] = om_a[js]
    o['short_truth'] = om_t[js]
    o['short_truth_offset'] = off[js]
    jl = int(len(t) - 1)
    o['long_t'] = t[jl]
    o['long_arm'] = om_a[jl]
    o['long_truth'] = om_t[jl]
    o['long_truth_offset'] = off[jl]
    o['n_snapshots'] = np.int64(len(t))
    o['snapshot_times'] = t
    if 'Pi' in Z.files:
        o['short_Pi'] = np.asarray(Z['Pi'], float)[js]
        o['long_Pi'] = np.asarray(Z['Pi'], float)[jl]
    return o


def reduce_stats(tag, run):
    d = os.path.join(ENS, MEMBER, run)
    meta = json.load(open(os.path.join(d, 'meta.json')))
    S = np.load(os.path.join(d, 'stats.npz'), allow_pickle=True)
    P = np.load(os.path.join(d, 'snapshots.npz'), allow_pickle=True)
    o = dict(case_tag=tag, run_dir=d, host='mseas', kind='stats',
             meta_json=json.dumps(meta), member=MEMBER,
             T_shed=T_SHED, t_start=T_START)
    for leg in ('arm', 'truth'):
        for k in MOMENT + SHELL:
            key = '%s_%s' % (leg, k)
            if key in S.files:
                o[key] = np.asarray(S[key])
    for k in SCALAR + GRID:
        if k in S.files:
            o[k] = np.asarray(S[k])

    fr = sorted([(k[:-2], float(P[k])) for k in P.files
                 if k.endswith('_t') and k.startswith('frame')],
                key=lambda p: p[1])
    tp = T_START + PANEL_PERIODS * T_SHED
    j = int(np.argmin([abs(t - tp) for _, t in fr]))
    o['short_t'] = fr[j][1]
    o['short_arm'] = np.asarray(P[fr[j][0] + '_omega_arm'], float)
    o['short_truth'] = np.asarray(P[fr[j][0] + '_omega_truth'], float)
    o['long_t'] = fr[-1][1]
    o['long_arm'] = np.asarray(P[fr[-1][0] + '_omega_arm'], float)
    o['long_truth'] = np.asarray(P[fr[-1][0] + '_omega_truth'], float)
    o['n_snapshots'] = np.int64(len(fr))
    o['snapshot_times'] = np.array([t for _, t in fr])
    return o


def main():
    os.makedirs(OUT, exist_ok=True)
    for tag, run, kind in RUNS:
        d = os.path.join(ENS, MEMBER, run)
        if not os.path.exists(os.path.join(d, 'meta.json')):
            print('%-28s %-32s ABSENT -- skipped' % (tag, run), flush=True)
            continue
        o = reduce_dumps(tag, run) if kind == 'dumps' else reduce_stats(tag, run)
        p = os.path.join(OUT, tag + '.npz')
        np.savez_compressed(p, **o)
        print('%-28s %-32s kind=%-6s n_stats=%-5s short_t=%.3f (%.3f T)  '
              'long_t=%.3f (%.3f T)  %.1f MB'
              % (tag, run, kind, o.get('n_stats'), float(o['short_t']),
                 (float(o['short_t']) - T_START) / T_SHED, float(o['long_t']),
                 (float(o['long_t']) - T_START) / T_SHED,
                 os.path.getsize(p) / 1e6), flush=True)
        if o.get('kind') == 'dumps':
            print('      product velocity total=%s (upstream mean u = %+.4f)'
                  % (o['product_velocity_total'],
                     o['product_upstream_u_mean']), flush=True)


if __name__ == '__main__':
    main()
