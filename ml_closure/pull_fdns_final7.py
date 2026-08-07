"""Re-extract every lockstep rollout arm against the STORED fDNS product.

Runs ON ORCD (numpy only).  Reads only; writes /home/sanaamz/pull_fdns/.

WHY THIS EXISTS.  Each lockstep run scored itself against a fine twin the
rig re-integrated alongside it.  That twin's restart IC is stored in
float32, so it advances in f64 from a ~1e-7 perturbed start and separates
from the stored record on the Lyapunov clock -- measured corr(twin, DNS)
0.9994 at 3 T_shed, 0.089 at 8, -0.050 at 20.  An arm-vs-twin score is an
exact statement about the ARM and the machinery; it is NOT a statement
about reproducing filtered DNS beyond ~3 T_shed.  Sanaa, 2026-08-07:
every plot is regenerated against the real stored truth.

WHAT IS AND IS NOT SALVAGEABLE.  `stats.npz`'s truth accumulators were
summed against the twin frame by frame; they cannot be re-paired after
the fact and NO attempt is made to salvage them.  Instead both legs are
re-averaged HERE over the SAME paired frame set, so `n` is identical for
arm and truth and the two are never mixed across populations or counts.
Quantities the snapshots do not carry are left out entirely and stay
`vs twin` in the plotter, labelled as such -- never silently filled.

L004: the product is consumed through the shipped keys (`omega_bar`,
`ubar`, `vbar`, `times`, `U_snap`, `chi_obs_bar`, `chi_sponge_bar`), the
same path `dns_fdns_staging/accum_coarse.py` uses.  Nothing is rebuilt.
Its sha256 is recorded in every bundle.

PAIRING.  Each arm snapshot is paired with the product frame NEAREST in
time.  The per-frame offset and the max over the set are recorded, and
the job FAILS if the max exceeds the tolerance rather than pairing
silently across a gap.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

DATA = '/home/sanaamz/qg-data/SGS_closure_ensemble_noreflection'
OUT = '/home/sanaamz/pull_fdns'
PRODUCT = 'DNS_LES_s8_specg_jac32_dl15.npz'

# tag -> (member, run dir, NR_SGS mode, slurm job, hou-li, T_shed, t_start)
RUNS = [
    ('02_jonly_true_subgrid', 'FPC-const', 'NR_SGSONLY_20P',
     'sgsonly', 19796664, False),
    ('02_companion_houli', 'FPC-const', 'NR_HL_SGSONLY',
     'sgsonly', 19805156, True),
    ('03_nn_brinkman_houli_sponge', 'FPC-const', 'NR_HL_NN',
     'hybrid', 19800387, True),
    ('06_commut', 'FPC-const', 'NR_E_OPENLOOP_COMMUT_3P',
     'commut', 19780346, False),
    ('07_subgrid_plus_brinkman', 'FPC-const', 'NR_SGSBRINK_20P',
     'sgs_brink', 19819710, False),
    ('cape_07_subgrid_plus_brinkman', 'FPCape-const', 'NR_SGSBRINK_11P',
     'sgs_brink', None, False),
    ('sub_07_subgrid_plus_brinkman', 'FPSub-sail_3900', 'NR_SGSBRINK_8P',
     'sgs_brink', None, False),
    ('08_subgrid_houli_20p', 'FPC-const', 'NR_HL_SGSONLY_20P',
     'sgsonly', 19828745, True),
]


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def snapshot_frames(z):
    """(prefix, t) for every stored snapshot, sorted by time."""
    out = []
    for k in z.files:
        if k.startswith('step') and k.endswith('_t'):
            out.append((k[:-2], float(z[k])))
    return sorted(out, key=lambda p: p[1])


def shell_index(n):
    kx = np.fft.rfftfreq(n) * n
    ky = np.fft.fftfreq(n) * n
    idx = np.rint(np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)).astype(int)
    w = np.full(kx.shape, 2.0)
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    return idx, np.broadcast_to(w, idx.shape).copy()


def reduce_run(tag, member, run, mode, job, houli):
    d = os.path.join(DATA, member, run)
    mdir = os.path.join(DATA, member)
    ppath = os.path.join(mdir, PRODUCT)
    meta = json.load(open(os.path.join(d, 'meta.json')))

    # ---- the stored product, through the shipped keys only (L004)
    P = np.load(ppath, allow_pickle=True)
    p_t = np.asarray(P['times'], np.float64)
    co = np.asarray(P['chi_obs_bar'][0], np.float64)
    cs = np.asarray(P['chi_sponge_bar'][0], np.float64)
    m_rig = (co <= 0.5) & (cs <= 1e-2)

    S = np.load(os.path.join(d, 'snapshots.npz'), allow_pickle=True)
    fr = snapshot_frames(S)
    if not fr:
        raise RuntimeError('%s: no snapshots stored' % tag)

    # ---- pair each arm frame to the NEAREST product frame
    pre = [p for p, _ in fr]
    a_t = np.array([t for _, t in fr], np.float64)
    j = np.array([int(np.argmin(np.abs(p_t - t))) for t in a_t])
    off = a_t - p_t[j]
    dt_prod = float(np.median(np.diff(p_t))) if len(p_t) > 1 else 0.0
    tol = 0.5 * dt_prod if dt_prod > 0 else 1e-9
    if np.abs(off).max() > tol:
        raise RuntimeError(
            '%s: max pairing offset %.6f exceeds tolerance %.6f (product '
            'frame spacing %.6f). Refusing to pair across a gap.'
            % (tag, np.abs(off).max(), tol, dt_prod))

    n = len(fr)
    N = int(co.shape[-1])
    idx, wgt = shell_index(N)
    nsh = int(idx.max()) + 1
    mf = m_rig.astype(np.float64)

    acc = {}
    for leg in ('arm', 'fdns'):
        for q in ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv'):
            acc['%s_%s' % (leg, q)] = np.zeros((N, N), np.float64)
        acc['%s_s_Zk' % leg] = np.zeros(nsh, np.float64)
    acc['arm_s_TZ'] = np.zeros(nsh, np.float64)

    for i, p in enumerate(pre):
        # arm leg: the run's own saved fields
        wa = np.asarray(S[p + '_omega_arm'], np.float64)
        ua = np.asarray(S[p + '_u'], np.float64)
        va = np.asarray(S[p + '_v'], np.float64)
        # fDNS leg: the STORED product at the paired frame
        wt = np.asarray(P['omega_bar'][0][j[i]], np.float64)
        ut = np.asarray(P['ubar'][0][j[i]], np.float64)
        vt = np.asarray(P['vbar'][0][j[i]], np.float64)
        for leg, (w_, u_, v_) in (('arm', (wa, ua, va)),
                                  ('fdns', (wt, ut, vt))):
            acc['%s_s_om' % leg] += w_
            acc['%s_s_om2' % leg] += w_ * w_
            acc['%s_s_u' % leg] += u_
            acc['%s_s_u2' % leg] += u_ * u_
            acc['%s_s_v' % leg] += v_
            acc['%s_s_v2' % leg] += v_ * v_
            acc['%s_s_uv' % leg] += u_ * v_
            F = np.fft.rfft2(w_ * mf) / N ** 2
            acc['%s_s_Zk' % leg] += np.bincount(
                idx.ravel(), ((np.abs(F) ** 2) * wgt).ravel(),
                minlength=nsh)[:nsh]
        if p + '_Pi' in S.files:
            Fw = np.fft.rfft2(wa * mf) / N ** 2
            FP = np.fft.rfft2(np.asarray(S[p + '_Pi'], np.float64) * mf) / N**2
            acc['arm_s_TZ'] += np.bincount(
                idx.ravel(), ((np.conj(Fw) * FP).real * wgt).ravel(),
                minlength=nsh)[:nsh]

    out = dict(acc)
    out.update(
        case_tag=tag, member=member, run_dir=d, host='ORCD', kind='lockstep',
        mode=mode, houli=bool(houli), job=(job if job is not None else -1),
        n_stats=n, n_frames_paired=n,
        frame_times_arm=a_t, frame_times_fdns=p_t[j],
        pairing_offset=off, pairing_offset_max=float(np.abs(off).max()),
        pairing_tolerance=float(tol), product_frame_dt=dt_prod,
        product=PRODUCT, product_sha256=sha256(ppath),
        m_rig=m_rig, n_m_rig=int(m_rig.sum()),
        U_snap=np.asarray(P['U_snap'], np.float64)[j],
        meta_json=json.dumps(meta), shell_count=np.bincount(
            idx.ravel(), minlength=nsh)[:nsh])

    # panel frames: first and last paired snapshot, BOTH truth legs, so
    # `vs fDNS` and `vs twin` come out of one file and can never be
    # confused for one another downstream.
    for name, i in (('short', 0), ('long', n - 1)):
        p = pre[i]
        out[name + '_t'] = a_t[i]
        out[name + '_t_fdns'] = p_t[j[i]]
        out[name + '_arm'] = np.asarray(S[p + '_omega_arm'], np.float64)
        out[name + '_fdns'] = np.asarray(P['omega_bar'][0][j[i]], np.float64)
        out[name + '_twin'] = np.asarray(S[p + '_omega_truth'], np.float64)
        if p + '_Pi' in S.files:
            out[name + '_Pi'] = np.asarray(S[p + '_Pi'], np.float64)

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, tag + '.npz'), **out)
    print('%-32s n=%-5d max|offset|=%.3e tol=%.3e  m_rig=%d  %s'
          % (tag, n, np.abs(off).max(), tol, m_rig.sum(), out['product_sha256'][:12]),
          flush=True)


def main():
    only = sys.argv[1:] or None
    ok, skipped = [], []
    for tag, member, run, mode, job, houli in RUNS:
        if only and tag not in only:
            continue
        d = os.path.join(DATA, member, run)
        if not os.path.isdir(d):
            skipped.append((tag, 'run directory absent'))
            continue
        if not os.path.exists(os.path.join(DATA, member, PRODUCT)):
            skipped.append((tag, 'stored product absent for ' + member))
            continue
        try:
            reduce_run(tag, member, run, mode, job, houli)
            ok.append(tag)
        except Exception as e:                                # noqa: BLE001
            skipped.append((tag, '%s: %s' % (type(e).__name__, e)))
    print('\nEXTRACTED %d' % len(ok))
    for t, why in skipped:
        print('SKIPPED   %-32s %s' % (t, why))
    if not ok:
        raise SystemExit('nothing extracted')


if __name__ == '__main__':
    main()
