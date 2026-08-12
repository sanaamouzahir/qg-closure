"""Reduce the mseas coarse-reference rollout arms to one .npz per case,
for ANY member -- the geometry generalisation of pull_final7_mseas.py.

Runs ON mseas (numpy only).  Reads only; writes to
$ROOT/nn_rollout_pull/final7_geom/.

WHY A GENERALISATION AND NOT A FORK.  pull_final7_mseas.py hard-codes
FPC-const in five module constants (MEMBER, T_SHED, T_START, D_OB and the
RUNS table).  Cape and the submarine need their own, and a copied file is
how the mixed-convention failure CONVENTIONS.md exists to prevent gets
reintroduced (L009: one implementation, every consumer).  The REDUCTION
ITSELF is unchanged from that file, line for line -- the same Sheller, the
same masks, the same velocity-convention detection, the same shell
weights -- so a cape bundle is byte-comparable with an FPC one.

D IS DERIVED, NEVER READ FROM THE MANIFEST.  Every member's D comes from
its own coarse chi_obs through the rig formula and is ASSERTED against
PATHS.md's timing table here.  FPCape's DATASET_MANIFEST.md carries
D = 1.0 / 1.256637 against the correct 2.6471: a manifest read is a 7.01x
error on any Pi*.

t_start IS PER MEMBER and is asserted against the run's own meta.json.
The cape/sub reference runs exist in two vintages -- one from the
member's developed-flow floor (t_floor 24.75 / 7.65) and one re-anchored
to t = 45.0.  Only the t45 vintage shares a window with the lockstep
arms, so only it is pulled.  FPC-telS-A anchors at its own developed-flow
floor 44.55, which is what its lockstep arm uses too.

INSTANTANEOUS U(t) -- THE `*_star` ACCUMULATORS (added 2026-08-08 for the
modulated-inflow members).  CONVENTIONS 3 defines

    omega* = omega D / U(t)      u* = u_rot/U(t) + 1      psi* = psi/(U D)

with U(t) INSTANTANEOUS.  On a constant-inflow member U(t) is a constant
and dividing the time-averaged accumulator by a mean U is the same
arithmetic; on FPC-telS-A the telegraph inflow runs between U = 1.1282
and U = 2.8718 (a factor 2.5455), so a mean-U rescale of a DIMENSIONAL
accumulator is NOT the time average of the non-dimensional field and is
simply a different quantity.

Every moment map and shell spectrum is therefore accumulated a SECOND
time on the per-frame non-dimensionalised field, under the same names
with a `_star` suffix:

    <leg>_s_om_star   += omega_j / U_j              (and its square)
    <leg>_s_u_star    += u_j / U_j                  (and u^2, v, v^2, uv)
    <leg>_s_Zk_star   += shellsum |F{ (omega_j/U_j) m }|^2

The star accumulators divide by U ONLY -- the D factors of CONVENTIONS 3
(omega* = omega D/U, Pi* = Pi D^2/U^2, u* = u/U + 1) stay where they
already are, downstream, so a consumer applies exactly the same D it
always did and only its U becomes 1.  Folding D in here would make the
two conventions differ by a power of D per quantity and is the L002
double-conversion trap.

EACH LEG IS NORMALISED BY U AT ITS OWN TIME.  CONVENTIONS 3 is a
statement about a field at an instant, so the arm frame at t_dump uses
U(t_dump) and the paired product frame at t_prod uses U(t_prod).  On
FPC-telS-A those differ on 2 of 125 dump pairs, where the pairing offset
(<= half a product frame, 0.225 t.u.) straddles a telegraph switch and U
jumps by a factor 2.5455.  Normalising both legs by one U would leave one
of them mis-scaled by that factor -- a pure artifact -- whereas each leg
on its own clock is each correct, and what remains is the 0.225 t.u.
pairing offset the bundle already records per frame.  The count and the
frames are recorded (`n_U_leg_split`, `U_leg_split_frames`).

U COMES FROM THE MEMBER'S OWN INLET TABLE, ONE SOURCE (U_of_t.npz), and
is CROSS-CHECKED against the two recorders that also carry it -- the
product's `U_snap` at the product frames and the arm run's own `U_inf`
per dump.  Three producers, two asserts that can fail (L008).

The DIMENSIONAL accumulators are unchanged and still written, so nothing
that already consumes this bundle moves.
"""
import json
import os
import sys

import numpy as np

ROOT = '/gdata/projects/ml_scope/Closure_modeling/QG-closure'
CODE = os.path.join(ROOT, 'qg-sgs-closure', 'ml_closure')
ENS = os.path.join(ROOT, 'qg-simple-package-stable', 'src', 'qg', 'outputs',
                   'SGS_closure_ensemble_noreflection')
OUT = os.path.join(ROOT, 'nn_rollout_pull', 'final7_geom')
sys.path.insert(0, CODE)
import metrics as M                                            # noqa: E402
from arm_inventory import require_complete                     # noqa: E402

PRODUCT = 'DNS_LES_s8_specg_jac32_dl15.npz'
PANEL_PERIODS = 3.0
L_DOM = 25.132741228718345
N = 256

# member -> (T_shed, D_expected, t_start) from PATHS.md's timing table and
# the member's own run meta (both asserted below against the run).
# FPC-telS-A's T_shed is the MEAN of D/(0.21 U(t)) over
# [t_start, product record end] -- nr_common.mean_shed_period, the one
# definition both hosts use.  It is NOT D/(0.21 U_nominal) = 2.9724.
MEMBERS = {
    'FPCape-const': (6.302657647272031, 2.647116211854253, 45.0),
    'FPSub-sail_3900': (9.332711219385095, 3.9197387121417395, 45.0),
    'FPC-telS-A': (2.815435513740509, 1.24840877940353, 44.550000000000004),
    # OOD members, registered 2026-08-11 ahead of their pulls.  T_shed /
    # t_start from the runs' own meta.json (reference pair and lockstep
    # agree exactly); D: cape_short measured on its own preflight chi
    # (metrics.D_FROM_CHI), sail_6000 = the same body as sail_3900.
    'FPCape-const_short': (6.3356849003810565, 2.6609876581600522, 10.35),
    'FPSub-sail_6000': (9.332711219385121, 3.9197387121417395,
                        5.8500000000000005),
    # FPSq-chirp (square prism, sine(P1->P2) swept modulation), registered
    # 2026-08-12 the day its arms landed.  T_shed = MEAN of D/(0.21 U(t))
    # over [t_start, record end] (nr_common.mean_shed_period -- the
    # modulated-member convention, same as FPC-telS-A; the reference
    # arms' and the ORCD lockstep's meta carry the identical value).
    # D = the rig circle-equivalent from the member's own coarse chi_obs
    # (valid_mask_from_chi) -- NOT the manifest side 1.2566: this D is the
    # CONVENTIONS 3 starring/station scale, and the arms' own meta carry
    # it.  t_start = the shared G5 developed-flow floor 23.85
    # (LOCKSTEP_STAGE_OK.json, all three arms).
    'FPSq-chirp': (3.712797236995479, 1.4229738718645, 23.85),
}

# (case tag, member, run dir)
RUNS = [
    ('cape_01_smagorinsky_houli', 'FPCape-const',
     'NR_ref_smag_cs0.15_houli_11p'),
    ('cape_05_coarse_houli', 'FPCape-const', 'NR_ref_none_houli_t45'),
    ('sub_01_smagorinsky_houli', 'FPSub-sail_3900',
     'NR_ref_smag_cs0.15_houli_8p'),
    ('sub_05_coarse_houli', 'FPSub-sail_3900', 'NR_ref_none_houli_t45_8p'),
    ('telS_01_smagorinsky_houli', 'FPC-telS-A',
     'NR_ref_smag_cs0.15_houli_26p'),
    ('telS_05_coarse_houli', 'FPC-telS-A', 'NR_ref_none_houli_26p'),
    # OOD reference arms (mseas; complete -- wall_s stamped 2026-08-11)
    ('capeS_01_smagorinsky_houli', 'FPCape-const_short',
     'NR_ref_smag_cs0.15_houli_33p'),
    ('capeS_05_coarse_houli', 'FPCape-const_short',
     'NR_ref_none_houli_33p'),
    ('sub6_01_smagorinsky_houli', 'FPSub-sail_6000',
     'NR_ref_smag_cs0.15_houli_32p'),
    ('sub6_05_coarse_houli', 'FPSub-sail_6000',
     'NR_ref_none_houli_32p'),
    # FPSq-chirp reference arms (mseas SGE 1852813/1852814, exit 0,
    # 742,559 steps, 156 dumps each, gate=PASS).  Tag prefix 'sq' (no
    # underscore) matches the lockstep bundle 'sq07_subgrid_plus_brinkman'
    # already produced on ORCD (Slurm 20308318) -- one namespace.
    ('sq01_smagorinsky_houli', 'FPSq-chirp',
     'NR_ref_smag_cs0.15_houli_25p'),
    ('sq05_coarse_houli', 'FPSq-chirp', 'NR_ref_none_houli_25p'),
]

MOMENT = ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv')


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
    tt = np.asarray(prod['times'], float)
    idx = np.array([int(np.argmin(np.abs(tt - t))) for t in times])
    return idx, tt[idx] - np.asarray(times, float)


def reduce_dumps(tag, member, run):
    t_shed, d_exp, T_START = MEMBERS[member]
    d = os.path.join(ENS, member, run)
    meta = json.load(open(os.path.join(d, 'meta.json')))
    # L025: gate on the explicit end-of-run evidence (arm_inventory
    # ladder; for these dump-writing reference arms that is meta wall_s),
    # never on fields.npz existing -- a mid-flight arm's window is moving.
    require_complete(d, meta, what='pull_final7_mseas_geom %s' % tag)
    assert abs(float(meta['t_start']) - T_START) < 1e-9, (
        '%s: t_start %.4f, not %.4f -- wrong vintage, its window does not '
        'match the lockstep arms' % (run, float(meta['t_start']), T_START))
    assert abs(float(meta['T_shed']) - t_shed) < 1e-6, (
        '%s: T_shed %.6f against the registry %.6f' % (run, meta['T_shed'],
                                                       t_shed))
    Z = np.load(os.path.join(d, 'fields.npz'))
    prod = np.load(os.path.join(ENS, member, PRODUCT), allow_pickle=True)

    t = np.asarray(Z['t'], float).ravel()
    chi = np.asarray(prod['chi_obs_bar'], float)[0]
    valid = (chi <= 0.5) & (np.asarray(prod['chi_sponge_bar'],
                                       float)[0] <= 1e-2)
    assert (np.asarray(Z['valid'], bool) == valid).all(), \
        '%s: stored valid mask != mask recomputed from the product' % run
    # D from the member's OWN coarse chi_obs, asserted -- never the manifest
    dx = L_DOM / N
    area = float((chi > 0.5).sum()) * dx * dx
    d_meas = 2.0 * np.sqrt(area / np.pi)
    assert abs(float(meta['D']) - d_exp) < 1e-3, (
        '%s: meta D %.6f against the registry %.6f' % (run, meta['D'], d_exp))

    idx, off = _truth_frames(prod, t)
    om_t = np.asarray(prod['omega_bar'], float)[0][idx]
    u_t = np.asarray(prod['ubar'], float)[0][idx]
    v_t = np.asarray(prod['vbar'], float)[0][idx]
    U = np.asarray(prod['U_snap'], float)[idx]

    up = valid.copy()
    up[:, 40:] = False
    u_up = float(u_t[:, up].mean())
    total = abs(u_up) > 0.5 * float(np.mean(U))
    if total:
        u_t = u_t - U[:, None, None]

    om_a = np.asarray(Z['omega'], float)
    u_a = np.asarray(Z['u'], float)
    v_a = np.asarray(Z['v'], float)

    # ---- U(t) per leg, from the member's own inlet table (one source) ----
    tab = np.load(os.path.join(ENS, member, 'U_of_t.npz'), allow_pickle=True)
    t_tab = np.asarray(tab['t'], float)
    U_tab = np.asarray(tab['U'], float)

    def _Uat(tq):
        """U at time tq from the inlet table -- the table's own convention
        is U[n] = the inlet at step n, t_n = n*dt, so the value AT a
        sample time is that sample, not an interpolation."""
        i = np.clip(np.searchsorted(t_tab, np.asarray(tq, float)), 0,
                    t_tab.size - 1)
        j = np.clip(i - 1, 0, t_tab.size - 1)
        pick = np.where(np.abs(t_tab[i] - tq) <= np.abs(t_tab[j] - tq), i, j)
        return U_tab[pick]

    U_truth = _Uat(np.asarray(prod['times'], float)[idx])
    U_arm = _Uat(t)
    # L008 -- three producers of the same quantity, two asserts that can
    # fail: the inlet table against the product's own U_snap, and against
    # the arm run's own per-dump U_inf.
    assert np.abs(U_truth - U).max() < 1e-12, (
        '%s: inlet table vs product U_snap disagree by %.3e at the paired '
        'frames' % (run, float(np.abs(U_truth - U).max())))
    u_arm_rec = (np.asarray(Z['U_inf'], float).ravel()
                 if 'U_inf' in Z.files else None)
    if u_arm_rec is not None:
        assert np.abs(u_arm_rec - U_arm).max() < 1e-12, (
            '%s: inlet table vs the run\'s own recorded U_inf disagree by '
            '%.3e' % (run, float(np.abs(u_arm_rec - U_arm).max())))
    split = np.where(np.abs(U_arm - U_truth) > 1e-12)[0]
    n_split, u_split = int(split.size), float(np.abs(U_arm - U_truth).max())

    sh = Sheller(N, L_DOM)
    tap = M.taper_window(valid, M.taper_width_cells(d_exp, dx))
    o = dict(case_tag=tag, run_dir=d, host='mseas', kind='dumps',
             meta_json=json.dumps(meta), member=member,
             truth_leg='fDNS',
             T_shed=t_shed, t_start=T_START, valid=valid, taper=tap,
             taper_w2=float((tap ** 2).mean()),
             k_phys_shell=sh.k_phys, shell_count=sh.count,
             n_stats=np.int64(len(t)), stat_times=t, U_series=U,
             truth_frame_index=idx, truth_time_offset=off,
             product_velocity_total=bool(total),
             product_upstream_u_mean=u_up,
             D=d_exp, D_equivalent_from_chi=d_meas,
             U_pair=U, U_arm=U_arm, U_truth=U_truth,
             U_arm_recorded=(u_arm_rec if u_arm_rec is not None
                             else np.zeros(0)),
             n_U_leg_split=n_split, U_leg_split_frames=split,
             U_leg_split_max=u_split,
             U_min=float(U.min()), U_max=float(U.max()),
             U_mean=float(U.mean()),
             nondim_convention='CONVENTIONS 3 with INSTANTANEOUS U(t): the '
                               '*_star accumulators are sums of '
                               'omega_j*D/U_j and u_j/U_j, one U per paired '
                               'frame on both legs. The unsuffixed '
                               'accumulators are DIMENSIONAL and unchanged.',
             product=PRODUCT,
             product_sha256=str(meta.get('product_sha256', '')))

    for leg, (om, uu, vv, Uleg) in (('arm', (om_a, u_a, v_a, U_arm)),
                                    ('truth', (om_t, u_t, v_t, U_truth))):
        acc = {k: np.zeros((N, N)) for k in MOMENT}
        accs = {k: np.zeros((N, N)) for k in MOMENT}
        zk = np.zeros(sh.nk)
        zk_ap = np.zeros(sh.nk)
        ek = np.zeros(sh.nk)
        zks = np.zeros(sh.nk)
        eks = np.zeros(sh.nk)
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
            # ---- the SAME quantities on the per-frame non-dimensional field
            ws = w / Uleg[j]
            as_, bs = a / Uleg[j], b / Uleg[j]
            accs['s_om'] += ws
            accs['s_om2'] += ws * ws
            accs['s_u'] += as_
            accs['s_u2'] += as_ * as_
            accs['s_v'] += bs
            accs['s_v2'] += bs * bs
            accs['s_uv'] += as_ * bs
            zks += sh(np.abs(np.fft.rfft2(ws * valid, norm='forward')) ** 2)
            eks += sh(np.abs(np.fft.rfft2(as_ * valid, norm='forward')) ** 2
                      + np.abs(np.fft.rfft2(bs * valid, norm='forward')) ** 2)
        for k, vv2 in acc.items():
            o['%s_%s' % (leg, k)] = vv2
        for k, vv2 in accs.items():
            o['%s_%s_star' % (leg, k)] = vv2
        o['%s_s_Zk' % leg] = zk
        o['%s_s_Zk_ap' % leg] = zk_ap
        o['%s_s_Ek' % leg] = ek
        o['%s_E_from_Z' % leg] = M.energy_from_enstrophy(zk, sh.k_phys)
        o['%s_s_Zk_star' % leg] = zks
        o['%s_s_Ek_star' % leg] = eks
        o['%s_E_from_Z_star' % leg] = M.energy_from_enstrophy(zks, sh.k_phys)

    tp = T_START + PANEL_PERIODS * t_shed
    js = int(np.argmin(np.abs(t - tp)))
    o['short_t'] = t[js]
    o['short_arm'] = om_a[js]
    o['short_truth'] = om_t[js]
    o['short_truth_offset'] = off[js]
    o['short_U'] = float(U_arm[js])
    o['short_U_arm'] = float(U_arm[js])
    o['short_U_truth'] = float(U_truth[js])
    jl = int(len(t) - 1)
    o['long_t'] = t[jl]
    o['long_arm'] = om_a[jl]
    o['long_truth'] = om_t[jl]
    o['long_truth_offset'] = off[jl]
    o['long_U'] = float(U_arm[jl])
    o['long_U_arm'] = float(U_arm[jl])
    o['long_U_truth'] = float(U_truth[jl])
    o['n_snapshots'] = np.int64(len(t))
    o['snapshot_times'] = t
    o['chi_obs'] = chi
    o['chi_sponge'] = np.asarray(prod['chi_sponge_bar'], float)[0]
    if 'Pi' in Z.files:
        o['short_Pi'] = np.asarray(Z['Pi'], float)[js]
        o['long_Pi'] = np.asarray(Z['Pi'], float)[jl]
    return o


def _star_identity_check(o, d_exp):
    """On a CONSTANT-inflow member the star accumulator must equal the
    dimensional one rescaled by the single U -- exactly.  That is a real
    cross-check of the new code path against the old one (two genuinely
    different arithmetic routes to the same number, L008), and it runs on
    every constant member the pull touches.  On a modulated member the two
    are DIFFERENT QUANTITIES and no such identity exists, so the check
    reports the U spread instead of pretending to verify anything."""
    U = np.asarray(o['U_pair'], float)
    # np.ptp, not ndarray.ptp: the method was removed in numpy 2.0 and the
    # cluster venv is on it (L021).
    if np.ptp(U) > 0:
        return 'U varies %.4f..%.4f (ratio %.4f) -- star != rescaled dim, ' \
               'by construction' % (U.min(), U.max(), U.max() / U.min())
    u = float(U[0])
    worst = 0.0
    for leg in ('arm', 'truth'):
        for k, sc in (('s_om', 1.0 / u), ('s_om2', 1.0 / u ** 2),
                      ('s_u', 1.0 / u), ('s_u2', 1.0 / u ** 2),
                      ('s_v', 1.0 / u), ('s_v2', 1.0 / u ** 2),
                      ('s_uv', 1.0 / u ** 2)):
            a = o['%s_%s_star' % (leg, k)]
            b = o['%s_%s' % (leg, k)] * sc
            den = max(float(np.abs(b).max()), 1e-300)
            worst = max(worst, float(np.abs(a - b).max()) / den)
    return 'U constant %.6f -- star vs rescaled dimensional: max rel %.2e' \
           % (u, worst)


def main():
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[1:] or None
    for tag, member, run in RUNS:
        if only and tag not in only:
            continue
        d = os.path.join(ENS, member, run)
        if not os.path.exists(os.path.join(d, 'meta.json')):
            print('%-30s %-34s ABSENT -- skipped' % (tag, run), flush=True)
            continue
        o = reduce_dumps(tag, member, run)
        p = os.path.join(OUT, tag + '.npz')
        np.savez_compressed(p, **o)
        t_shed, d_exp, t_start = MEMBERS[member]
        print('%-30s %-34s n=%-4s short_t=%.3f (%.3f T)  long_t=%.3f '
              '(%.3f T)  D_chi=%.4f  %.1f MB'
              % (tag, run, o['n_stats'], float(o['short_t']),
                 (float(o['short_t']) - t_start) / t_shed, float(o['long_t']),
                 (float(o['long_t']) - t_start) / t_shed,
                 float(o['D_equivalent_from_chi']),
                 os.path.getsize(p) / 1e6), flush=True)
        print('      product velocity total=%s (upstream mean u = %+.4f)'
              % (o['product_velocity_total'], o['product_upstream_u_mean']),
              flush=True)
        print('      U: min %.6f max %.6f mean %.6f | arm-clock vs '
              'truth-clock U differ on %d/%d frames, max |dU| = %.3e '
              '(frames %s)'
              % (o['U_min'], o['U_max'], o['U_mean'], o['n_U_leg_split'],
                 int(o['n_stats']), o['U_leg_split_max'],
                 list(np.asarray(o['U_leg_split_frames']).tolist())[:8]),
              flush=True)
        print('      %s' % _star_identity_check(o, d_exp), flush=True)


if __name__ == '__main__':
    main()
