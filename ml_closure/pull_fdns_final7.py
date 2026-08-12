"""Re-extract every lockstep rollout arm against the STORED fDNS product.

Runs ON ORCD (numpy only).  Reads only; writes /home/sanaamz/pull_fdns/.

STAGING RULE (2026-08-07, binding).  The OUT path above is ORCD's home,
which is that cluster's normal working location (member data, campaign
code and the venv all live under it -- PATHS.md).  It is NOT mseas's.
Bundles are relayed to mseas at
    /gdata/projects/ml_scope/Closure_modeling/QG-closure/nn_rollout_pull/
        fdns_bundles/
and that is their PERMANENT home, not a workaround.  Nothing is ever
staged to mseas:/home/sanaamz: `mseas-data2:/home` is a SHARED volume at
93% (784 G free of 11 T), so writes there fail intermittently depending
on what other users are staging -- a failure mode that lands mid-write
and corrupts a partial file rather than failing cleanly.  A write probe
succeeding there is not evidence it is safe.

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
the fact and NO attempt is made to salvage them.  Instead BOTH legs are
re-averaged HERE over the SAME paired frame set, so `n_stats` is
identical for arm and truth and the two are never mixed across
populations or counts.  Quantities the snapshots do not carry (Pi on the
truth side, the apodized companions, TE) are left out entirely and stay
`vs twin` in the plotter, labelled as such -- never silently filled.

L004: the product is consumed through the shipped keys (`omega_bar`,
`ubar`, `vbar`, `times`, `U_snap`, `chi_obs_bar`, `chi_sponge_bar`), the
same path `dns_fdns_staging/accum_coarse.py` uses.  Nothing is rebuilt.
Its sha256 is recorded in every bundle.

PAIRING.  Each arm snapshot is paired with the product frame NEAREST in
time.  The per-frame offset and the max over the set are recorded, and
the job FAILS if the max exceeds the tolerance rather than pairing
silently across a gap.  The tolerance is half the product frame spacing:
at that spacing there is no closer frame by construction, so the number
that matters downstream is the OFFSET ITSELF, carried per frame into the
bundle and stated in every sidecar (FPC max 0.1315 t = 0.044 T_shed).

SHELL CONVENTION.  Byte-identical to nr_perfect_run's accumulator:
rfft2(field * m_rig, norm='forward'), Hermitian doubling w2 (kx=0 and
kx=Nyquist weight 1, else 2), shell = rint(|k_index|), nk = max+1 with
NO clamp.  Verified at runtime against Parseval on the masked field.

SAMPLING CONVERGENCE.  The paired set is thin (n = 6 for the 3-period
runs, 55 for the 20-period ones) because it is limited by what the ARM
stored.  A second truth average over EVERY product frame inside the same
window (`truthfull_*`, `n_truthfull`) is carried alongside so the
sampling error of the thin average can be measured rather than assumed.
It is a SIDECAR number only -- CONVENTIONS forbid putting two different
`n` on one panel.
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_inventory import require_complete                     # noqa: E402

# Default paths are ORCD's.  The two OOD members' arms run ON MSEAS, so
# the same script must be runnable there: override via environment, never
# by editing (the edited copy is how two hosts drift apart).
DATA = os.environ.get('QG_NR_DATA',
                      '/home/sanaamz/qg-data/SGS_closure_ensemble_'
                      'noreflection')
OUT = os.environ.get('QG_NR_OUT', '/home/sanaamz/pull_fdns')
PRODUCT = 'DNS_LES_s8_specg_jac32_dl15.npz'
PANEL_PERIODS = 3.0
L_DOM = 25.132741228718345

# member -> (T_shed, t_start, dt, D_expected)
# T_shed / dt / D from PATHS.md's timing table, which derives them from the
# member's OWN coarse chi_obs; D is re-derived here from chi_obs and
# ASSERTED against this value.  FPCape's DATASET_MANIFEST.md carries a
# WRONG D (1.0 / 1.256637); a manifest read there is a 7.01x error on any
# Pi*, so the manifest is never consulted for D.
MEMBERS = {
    'FPC-const': (2.9724018557226906, 45.09, 2.5e-4, 1.24840877940353),
    'FPCape-const': (6.302657647272031, 45.0, 1.25e-4, 2.6471),
    'FPSub-sail_3900': (9.3327, 45.0, 1.25e-4, 3.9197),
    # FPC-telS-A: T_shed is the MEAN of D/(0.21 U(t)) over
    # [t_start, product record end] (nr_common.mean_shed_period, the one
    # definition both hosts use), NOT D/(0.21 U_nominal) = 2.9724.  The
    # lockstep rig's own meta.json carries 2.8154355137405123, which is the
    # same number to 4e-16 relative; the assert below is widened to 1e-8
    # for that reason and the two values are printed.
    'FPC-telS-A': (2.815435513740509, 44.550000000000004, 1.25e-4,
                   1.24840877940353),
    # OOD members (registered 2026-08-11 ahead of their pulls).  T_shed /
    # t_start read from the runs' own meta.json (NR_SGSBRINK_33P / _32P
    # and the reference pairs agree exactly); D: cape_short from its own
    # preflight chi (metrics.D_FROM_CHI), sail_6000 = same body as
    # sail_3900.  Their arms run on MSEAS -- see the QG_NR_DATA override.
    'FPCape-const_short': (6.3356849003810565, 10.35, 1.25e-4,
                           2.6609876581600522),
    'FPSub-sail_6000': (9.332711219385121, 5.8500000000000005, 1.25e-4,
                        3.9197387121417395),
    # FPSq-chirp (square prism, swept-sine inflow; registered 2026-08-12
    # for the ORCD lockstep twin Slurm 20289456, run NR_SGSBRINK_25P).
    # T_shed = nr_common.mean_shed_period over [23.85, 119.7], the value
    # in the member's LOCKSTEP_STAGE_OK.json; the run's own meta carries
    # 3.7127972369954807 (2.6e-15 relative, inside the 1e-8 assert).
    # t_start = the G5 developed-flow floor.  D = the stage stamp's
    # geometry.D, itself the rig chi_obs formula this script re-derives.
    'FPSq-chirp': (3.712797236995479, 23.85, 1.25e-4, 1.4229738718645),
}
D_TOL = 1e-3

# tag -> (member, run dir, NR_SGS mode, slurm job, hou-li)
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
    ('08_subgrid_houli_20p', 'FPC-const', 'NR_HL_SGSONLY_20P',
     'sgsonly', 19828745, True),
    ('cape_07_subgrid_plus_brinkman', 'FPCape-const', 'NR_SGSBRINK_11P',
     'sgs_brink', None, False),
    ('sub_07_subgrid_plus_brinkman', 'FPSub-sail_3900', 'NR_SGSBRINK_8P',
     'sgs_brink', None, False),
    ('telS_07_subgrid_plus_brinkman', 'FPC-telS-A', 'NR_SGSBRINK_26P',
     'sgs_brink', 19894193, False),
    # OOD lockstep arms -- mseas SGE jobs (1851165 cape_short; the sub6000
    # arm is its queue sibling), not slurm; job id None marks that.  The
    # L025 gate below refuses these until their meta carries
    # complete=true, so registering them AHEAD of completion is safe: the
    # pull picks each one up on its first run after the arm finishes.
    ('capeS_07_subgrid_plus_brinkman', 'FPCape-const_short',
     'NR_SGSBRINK_33P', 'sgs_brink', None, False),
    ('sub6_07_subgrid_plus_brinkman', 'FPSub-sail_6000',
     'NR_SGSBRINK_32P', 'sgs_brink', None, False),
    # FPSq-chirp ORCD lockstep twin (completed 2026-08-12, sacct 0:0,
    # meta complete=true steps_done=742559 t_reached=116.66987).
    ('sq07_subgrid_plus_brinkman', 'FPSq-chirp', 'NR_SGSBRINK_25P',
     'sgs_brink', 20289456, False),
]

MOMENT = ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv')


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


class Shell(object):
    """nr_perfect_run's accumulator convention, one place."""

    def __init__(self, n):
        iy = np.fft.fftfreq(n) * n
        ix = np.fft.rfftfreq(n) * n
        self.kint = np.rint(np.sqrt(iy[:, None] ** 2
                                    + ix[None, :] ** 2)).astype(np.int64)
        self.nk = int(self.kint.max()) + 1
        w2 = np.ones((n, n // 2 + 1))
        w2[:, 1:] = 2.0
        w2[:, -1] = 1.0
        self.w2 = w2
        self.flat = self.kint.ravel()
        self.count = np.bincount(self.flat, minlength=self.nk)[:self.nk]
        self.n = n

    def sum(self, x2d):
        return np.bincount(self.flat, (x2d * self.w2).ravel(),
                           minlength=self.nk)[:self.nk]

    def hat(self, f, m):
        return np.fft.rfft2(f * m, norm='forward')

    def check_parseval(self, f, m):
        """Independent identity: shell sum of |F|^2 (with the Hermitian
        doubling) must equal mean(|f*m|^2).  Catches a doubling or
        normalisation slip that no per-leg inspection would."""
        s = self.sum(np.abs(self.hat(f, m)) ** 2).sum()
        d = float(np.mean((f * m) ** 2))
        assert abs(s - d) <= 1e-10 * max(abs(d), 1e-30), (s, d)


def geometry(chi_obs, L):
    """xc, yc, D from the coarse chi_obs -- the rig's own derivation
    (nr_common.valid_mask_from_chi).  NEVER from DATASET_MANIFEST.md."""
    n = chi_obs.shape[-1]
    yy, xx = np.mgrid[0:chi_obs.shape[0], 0:n]
    ob = chi_obs > 0.5
    dxg = float(L) / n
    return (float(xx[ob].mean()) * dxg, float(yy[ob].mean()) * dxg,
            2.0 * np.sqrt(ob.sum() * dxg * dxg / np.pi))


def score(a, b, m):
    """rho / eps / amp on population m, uncentered and mean-centred.
    `b` is the truth denominator; rho/eps match metrics.corr_rel exactly.

    WHY `amp` IS MANDATORY HERE (supervisor ruling 2026-08-07).  Section
    6's identity eps^2 = 1 + amp^2 - 2*amp*rho collapses at rho = 0 to
    eps^2 = 1 + amp^2, which is MONOTONE INCREASING in amp and minimised
    (eps = 1) by a DEAD FIELD.  So once correlation is lost, eps measures
    how much energy an arm removed, not how right it is, and ranking
    decorrelated arms by eps is ranking them by damping.  amp costs one
    norm, is exact, and separates the two failure directions -- an arm at
    eps 1.25 with amp 0.75 (damped) and one at eps 1.25 with amp 1.25
    (over-energetic) must never share a rank.  It is therefore recorded
    beside every eps, and the identity residual is carried as a free
    consistency check (L003).
    """
    x, y = a[m].astype(np.float64), b[m].astype(np.float64)
    out = {}
    for tag, (p, q) in (('', (x, y)), ('_anom', (x - x.mean(), y - y.mean()))):
        nx, ny = np.linalg.norm(p), np.linalg.norm(q)
        rho = float((p * q).sum() / max(nx * ny, 1e-30))
        eps = float(np.linalg.norm(p - q) / max(ny, 1e-30))
        amp = float(nx / max(ny, 1e-30))
        out['corr' + tag] = rho
        out['rel' + tag] = eps
        out['amp' + tag] = amp
        out['ident_resid' + tag] = float(
            eps ** 2 - (1.0 + amp ** 2 - 2.0 * amp * rho))
    return out


def reduce_run(tag, member, run, mode, job, houli, masks):
    d = os.path.join(DATA, member, run)
    mdir = os.path.join(DATA, member)
    ppath = os.path.join(mdir, PRODUCT)
    T_shed, t_start, dt, D_exp = MEMBERS[member]

    mp = os.path.join(d, 'meta.json')
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    if 'T_shed' in meta:
        # 1e-8 absolute, not 1e-9: the mean-shed-period definition is
        # evaluated on two hosts from the same U(t) table and the two
        # differ in the last bits (mseas 2.815435513740509, ORCD
        # 2.8154355137405123).  Both values are printed by the caller.
        assert abs(float(meta['T_shed']) - T_shed) < 1e-8, \
            '%s: T_shed table %.13f vs meta %.13f' % (tag, T_shed,
                                                      float(meta['T_shed']))
    if 'dt' in meta:
        assert abs(float(meta['dt']) - dt) < 1e-12, tag

    # ---- the stored product, through the shipped keys only (L004)
    P = np.load(ppath, allow_pickle=True)
    # HOISTED, once.  An npz member is decompressed in full on every
    # __getitem__, so `P['omega_bar'][0][j]` inside the frame loop would
    # re-read ~0.5 GB per frame.  Kept in the STORED dtype (f32) and cast
    # per frame; the accumulators are f64.
    OM = np.asarray(P['omega_bar'])[0]
    UB = np.asarray(P['ubar'])[0]
    VB = np.asarray(P['vbar'])[0]
    PIF = None
    if 'pi_ff' in P.files:
        _pf = np.asarray(P['pi_ff'])          # read ONCE, not per use
        PIF = _pf[0] if _pf.ndim == 4 else None
        del _pf
    U_SNAP = np.asarray(P['U_snap'], np.float64)
    p_t = np.asarray(P['times'], np.float64)
    co = np.asarray(P['chi_obs_bar'][0], np.float64)
    cs = np.asarray(P['chi_sponge_bar'][0], np.float64)
    m_rig = (co <= 0.5) & (cs <= 1e-2)
    xc, yc, D = geometry(co, L_DOM)
    assert abs(D - D_exp) < D_TOL, \
        '%s: D from chi_obs = %.6f, expected %.6f' % (tag, D, D_exp)
    m_train = masks.get(member)
    if m_train is not None:
        assert m_train.shape == m_rig.shape
        assert not (m_train & ~m_rig).any(), '%s: m_train not in m_rig' % tag

    # ---- U(t) from the member's OWN inlet table (one source, L009).
    # CONVENTIONS 3 is instantaneous, so each leg is normalised by U at ITS
    # OWN time: the arm snapshot at t_arm by U(t_arm), the paired product
    # frame at t_prod by U(t_prod).  On a telegraph member the pairing
    # offset (<= half a product frame) can straddle a switch where U jumps
    # by 2.5455; one shared U would then mis-scale one leg by that factor,
    # a pure artifact, while each leg on its own clock is each correct.
    # The table is CROSS-CHECKED against the product's own U_snap at the
    # product frames -- two producers, an assert that can fail (L008).
    _tab = np.load(os.path.join(mdir, 'U_of_t.npz'), allow_pickle=True)
    _t_tab = np.asarray(_tab['t'], np.float64)
    _U_tab = np.asarray(_tab['U'], np.float64)

    def _Uat(tq):
        i = np.clip(np.searchsorted(_t_tab, np.asarray(tq, np.float64)), 0,
                    _t_tab.size - 1)
        jj = np.clip(i - 1, 0, _t_tab.size - 1)
        pick = np.where(np.abs(_t_tab[i] - tq) <= np.abs(_t_tab[jj] - tq),
                        i, jj)
        return _U_tab[pick]

    assert np.abs(_Uat(p_t) - U_SNAP).max() < 1e-12, (
        '%s: the inlet table and the product U_snap disagree by %.3e'
        % (tag, float(np.abs(_Uat(p_t) - U_SNAP).max())))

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
    tol = 0.5 * dt_prod * (1 + 1e-9) if dt_prod > 0 else 1e-9
    if np.abs(off).max() > tol:
        raise RuntimeError(
            '%s: max pairing offset %.6f exceeds tolerance %.6f (product '
            'frame spacing %.6f). Refusing to pair across a gap.'
            % (tag, np.abs(off).max(), tol, dt_prod))
    # Arm snapshots are a UNION of two cadences -- a fixed-dt grid (1.25 t
    # on FPC, 0.625 on cape/sub) AND per-shedding-period marks -- so a few
    # arm frames fall inside one product interval and share a product
    # frame.  Measured: 2 of 55 (FPC 20P), 7 of 118 (cape), 6 of 100
    # (sub).  Every pairing is still inside tolerance, so this is a small
    # WEIGHT distortion on the truth average (the shared frame counts
    # twice), not a bad pairing.  It is recorded, not silently accepted
    # and not treated as a failure.
    j_uniq, j_cnt = np.unique(j, return_counts=True)
    n_dup_pairs = int((j_cnt - 1).sum())

    U_arm = _Uat(a_t)
    U_truth = _Uat(p_t[j])
    assert np.abs(U_truth - U_SNAP[j]).max() < 1e-12, tag
    _split = np.where(np.abs(U_arm - U_truth) > 1e-12)[0]

    n = len(fr)
    N = int(co.shape[-1])
    sh = Shell(N)
    mf = m_rig.astype(np.float64)
    sh.check_parseval(np.asarray(S[pre[0] + '_omega_arm'], np.float64), mf)

    acc = {}
    for leg in ('arm', 'truth'):
        for q in MOMENT:
            acc['%s_%s' % (leg, q)] = np.zeros((N, N), np.float64)
            # INSTANTANEOUS U(t) (CONVENTIONS 3).  The `_star` accumulators
            # are the SAME moments taken frame by frame on the field
            # divided by U AT THAT FRAME'S OWN TIME -- omega_j/U_j,
            # u_j/U_j, Pi_j/U_j^2.  They divide by U ONLY: the D factors of
            # CONVENTIONS 3 stay downstream where they already are, so a
            # consumer changes its U to 1 and nothing else (folding D in
            # here would differ by a power of D per quantity -- the L002
            # double-conversion trap).  On a constant-inflow member they
            # equal the dimensional accumulator rescaled by that one U; on
            # FPC-telS-A the telegraph runs U = 1.1282..2.8718 and they are
            # a genuinely different (and the correct) quantity.
            acc['%s_%s_star' % (leg, q)] = np.zeros((N, N), np.float64)
        for q in ('s_Zk', 's_Ek', 's_Zk_star', 's_Ek_star'):
            acc['%s_%s' % (leg, q)] = np.zeros(sh.nk, np.float64)
    acc['arm_s_TZ'] = np.zeros(sh.nk, np.float64)
    acc['arm_s_TZ_star'] = np.zeros(sh.nk, np.float64)
    acc['arm_s_Pi_star'] = np.zeros((N, N), np.float64)
    acc['truth_s_u_raw'] = np.zeros((N, N), np.float64)
    acc['truth_s_u2_raw'] = np.zeros((N, N), np.float64)
    acc['arm_s_Pi'] = np.zeros((N, N), np.float64)
    rows = []
    u_mean_arm, u_mean_truth, u_mean_truth_raw = [], [], []
    v_mean_arm, v_mean_truth = [], []

    for i, p in enumerate(pre):
        wa = np.asarray(S[p + '_omega_arm'], np.float64)
        ua = np.asarray(S[p + '_u'], np.float64)
        va = np.asarray(S[p + '_v'], np.float64)
        wtw = np.asarray(S[p + '_omega_truth'], np.float64)     # the TWIN
        wt = np.asarray(OM[j[i]], np.float64)                   # the fDNS
        ut_raw = np.asarray(UB[j[i]], np.float64)
        vt = np.asarray(VB[j[i]], np.float64)
        # ---- VELOCITY CONVENTION (measured 2026-08-07, not assumed).
        # The two legs do NOT arrive on the same convention.  The arm's
        # stored u comes from puv(qh) -- ROTATIONAL, mean-free, with U(t)
        # carried separately (CONVENTIONS 3: <u>/U = <u_rot>/U + 1).  The
        # stored product's `ubar` is the filtered fine TOTAL velocity and
        # carries the free stream: measured <ubar>_{m_rig} = 2.000000 =
        # U_snap exactly, against <u_arm>_{m_rig} = -1.7e-3.  Overlaying
        # them raw is a whole free stream of offset on the mean profile.
        # Both legs are therefore accumulated ROTATIONAL here, U removed
        # per frame from its own U_snap, and section 3's `+1` is applied
        # ONCE downstream.  Central moments (u_rms, <u'v'>) are invariant
        # to the shift, so this changes means only -- which is exactly
        # the statistic CONVENTIONS 13 exists to protect.
        ut = ut_raw - U_SNAP[j[i]]
        acc['truth_s_u_raw'] += ut_raw
        acc['truth_s_u2_raw'] += ut_raw * ut_raw
        for leg, (w_, u_, v_, Uj) in (('arm', (wa, ua, va, U_arm[i])),
                                      ('truth', (wt, ut, vt,
                                                 U_truth[i]))):
            acc['%s_s_om' % leg] += w_
            acc['%s_s_om2' % leg] += w_ * w_
            acc['%s_s_u' % leg] += u_
            acc['%s_s_u2' % leg] += u_ * u_
            acc['%s_s_v' % leg] += v_
            acc['%s_s_v2' % leg] += v_ * v_
            acc['%s_s_uv' % leg] += u_ * v_
            acc['%s_s_Zk' % leg] += sh.sum(np.abs(sh.hat(w_, mf)) ** 2)
            acc['%s_s_Ek' % leg] += sh.sum(np.abs(sh.hat(u_, mf)) ** 2
                                           + np.abs(sh.hat(v_, mf)) ** 2)
            ws, us, vs = w_ / Uj, u_ / Uj, v_ / Uj
            acc['%s_s_om_star' % leg] += ws
            acc['%s_s_om2_star' % leg] += ws * ws
            acc['%s_s_u_star' % leg] += us
            acc['%s_s_u2_star' % leg] += us * us
            acc['%s_s_v_star' % leg] += vs
            acc['%s_s_v2_star' % leg] += vs * vs
            acc['%s_s_uv_star' % leg] += us * vs
            acc['%s_s_Zk_star' % leg] += sh.sum(np.abs(sh.hat(ws, mf)) ** 2)
            acc['%s_s_Ek_star' % leg] += sh.sum(np.abs(sh.hat(us, mf)) ** 2
                                                + np.abs(sh.hat(vs, mf)) ** 2)
        u_mean_arm.append(float(ua[m_rig].mean()))
        u_mean_truth.append(float(ut[m_rig].mean()))
        u_mean_truth_raw.append(float(ut_raw[m_rig].mean()))
        v_mean_arm.append(float(va[m_rig].mean()))
        v_mean_truth.append(float(vt[m_rig].mean()))
        if p + '_Pi' in S.files:
            pi = np.asarray(S[p + '_Pi'], np.float64)
            acc['arm_s_Pi'] += pi
            acc['arm_s_TZ'] += sh.sum(
                (np.conj(sh.hat(wa, mf)) * sh.hat(pi, mf)).real)
            # Pi carries U^2 and T_Z = <om, Pi> carries U^3, so the star
            # forms divide by those powers of the ARM frame's own U.
            Ua = float(U_arm[i])
            acc['arm_s_Pi_star'] += pi / Ua ** 2
            acc['arm_s_TZ_star'] += sh.sum(
                (np.conj(sh.hat(wa / Ua, mf))
                 * sh.hat(pi / Ua ** 2, mf)).real)
        r = {'t_arm': a_t[i], 't_truth': p_t[j[i]], 'offset': off[i]}
        for pop, mk in (('rig', m_rig), ('train', m_train)):
            if mk is None:
                continue
            for lab, ref in (('fdns', wt), ('twin', wtw)):
                for k_, v_ in score(wa, ref, mk).items():
                    r['%s_%s_%s' % (lab, pop, k_)] = v_
            for k_, v_ in score(wtw, wt, mk).items():
                r['twinVfdns_%s_%s' % (pop, k_)] = v_
        rows.append(r)

    # ---- sampling-convergence companion: EVERY product frame in the same
    # window, truth leg only.  Sidecar use only (different n).
    sel = np.where((p_t >= a_t.min() - 1e-9) & (p_t <= a_t.max() + 1e-9))[0]
    tf = {q: np.zeros((N, N), np.float64) for q in MOMENT}
    for jj in sel:
        w_ = np.asarray(OM[jj], np.float64)
        u_ = np.asarray(UB[jj], np.float64) - U_SNAP[jj]   # rotational
        v_ = np.asarray(VB[jj], np.float64)
        tf['s_om'] += w_
        tf['s_om2'] += w_ * w_
        tf['s_u'] += u_
        tf['s_u2'] += u_ * u_
        tf['s_v'] += v_
        tf['s_v2'] += v_ * v_
        tf['s_uv'] += u_ * v_

    out = dict(acc)
    for q in MOMENT:
        out['truthfull_' + q] = tf[q]
    out.update(
        case_tag=tag, member=member, run_dir=d, host='ORCD', kind='lockstep',
        truth_leg='fDNS', sgs_mode=mode, houli=bool(houli),
        slurm_job=('' if job is None else str(job)),
        meta_present=bool(meta), meta_json=json.dumps(meta),
        n_stats=n, n_truthfull=int(len(sel)),
        T_shed=T_shed, t_start=t_start, dt=dt, L_dom=L_DOM,
        D=D, xc=xc, yc=yc, D_expected=D_exp,
        stat_times=a_t, truth_times=p_t[j],
        pairing_offset=off, pairing_offset_max=float(np.abs(off).max()),
        pairing_offset_max_T=float(np.abs(off).max() / T_shed),
        pairing_tolerance=float(tol), product_frame_dt=dt_prod,
        n_truth_unique=int(len(j_uniq)), n_dup_pairs=n_dup_pairs,
        dup_note='arm frames sharing one product frame; each counts '
                 'once per arm frame in the truth average (same '
                 'paired set, same n on both legs)',
        product=PRODUCT, product_sha256=sha256(ppath),
        valid=m_rig, n_m_rig=int(m_rig.sum()),
        U_series=U_SNAP[j], U_pair=U_SNAP[j],
        U_arm=U_arm, U_truth=U_truth,
        n_U_leg_split=int(_split.size), U_leg_split_frames=_split,
        U_leg_split_max=float(np.abs(U_arm - U_truth).max()),
        U_min=float(U_SNAP[j].min()), U_max=float(U_SNAP[j].max()),
        U_mean=float(U_SNAP[j].mean()),
        nondim_convention='CONVENTIONS 3 with INSTANTANEOUS U(t): the '
                          '*_star accumulators are sums of omega_j*D/U_j '
                          "and u_j/U_j, one U (the paired product frame's "
                          'U_snap) on both legs. The unsuffixed '
                          'accumulators are DIMENSIONAL and unchanged.',
        k_phys_shell=2.0 * np.pi * np.arange(sh.nk) / L_DOM,
        k_index=np.arange(sh.nk), shell_count=sh.count,
        rows_json=json.dumps(rows),
        u_mean_arm=np.array(u_mean_arm),
        u_mean_truth=np.array(u_mean_truth),
        u_mean_truth_raw=np.array(u_mean_truth_raw),
        v_mean_arm=np.array(v_mean_arm), v_mean_truth=np.array(v_mean_truth),
        velocity_convention='BOTH LEGS ROTATIONAL (mean-free). arm u,v '
                            'are puv(qh) already; truth u = ubar - U_snap '
                            'per frame (stored ubar is TOTAL: measured '
                            '<ubar>_m_rig == U_snap). truth_s_u_raw / '
                            'truth_s_u2_raw keep the unshifted sums. '
                            'Apply CONVENTIONS 3 +1 ONCE downstream.',
        shell_convention="rfft2(f*m_rig, norm='forward'); w2 kx=0,Nyq -> 1 "
                         "else 2; shell=rint(|k_idx|); nk=max+1, no clamp; "
                         "Parseval-verified at runtime")
    if m_train is not None:
        out['m_train'] = m_train
        out['n_m_train'] = int(m_train.sum())

    # panel frames: 3 T_shed (CONVENTIONS 3b/8) and the LAST stored frame,
    # both legs of truth in the same file so `vs fDNS` and `vs twin` can
    # never be confused downstream.
    i_short = int(np.argmin(np.abs(a_t - (t_start + PANEL_PERIODS * T_shed))))
    for name, i in (('short', i_short), ('long', n - 1)):
        p = pre[i]
        out[name + '_t'] = a_t[i]
        out[name + '_t_truth'] = p_t[j[i]]
        out[name + '_T'] = (a_t[i] - t_start) / T_shed
        out[name + '_arm'] = np.asarray(S[p + '_omega_arm'], np.float64)
        out[name + '_truth'] = np.asarray(OM[j[i]], np.float64)
        out[name + '_twin'] = np.asarray(S[p + '_omega_truth'], np.float64)
        out[name + '_u'] = np.asarray(S[p + '_u'], np.float64)
        out[name + '_v'] = np.asarray(S[p + '_v'], np.float64)
        out[name + '_u_truth'] = (np.asarray(UB[j[i]], np.float64)
                                  - U_SNAP[j[i]])          # rotational
        out[name + '_v_truth'] = np.asarray(VB[j[i]], np.float64)
        out[name + '_U'] = float(U_arm[i])
        out[name + '_U_arm'] = float(U_arm[i])
        out[name + '_U_truth'] = float(U_truth[i])
        if p + '_Pi' in S.files:
            out[name + '_Pi'] = np.asarray(S[p + '_Pi'], np.float64)
        if PIF is not None:
            out[name + '_Pi_truth'] = np.asarray(PIF[j[i]], np.float64)

    bs = os.path.join(d, 'brink_split.csv')
    if os.path.exists(bs):
        out['brink_split_csv'] = open(bs).read()

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, tag + '.npz'), **out)
    Um = float(np.mean(out['U_series']))
    print('%-32s n=%-4d nfull=%-4d max|off|=%.4f (%.4f T)  D=%.4f  '
          'm_rig=%d m_train=%s  dup=%d  short=%.3fT long=%.3fT  '
          '<u>_arm=%.2e <u_rot>_fdns=%.2e <u_raw>_fdns=%.3f U=%.3f  %s'
          % (tag, n, len(sel), np.abs(off).max(), np.abs(off).max() / T_shed,
             D, m_rig.sum(), out.get('n_m_train'), n_dup_pairs,
             float(out['short_T']), float(out['long_T']),
             float(np.mean(u_mean_arm)), float(np.mean(u_mean_truth)),
             float(np.mean(u_mean_truth_raw)), Um,
             out['product_sha256'][:12]), flush=True)
    print('%-32s U(t) over the paired frames: min %.6f max %.6f mean %.6f '
          '(ratio %.4f); T_shed table %.13f vs meta %s'
          % (tag, out['U_min'], out['U_max'], out['U_mean'],
             out['U_max'] / max(out['U_min'], 1e-30), T_shed,
             meta.get('T_shed')), flush=True)
    print('%-32s arm-clock vs truth-clock U differ on %d/%d frames, '
          'max |dU| = %.3e (frames %s)'
          % (tag, int(out['n_U_leg_split']), n, out['U_leg_split_max'],
             list(np.asarray(out['U_leg_split_frames']).tolist())[:8]),
          flush=True)


def main():
    only = sys.argv[1:] or None
    masks = {}
    rig_only = []
    for m in MEMBERS:
        p = os.path.join(OUT, 'mask_populations_%s.npz' % m)
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            # The mask producer's documented ABSENT branch (pull_fdns_masks
            # on a host without the family checkpoint) writes the file with
            # m_rig ONLY and records m_train_why_absent -- honour that case
            # instead of crashing on the whole fleet (first hit: the capeS
            # m_rig-only file left in OUT by capeS_stage2, 2026-08-12
            # sub6_pulls job 1852870).  L026: an absent m_train is never
            # defaulted to m_rig; the member is simply reduced maskless,
            # exactly as if the file were not there.
            if 'm_train' in z.files:
                masks[m] = np.asarray(z['m_train'], bool)
            else:
                rig_only.append(m)
    print('m_train available for: %s' % (sorted(masks) or 'NONE'), flush=True)
    if rig_only:
        print('m_rig-only mask files (producer absent-branch), reduced '
              'maskless: %s' % sorted(rig_only), flush=True)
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
            # L025: completeness is the explicit end-of-run stamp, never
            # file existence -- the NR_FLUSH_EVERY flush makes every
            # product file exist from mid-run onward, and a bundle reduced
            # from a mid-flight arm ships a moving statistics window.
            require_complete(d, what='pull_fdns_final7 %s' % tag)
            reduce_run(tag, member, run, mode, job, houli, masks)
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
