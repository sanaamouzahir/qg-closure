"""Core of the final rollout deliverable -- geometry, tokens, loader, panel.

CANVAS LAW FOR THIS DELIVERABLE (Sanaa, 2026-08-07): PNG only, and NO
ENGLISH ANYWHERE ON ANY CANVAS.  Permitted on-canvas text is mathematical
symbols, units, station values and the five arm tokens.  Everything a
sidecar used to carry -- population and pixel count, provenance, horizon,
frame count, saturating fraction, caveats -- moves OUT of the delivery
folder entirely and into docs/FINAL_ROLLOUT_PROVENANCE.md.  This narrows
CONVENTIONS 1b (which put that record in a per-figure sidecar): the record
is still mandatory, only its location changed.

TOKENS -- the complete list, nothing else anywhere:

    fDNS      the stored filtered-DNS product (the truth leg)
    DNS       the unfiltered fine 2048^2 record
    LES       coarse solver, no closure, WITH the grid-scale filter
    SMAG      Smagorinsky C_s = 0.15, WITH the grid-scale filter
    LES-CNN   the sgs_brink arm (sub-grid term + Brinkman commutator)

`LES-CNN` is Sanaa's ruling of 2026-08-07 and is used knowingly: that arm
injects the exact sub-grid term plus the exact Brinkman commutator
recomputed each step from the live fine twin, and contains no network.
She has been told and wants the name so it lines up with her other
LES-CNN models.  The identity is recorded in the provenance document, not
on the canvas -- she has forbidden English there.  There is no collision
with the real network arm (`04_nn_houli`), which is not in this
deliverable.

THE NO-FILTER RUNS ARE NEVER DRAWN.  `NR_ref_smag_cs0.15_20p` and
`NR_ref_none` exist and are excluded by construction: this module has no
token for them, so a canvas cannot name one.

NO STROUHAL NUMBER IS EVER PRINTED.  Sanaa: the flow is 2D and
Brinkman-penalized, and Brinkman adds error above Re ~ 1000, so an St on a
canvas would read as a claim the geometry does not support.

TIMES ARE NON-DIMENSIONAL AND INTEGER.  A canvas carries `t/T_s = 3`,
never `3.000` and never a raw `t = 104.538`.  The real time of every drawn
frame is in the provenance document.

D IS DERIVED FROM THE MEMBER'S OWN COARSE chi_obs, never from
DATASET_MANIFEST.md.  Cape's manifest says D = 1.0 / 1.256637 against the
correct 2.6471: a manifest read is a 7.01x error on any Pi*.  The value is
asserted here at configure time.

FIELD PANELS BLANK THE BODY AND NOTHING ELSE (Sanaa, 2026-08-07).  See
`display()`.  This is a DISPLAY rule.  IT DOES NOT TOUCH ANY METRIC
POPULATION: CONVENTIONS 2 still governs every computed quantity --
`m_train` for model-vs-truth, `m_rig` for arm-state-vs-truth-state -- and
every metric in fr_sets is computed on the RAW field over its ruled mask,
never on the display array.  Do not "fix" the metrics to match the
picture.
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

L = 25.132741228718345
N = 256

PULL = r'C:\Users\mouza\Downloads\Rollout_final_version_vs_fDNS\_pull'

# --------------------------------------------------------------- geometry
# Every entry is derived from that member's own coarse chi_obs by the rig
# formula (nr_common.valid_mask_from_chi) and asserted at export.
GEOM = {
    'FPC-const': dict(
        key='FPC', D=1.24840877940353,
        xc=12.550136990903122, yc=12.550136990903122,
        T_shed=2.9724018557226906, t_start=45.09,
        stations=(1.06, 1.54, 2.02),
        prefix='', vlim_short=(1.5, 2.0, 3.0), vlim_long=(2.0, 3.0, 5.0)),
    'FPCape-const': dict(
        key='FPCape', D=2.647116211854253,
        xc=5.024966445589716, yc=1.4029879626364226,
        T_shed=6.302657647272031, t_start=45.0,
        stations=(1.06, 1.54, 2.02),
        prefix='cape_', vlim_short=(1.5, 2.0, 3.0, 14.0),
        vlim_long=(3.0, 12.0, 18.0, 30.0)),
    'FPSub-sail_3900': dict(
        key='FPSub', D=3.9197387121417395,
        xc=7.4361115448425945, yc=12.598206841829157,
        T_shed=9.332711219385095, t_start=45.0,
        stations=(1.06, 1.54, 2.02),
        prefix='sub_', vlim_short=(1.5, 2.0, 3.0, 13.0),
        vlim_long=(3.0, 12.0, 18.0, 30.0)),
    # FPC-telS-A -- the TELEGRAPH-inflow member.  Same body as FPC-const
    # (same D, same x_c, same y_c: it is the same geometry file), but
    #   * T_shed is the MEAN of D/(0.21 U(t)) over [t_start, record end],
    #     nr_common.mean_shed_period -- 2.8154355, NOT FPC-const's
    #     2.9724019, which is D/(0.21 U_nominal) with U_nominal = 2.
    #     The two rigs (mseas reference, ORCD lockstep) share that one
    #     definition and both runs' meta.json carry it; it is asserted
    #     against them at configure time.
    #   * t_start is this member's own developed-flow floor 44.55.
    #   * U(t) is NOT a constant: the telegraph runs between 1.1282 and
    #     2.8718 (ratio 2.5455).  Every non-dimensionalisation therefore
    #     goes through the per-frame `*_star` accumulators -- see Case.
    #   * the vorticity limits are MEASURED for this member, not inherited.
    #     CONVENTIONS 3a forbids assuming FPC-const's limit transfers, and
    #     here it demonstrably does not: omega* = omega D/U(t), and the
    #     ruled 3 T_shed frame (t = 52.9963) falls in a LOW telegraph
    #     state, U = 1.1282, so the same vorticity reads 2.5455x larger
    #     there than it would at U = 2.  Measured on the member's own
    #     stored fDNS over m_rig, |omega*| exceeds
    #
    #         limit :  1.5     2.0     3.0     5.0     8.0
    #         3 T_s : 1.438%  1.256%  1.032%  0.758%  0.513%
    #         26 T_s: 1.157%  1.034%  0.828%  0.582%  0.339%
    #
    #     so 3a's ~1% criterion picks 3.0 at the short horizon and 2.0 at
    #     the long one -- against FPC-const's 1.5 / 3.0.  Both ladders
    #     carry 1.5/2/3/5 so the ~1% member of each is present and the
    #     cross-member anchor (3.0) is drawn on both; the range is in the
    #     FILENAME and Sanaa picks from it, as on the constant members.
    'FPC-telS-A': dict(
        key='FPC-telS-A', D=1.24840877940353,
        xc=12.550136990903122, yc=12.550136990903122,
        T_shed=2.815435513740509, t_start=44.550000000000004,
        stations=(1.06, 1.54, 2.02),
        prefix='telS_', vlim_short=(1.5, 2.0, 3.0, 5.0),
        vlim_long=(1.5, 2.0, 3.0, 5.0)),
}
D_EXPECTED = {'FPC-const': 1.24840877940353,
              'FPCape-const': 2.6471,
              'FPSub-sail_3900': 3.9197,
              'FPC-telS-A': 1.24840877940353}

# ------------------------------------------------------------------ arms
# token -> bundle stem, WITHOUT the member prefix
ARM_STEM = {
    'SMAG': '01_smagorinsky_houli',
    'LES': '05_coarse_houli',
    'LES-CNN': '07_subgrid_plus_brinkman',
}
TRUTH = 'fDNS'
DNS = 'DNS'

# ---------------------------------------------------------------- colour
# SUPERSEDED 2026-08-07.  The previous entry described a checker-validated
# categorical triple (#2471a3 / #0f9b8e / #c0392b) that is NO LONGER what
# is drawn; leaving it would be a false justification of the code below
# (L014 -- a comment is a claim).  Sanaa ruled the arm colours by hand and
# her ruling is what ships; the CVD caveat that came with dropping the
# checker-validated set is recorded in arm_palette's docstring.
# SANAA'S ARM COLOUR RULING, 2026-08-07 -- fDNS BOLD BLACK, SMAG PURPLE,
# LES DASHED RED, LES-CNN GREEN, DNS steel-blue dashed.  Taken from the ONE
# definition shared with the A/B/C/D battery (L009): this campaign has two
# figure engines and a ruling applied to one of them silently missing the
# other is exactly how two figures of the same run come to disagree.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'paper_plots'))
import arm_palette as _AP                                    # noqa: E402
COL = dict(_AP.COLOR)
# stations are ORDERED (x/D increasing), so they get a sequential ramp of
# ONE hue rather than categorical hues -- magnitude, not identity.
STATION_RAMP = ('#9ecae1', '#4292c6', '#08519c')
# secondary encoding so identity is never colour-alone
LS = dict(_AP.LS)
LW = dict(_AP.LW)

# FIELD COLOUR RANGES.  Every range is stated in the FILENAME, because
# CONVENTIONS 3a requires a panel to declare its scale and this canvas may
# carry no English.  FPC gets the ruled short scale 1.5 and the three long
# ranges Sanaa asked for.
#
# CAPE AND THE SUBMARINE GET THEIR OWN, and this is why: CONVENTIONS 3a
# says in terms that FPC's limit must NOT be assumed to transfer, because
# omega* = omega D / U and their D differs.  Measured on the stored fDNS
# over m_rig, p99|omega*| is 2.13 for FPC at the long horizon against
# 12.62 for cape and 13.02 for the submarine -- a factor ~6, not the ~2-3
# that D alone would give, so their shear layers really are stronger.  At
# +/-3 a cape panel saturates 3.0% of the population against FPC's 0.82%,
# i.e. it is the emptied-panel failure 3a exists to stop.  The extra
# ranges are FPC's triple rescaled by the same criterion
# (2/3/5 are 0.94/1.41/2.35 x FPC's p99, giving ~12/18/30 at p99 ~ 13),
# and +/-3 is kept alongside them as the cross-geometry anchor.  Nothing
# here is ruled: Sanaa picks from the filenames, as she does for FPC.
HORIZON_LABEL_ROUNDS = True

RHO_UNRANKABLE = 0.2      # below this a shell cannot be ranked by eps
RATIO_FLOOR_FRAC = 0.05   # CONVENTIONS 12 floor on the column-rms ratio
# a frame is "the same horizon" if it is within this many T_s.  The mseas
# reference arms saved at 53.84 (2.944 T_s) and the ORCD lockstep arm at
# 54.007 (3.000 T_s); both are the frame nearest 3 T_s that their own run
# stored, and the canvas claim is the INTEGER 3, which both satisfy.  The
# exact time of every drawn panel is recorded in the provenance document.
HORIZON_TOL_TS = 0.50
# bands the spectral ratio is reported in.  Never one aggregate: SMAG is
# 2.22x fDNS over k 64-100 and 0.02x over k 140-200, and a single k >= 64
# number (1.64) hides that sign change entirely (L005).
Z_BANDS = ((1, 20), (20, 64), (64, 100), (100, 140), (140, 200))

MEMBER = None
G = None
XD = YD = None
M_TRAIN = M_RIG = CHI = CHI_SP = None
BODY = None            # chi_obs > 0.5 -- the coarse Brinkman obstacle
SPONGE = None          # chi_sponge > 1e-2 -- the sponge frame
WRAP_ROWS = None       # rows zeroed on field panels, or None
WRAP_REC = None        # the measurement that decided it

# A "wrap strip" is the set of VALID rows that the top sponge band cuts off
# from the rest of the valid domain.  It is separated from the flow by the
# band, so on a panel it reads as a detached ribbon at the top edge -- and
# on cape it is the periodic image of the Brinkman sheet at the body's base
# (the cape occupies rows 0..40 and row 255 is periodically adjacent to row
# 0), i.e. penalization, not flow, exactly the quantity CONVENTIONS 3a
# says must never reach a panel.  It is cut only where it is MEASURED to be
# spurious: strip r.m.s. over sponge-band r.m.s. on the member's own stored
# fDNS.  The gate sits in a two-decade gap between the two members that
# have a strip at all (cape 579-963, submarine 0.9), so it is not a knob.
WRAP_MIN_EXCESS = 50.0


def _wrap_strip(member, m_rig):
    """Rows above the topmost fully-blank band, and the measurement that
    says whether they carry spurious field.  Returns (rows|None, record)."""
    nval = m_rig.sum(axis=1)
    dead = np.where(nval == 0)[0]
    rec = dict(gate=WRAP_MIN_EXCESS)
    if dead.size == 0 or dead.max() == N - 1:
        rec['strip'] = None
        rec['why'] = 'no valid rows above the topmost fully-blank band'
        return None, rec
    band = np.arange(dead.min(), dead.max() + 1)
    rows = np.arange(dead.max() + 1, N)
    rec['band_rows'] = [int(band.min()), int(band.max())]
    rec['strip_rows'] = [int(rows.min()), int(rows.max())]
    # measured on the member's own stored fDNS (arm-independent, so one
    # decision per member and every panel of that member is consistent)
    z = np.load(os.path.join(PULL, GEOM[member]['prefix'] + ARM_STEM['LES']
                             + '.npz'), allow_pickle=True)
    ratios = {}
    for h in ('short', 'long'):
        # per-frame U (CONVENTIONS 3), falling back to the series mean only
        # where the bundle predates the per-frame key -- on those members
        # U(t) is a constant and the two are the same number.
        U = (float(z['%s_U' % h]) if ('%s_U' % h) in z.files
             else float(np.mean(np.asarray(z['U_series'], float))))
        w = np.asarray(z['%s_truth' % h], float) * (GEOM[member]['D'] / U)
        s = float(np.sqrt((w[rows] ** 2).mean()))
        b = float(np.sqrt((w[band] ** 2).mean()))
        ratios[h] = dict(strip_rms=s, band_rms=b,
                         valid_rms=float(np.sqrt((w[m_rig] ** 2).mean())),
                         strip_max_abs=float(np.abs(w[rows]).max()),
                         excess=s / b if b > 0 else np.inf)
    rec['fDNS'] = ratios
    worst = min(v['excess'] for v in ratios.values())
    rec['min_excess'] = float(worst)
    if worst < WRAP_MIN_EXCESS:
        rec['cut'] = False
        return None, rec
    rec['cut'] = True
    return rows, rec


def configure(member):
    """Bind the module to one member.  Idempotent; every entry point
    checks, because a cape field scaled by FPC's D is a 2.1x error."""
    global MEMBER, G, XD, YD, M_TRAIN, M_RIG, CHI, CHI_SP, BODY, SPONGE
    global WRAP_ROWS, WRAP_REC
    G = dict(GEOM[member])
    MEMBER = member
    assert abs(G['D'] - D_EXPECTED[member]) < 1e-3, (
        '%s: D %.6f against the registry %.6f -- the manifest must never be '
        'the source of D' % (member, G['D'], D_EXPECTED[member]))
    dx = L / N
    XD = (np.arange(N) * dx - G['xc']) / G['D']
    YD = (np.arange(N) * dx - G['yc']) / G['D']
    mp = np.load(os.path.join(PULL, 'mask_populations_%s.npz' % member),
                 allow_pickle=True)
    M_TRAIN = np.asarray(mp['m_train'], bool)
    M_RIG = np.asarray(mp['m_rig'], bool)
    assert not (M_TRAIN & ~M_RIG).any(), 'm_train must be a subset of m_rig'
    ch = np.load(os.path.join(PULL, 'chi_obs_coarse.npz'))
    CHI = np.asarray(ch['%s_chi_obs' % member], float)
    # the body outline is traced from chi_obs, never from an assumed shape;
    # this is the assertion that it exists at all
    assert (CHI > 0.5).sum() > 0, '%s: no obstacle in chi_obs' % member
    BODY = CHI > 0.5
    CHI_SP = np.asarray(ch['%s_chi_sponge' % member], float)
    SPONGE = CHI_SP > 1e-2
    # L008: m_rig is shipped by a different producer (the rig, via
    # mask_populations_*.npz) than these two chi maps, so this is a real
    # cross-artifact identity and can fail.  It is also the answer to the
    # 2026-08-07 question about the y = 0 gap: m_rig excludes the coarse
    # Brinkman body and the sponge AND NOTHING ELSE, so a profile drawn on
    # m_rig is ALREADY the "Brinkman and sponge only" population.
    assert np.array_equal(M_RIG, (~BODY) & (~SPONGE)), (
        '%s: m_rig is not exactly (chi_obs<=0.5 & chi_sponge<=1e-2)'
        % member)
    WRAP_ROWS, WRAP_REC = _wrap_strip(member, M_RIG)
    return G


# ------------------------------------------------- shaded regions (Sanaa b)
# CONVENTIONS 1b permits mathematical symbols on a canvas and bans prose, so
# a shaded region is identified by its DEFINING INEQUALITY in the legend.
# Every span in this deliverable goes through one of these helpers, so a
# shaded area without a legend entry is now impossible by construction
# rather than by review.
WAKE_CORE_LAB = r'$|y-y_c|/D<1/2$'
WAKE_CORE_COL = '#f2c14e'
BODY_LAB = r'$\chi_{\mathrm{obs}}>1/2$'
BODY_COL = '#4d4d4d'
SPONGE_LAB = r'$\chi_{\mathrm{sp}}>10^{-2}$'
SPONGE_COL = '#5b8db8'
UNRANK_LAB = r'$\rho(k)<0.2$'
UNRANK_COL = '#7f8c8d'


def shade_wake(ax, label=True):
    """The wake-core band the core statistics are averaged over."""
    ax.axvspan(-0.5, 0.5, color=WAKE_CORE_COL, alpha=0.14, lw=0,
               label=(WAKE_CORE_LAB if label else None))


def shade_unrankable(ax, label=True):
    ax.axhspan(-1.05, RHO_UNRANKABLE, color=UNRANK_COL, alpha=0.12, lw=0,
               label=(UNRANK_LAB if label else None))


def _runs(flag):
    """Contiguous True runs of a 1-D boolean, as (start, stop_inclusive)."""
    out, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def shade_column_exclusions(ax, ix, label=True, xlim=(-4.0, 4.0)):
    """Mark, on a (y-y_c)/D axis, the segments of column `ix` that are the
    coarse Brinkman body and the sponge.

    This is what the FULL-FRAME profile variant needs (Sanaa 2026-08-07a):
    the curve is drawn everywhere, and the two segments where it is not
    flow are named rather than deleted.  A gap in the m_rig version and a
    marked band here are the SAME pixels -- that identity is asserted in
    `configure`."""
    seen = set()
    for flag, col, lab in ((BODY[:, ix], BODY_COL, BODY_LAB),
                           (SPONGE[:, ix], SPONGE_COL, SPONGE_LAB)):
        for a, b in _runs(flag):
            lo = YD[a] - 0.5 * (YD[1] - YD[0])
            hi = YD[b] + 0.5 * (YD[1] - YD[0])
            # a legend colour that appears nowhere on the canvas is worse
            # than no entry: FPC's sponge sits at y/D 9.14-10.0, outside
            # the [-4, 4] window, and the first render carried its swatch
            # against blank axes.  Runs outside the drawn window are
            # skipped, entry and all.  (Found by reading the canvas.)
            if xlim is not None and (hi < xlim[0] or lo > xlim[1]):
                continue
            ax.axvspan(lo, hi, color=col, alpha=0.20, lw=0,
                       label=(lab if (label and lab not in seen) else None))
            seen.add(lab)
    return sorted(seen)


def display(arr):
    """The array a FIELD PANEL draws.  DISPLAY ONLY -- see the module head.

    Sanaa's ruling of 2026-08-07.  The panel blanks the COARSE BRINKMAN
    OBSTACLE and nothing else, by setting the field to 0 there; on
    `seismic` centred at 0 that is the neutral colour, so the body reads
    blank and its traced outline sits on a seamless background.

    What this replaces and why it was wrong: the panel used to NaN out the
    whole `~m_rig` exclusion.  That is far larger than the body -- it is
    the sponge frame as well -- and, worse, `imshow(interpolation=
    'gaussian')` SPREADS NaN into its neighbours, so a one-cell-jagged
    mask grew a soft white ring standing between the outline and the flow.
    That ring is the halo Sanaa reported; zeroing rather than NaN-ing
    removes its mechanism, not just its extent.  (Measured on FPC-const:
    `~m_rig` is 7,103 px of which 6,976 are the sponge frame and exactly
    127 -- the chi_obs > 0.5 disc -- are the body.)

    Cape additionally has its top wrap strip zeroed; see `_wrap_strip`.
    """
    _req()
    out = np.array(arr, dtype=float, copy=True)
    out[BODY] = 0.0
    if WRAP_ROWS is not None:
        out[WRAP_ROWS, :] = 0.0
    return out


def _req():
    if MEMBER is None:
        raise RuntimeError('fr_core.configure(<member>) first')


def tshed(t):
    return (float(t) - G['t_start']) / G['T_shed']


def itshed(t):
    """The integer T_s label a canvas is allowed to carry."""
    return int(round(tshed(t)))


def bundle(token):
    return os.path.join(PULL, G['prefix'] + ARM_STEM[token] + '.npz')


# ------------------------------------------------------------------ case
class Case(object):
    """One reduced arm.  Raw accumulators in, CENTRAL statistics out.

    CONVENTIONS 13: divide by n_stats FIRST, then centre.  The moment maps
    are ROTATIONAL (mean-free) with U(t) carried separately, so
    <u>/U = <u_rot>/U + 1 and both are reported.

    INSTANTANEOUS U(t).  CONVENTIONS 3 non-dimensionalises with U(t).  A
    bundle that carries the `*_star` accumulators has already done that
    frame by frame -- they are sums of omega_j D/U_j and u_j/U_j -- and
    this class then divides by NOTHING further (self.U_den = 1, self.D_num
    = 1).  A bundle without them is a CONSTANT-inflow member, where
    dividing the time average by the single U is the same arithmetic; the
    pull asserts that equivalence where it can be tested.  Which path a
    Case took is `self.star`, and it is recorded per member.

    Why it matters here: FPC-telS-A's telegraph inflow runs
    U = 1.1282..2.8718 (ratio 2.5455) inside the averaging window, so a
    mean-U rescale of a dimensional average is not the time average of
    omega* at all.
    """

    def __init__(self, token):
        _req()
        self.token = token
        p = bundle(token)
        self.z = np.load(p, allow_pickle=True)
        self.path = p
        self.tag = str(self.z['case_tag'])
        self.run_dir = str(self.z['run_dir'])
        self.host = str(self.z['host'])
        self.kind = str(self.z['kind'])
        self.member = str(self.z['member'])
        assert self.member == MEMBER, (
            '%s carries member %s while fr_core is configured for %s'
            % (self.tag, self.member, MEMBER))
        # the truth leg must be the STORED product on every arm here
        leg = (str(self.z['truth_leg']) if 'truth_leg' in self.z.files
               else 'fDNS')
        assert leg == 'fDNS', (
            '%s: truth leg is %r, not the stored fDNS product' % (self.tag,
                                                                  leg))
        self.n = int(self.z['n_stats'])
        self.valid = np.asarray(self.z['valid'], bool)
        assert int(self.valid.sum()) == int(M_RIG.sum()), (
            '%s: stored mask %d px against configured m_rig %d px'
            % (self.tag, self.valid.sum(), M_RIG.sum()))
        Us = np.asarray(self.z['U_series'], float)
        self.U = float(np.mean(Us))
        self.U_min, self.U_max = float(Us.min()), float(Us.max())
        self.star = ('%s_s_om2_star' % 'arm') in self.z.files
        # The star accumulators divide by U(t) ONLY -- the D factors of
        # CONVENTIONS 3 stay here, where they already were, so exactly one
        # thing changes on the star path: the U divisor becomes 1.  (D is
        # never folded into an accumulator: it would differ by a power of D
        # per quantity, which is the L002 double-conversion trap.)
        self.D_num = G['D']
        self.U_den = 1.0 if self.star else self.U
        self.sfx = '_star' if self.star else ''
        assert self.star or self.U_max == self.U_min, (
            '%s: U(t) varies %.6f..%.6f but the bundle carries no *_star '
            'accumulators -- a mean-U rescale of a dimensional time average '
            'is not the time average of the non-dimensional field '
            '(CONVENTIONS 3). Re-pull with the U(t)-aware reducer.'
            % (self.tag, self.U_min, self.U_max))
        st = np.asarray(self.z['stat_times'], float)
        self.t0, self.t1 = float(st.min()), float(st.max())
        self.k = np.asarray(self.z['k_phys_shell'], float)
        self.sgs_mode = (str(self.z['sgs_mode']) if 'sgs_mode' in self.z.files
                         else json.loads(str(self.z['meta_json'])).get('arm'))

    # ---- moments -----------------------------------------------------
    def moments(self, leg):
        g = lambda m: (np.asarray(self.z['%s_s_%s%s' % (leg, m, self.sfx)],
                                  float) / self.n)
        mu, mv = g('u'), g('v')
        uu = g('u2') - mu * mu
        vv = g('v2') - mv * mv
        uv = g('uv') - mu * mv
        bad = int((uu[self.valid] < 0).sum() + (vv[self.valid] < 0).sum())
        assert bad == 0, ('%s/%s: %d negative central variances -- the '
                          'n_stats divisor is wrong' % (self.tag, leg, bad))
        return dict(mu=mu, mv=mv, uu=uu, vv=vv, uv=uv)

    def profile(self, leg, xd, which, pop='m_rig'):
        """`pop` selects the POPULATION the curve is drawn on.

        'm_rig'  -- the ruled arm-state population (CONVENTIONS 2 row 2):
                    rows outside it are NaN, so the curve breaks there.
        'full'   -- every row of the column, nothing removed.  The two
                    segments that are not flow (the coarse Brinkman body
                    and the sponge) are then SHADED and named in the
                    legend by `shade_column_exclusions` instead of being
                    deleted.  Sanaa 2026-08-07(a): the break at y = 0 on
                    the submarine is the hull (chi_obs = 1.0 over rows
                    124-132 at x/D = 1.06), and she asked to see the
                    curve drawn through it with the population made
                    unmistakable rather than inferred from a gap.

        The NUMBERS ARE THE SAME OBJECT either way -- one call, one
        expression, one divisor; `pop` only chooses which rows are shown.
        No metric in this deliverable uses 'full'."""
        assert pop in ('m_rig', 'full'), pop
        i = int(np.argmin(np.abs(XD - xd)))
        M = self.moments(leg)
        U = self.U_den
        if which == 'u_mean_total':
            y = M['mu'][:, i] / U + 1.0
        elif which == 'u_mean_rot':
            y = M['mu'][:, i] / U
        elif which == 'u_rms':
            y = np.sqrt(np.maximum(M['uu'][:, i], 0.0)) / U
        elif which == 'v_rms':
            y = np.sqrt(np.maximum(M['vv'][:, i], 0.0)) / U
        elif which == 'uu':
            y = M['uu'][:, i] / U ** 2
        elif which == 'vv':
            y = M['vv'][:, i] / U ** 2
        elif which == 'uv':
            y = M['uv'][:, i] / U ** 2
        else:
            raise KeyError(which)
        if pop == 'full':
            return YD, y
        return YD, np.where(self.valid[:, i], y, np.nan)

    def col_rms_omega(self, leg):
        """Time-averaged column r.m.s. of omega*, from the accumulated
        <omega^2> map -- never from one frame.  The instantaneous wake is
        a chain of discrete cores, so a column landing between two of them
        reads near-null and any ratio taken there is shedding phase."""
        m2 = np.asarray(self.z['%s_s_om2%s' % (leg, self.sfx)],
                        float) / self.n
        m2 = m2 * (self.D_num / self.U_den) ** 2
        out = np.full(N, np.nan)
        for i in range(N):
            c = self.valid[:, i]
            if c.sum() >= 8:
                out[i] = np.sqrt(m2[c, i].mean())
        return out

    # ---- spectra -----------------------------------------------------
    def spectrum(self, leg, what):
        """Z(k), E(k) of the SAME field every other quantity here uses:
        omega* on the star path (the shells were accumulated on
        omega_j D/U_j frame by frame), dimensional omega otherwise.  The
        panels are log-log and the arms share one truth, so the constant
        is common to every curve either way -- but mixing the two inside
        one figure would not be, which is why the suffix is one attribute.
        """
        if what == 'Z':
            return (np.asarray(self.z['%s_s_Zk%s' % (leg, self.sfx)], float)
                    / self.n)
        if what == 'E':
            key = '%s_E_from_Z%s' % (leg, self.sfx)
            if key in self.z.files:
                return np.asarray(self.z[key], float) / self.n
            Z = self.spectrum(leg, 'Z')
            kp = np.asarray(self.z['k_phys_shell'], float)
            E = np.zeros_like(Z)
            nz = kp > 0
            E[nz] = Z[nz] / kp[nz] ** 2
            return E
        raise KeyError(what)

    # ---- fields ------------------------------------------------------
    def field_U(self, horizon):
        """U at the drawn frame.  CONVENTIONS 3 is INSTANTANEOUS; a panel
        of a telegraph member scaled by the window mean would be wrong by
        up to 2.55x.  Bundles that predate the key are constant-inflow
        members, where the frame value IS the mean."""
        k = '%s_U' % horizon
        return float(self.z[k]) if k in self.z.files else self.U

    def field(self, horizon, leg):
        # the stored panel arrays are DIMENSIONAL on every bundle (the
        # star accumulators are the moment maps, not the snapshots), so
        # this scaling is applied here on both paths
        return (np.asarray(self.z['%s_%s' % (horizon, leg)], float)
                * (G['D'] / self.field_U(horizon)))

    def field_t(self, horizon):
        return float(self.z['%s_t' % horizon])

    def has_long(self):
        return abs(self.field_t('long') - self.field_t('short')) > 1e-6

    def pi(self, horizon, leg):
        k = ('%s_Pi' % horizon) if leg == 'arm' else ('%s_Pi_truth' % horizon)
        if k not in self.z.files:
            return None
        return np.asarray(self.z[k], float)


# --------------------------------------------------------- shell machinery
def _shell_index():
    kx = np.fft.rfftfreq(N) * N
    ky = np.fft.fftfreq(N) * N
    idx = np.rint(np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)).astype(int)
    w = np.full(kx.shape, 2.0)
    w[0] = 1.0
    if N % 2 == 0:
        w[-1] = 1.0
    return idx, np.broadcast_to(w, idx.shape)


IDX, W2 = _shell_index()
NSH = int(IDX.max()) + 1


def shellsum(x2d):
    return np.bincount(IDX.ravel(), (x2d * W2).ravel(), minlength=NSH)[:NSH]


def eps_amp_rho(arm, truth, mask):
    """eps, amplitude ratio and the coherence the identity recovers.

    CONVENTIONS 6:  eps^2 = 1 + a^2 - 2 a rho.  amp is reported BESIDE eps
    always, and rho is recovered from the identity rather than measured a
    second way, so the identity is a free consistency check rather than an
    independent claim.  Below rho ~ 0.2 the phase is gone and eps cannot
    rank an arm: at rho = 0 the minimum of eps is 1, attained by
    predicting NOTHING, so a lower eps there means more damping, not more
    skill.  Those shells are marked, never quietly ranked.
    """
    m = mask.astype(float)
    Fa = np.fft.rfft2(arm * m, norm='forward')
    Ft = np.fft.rfft2(truth * m, norm='forward')
    Sa = shellsum(np.abs(Fa) ** 2)
    St = shellsum(np.abs(Ft) ** 2)
    Sd = shellsum(np.abs(Fa - Ft) ** 2)
    ok = St > 0
    eps = np.full(NSH, np.nan)
    amp = np.full(NSH, np.nan)
    eps[ok] = np.sqrt(Sd[ok] / St[ok])
    amp[ok] = np.sqrt(Sa[ok] / St[ok])
    rho = np.full(NSH, np.nan)
    good = ok & (amp > 0)
    rho[good] = (1.0 + amp[good] ** 2 - eps[good] ** 2) / (2.0 * amp[good])
    return eps, amp, rho


# ------------------------------------------------------------------ panel
def field_panel(ax, fig, raw, token, t, vlim, cbar=True, title=True):
    """One omega* panel.  `raw` is the UNMODIFIED omega* field; the panel
    draws `display(raw)` and reports the saturating fraction on `m_rig`.

    seismic, centred at 0, origin lower, the coarse Brinkman obstacle
    zeroed (and cape's top wrap strip with it), the outline traced in
    BLACK from the member's own chi_obs at the 0.5 contour -- i.e. on the
    Brinkman geometry, which for the cylinder is a circle and for cape and
    the submarine is whatever chi_obs actually is.  Nothing else is
    blanked: the sponge frame and the upstream cut are DRAWN.

    The saturating fraction is deliberately measured on the RAW field over
    `m_rig`, not on the drawn array: zeroed pixels cannot saturate, and a
    fraction whose denominator silently included them would drift with the
    display rule.  CONVENTIONS 2 is untouched by any of this.

    This generalises fields_check/plot_fixed3.panel, whose colour rule it
    keeps verbatim, in exactly three ways the deliverable requires: the
    limit is a caller argument, the body outline is drawn, and the blank
    is the body rather than the validity mask.  The English saturation
    sentence that function writes into the title is dropped -- no English.
    """
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    raw = np.asarray(raw, float)
    pop = raw[M_RIG]
    pop = pop[np.isfinite(pop)]
    sat = float(np.sum(np.abs(pop) > vlim) / max(pop.size, 1)) * 100.0
    im = ax.imshow(display(raw), origin='lower', cmap='seismic',
                   vmin=-vlim, vmax=vlim, interpolation='gaussian',
                   aspect='equal')
    ax.contour(CHI, levels=[0.5], colors='k', linewidths=1.3)
    if title:
        ax.set_title('%s        $t/T_s = %d$' % (token, itshed(t)),
                     fontsize=11.5)
    ax.set_xticks([])
    ax.set_yticks([])
    # a field panel is a picture, not a plot: the half-frame the global
    # style leaves behind reads as an axis and is not one
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color('#999999')
    if cbar:
        d = make_axes_locatable(ax)
        fig.colorbar(im, cax=d.append_axes('right', size='4%', pad=0.06))
    return sat, im


# ----------------------------------------------------------------- labels
# EVERY AXIS STATES ITS QUANTITY AS THE EXPRESSION THE CODE COMPUTES.
# Sanaa, 2026-08-07: the word "rms" is not to appear -- the operator is
# written out.  A label asserting something the code does not do is a
# defect (L014), so each string below is checked against its producer:
#
#   COLRMS      Case.col_rms_omega: <omega^2> accumulated over the stat
#               frames, divided by n_stats (time average), then averaged
#               over the VALID cells of the column (y average), then the
#               square root.  Hence <.>_{y,t} under one radical.
#   EPS/AMP     eps_amp_rho: rfft2 of (field * m), m the m_rig indicator,
#               summed over the ring |k|; the difference is taken in the
#               order arm - fDNS and that orientation is used everywhere.
#   RHO         RECOVERED from the identity of CONVENTIONS 6, not measured
#               a second way -- so the label is the identity itself.
#   TZ          transfer(): Re{ conj(F{m*omega}) F{m*Pi} } summed on the
#               ring, with omega the DIMENSIONAL vorticity (the panel
#               divides the non-dimensionalisation back out).
_OM = r'\omega^{*}'
_OMT = r'\omega^{*}_{fDNS}'
COLRMS = r'$\left[\langle %s{}^{2}\rangle_{y,t}\right]^{1/2}$' % _OM
COLRMS_DIFF = (r'$\left[\langle %s{}^{2}\rangle_{y,t}\right]^{1/2}-'
               r'\left[\langle %s{}^{2}\rangle_{y,t}\right]^{1/2}$'
               % (_OM, _OMT))
COLRMS_RATIO = (r'$\left[\langle %s{}^{2}\rangle_{y,t}\right]^{1/2}\,/\,'
                r'\left[\langle %s{}^{2}\rangle_{y,t}\right]^{1/2}$'
                % (_OM, _OMT))
# Sanaa 2026-08-07 (c): the population indicator `m` is DROPPED from every
# label -- she reads it as "model", and it is redundant because the
# population is stated in the sidecar for every figure (CONVENTIONS 1b) and
# the valid-zeroing is unconditional in eps_amp_rho.  The OPERATION is
# unchanged: the field is still valid-zeroed before the transform, the same
# windowing on both legs (CONVENTIONS 2, L013).  Only the label moved.
EPS_LAB = (r'$\epsilon(k)=\left[\sum_{|k|}|\mathcal{F}\{%s-%s\}|^{2}'
           r'\,/\,\sum_{|k|}|\mathcal{F}\{%s\}|^{2}\right]^{1/2}$'
           % (_OM, _OMT, _OMT))
AMP_LAB = (r'$a(k)=\left[\sum_{|k|}|\mathcal{F}\{%s\}|^{2}'
           r'\,/\,\sum_{|k|}|\mathcal{F}\{%s\}|^{2}\right]^{1/2}$'
           % (_OM, _OMT))
RHO_LAB = (r'$\rho(k)=\left(1+a(k)^{2}-\epsilon(k)^{2}\right)'
           r'\,/\,2\,a(k)$')
TZ_LAB = (r'$T_Z(k)=\sum_{|k|}\mathrm{Re}\,'
          r'\overline{\mathcal{F}\{\omega\}}\,\mathcal{F}\{\Pi\}$')
U_MEAN_TOT = r'$\langle u\rangle/U$'
# the rotational panel is the total minus the free stream, exactly:
# Case.profile returns mu/U for 'u_mean_rot' and mu/U + 1 for
# 'u_mean_total', so the two labels differ by 1 and say so.
U_MEAN_ROT = r'$\langle u\rangle/U-1$'
U_RMS = r"$\left[\langle u'^{2}\rangle\right]^{1/2}/U$"
V_RMS = r"$\left[\langle v'^{2}\rangle\right]^{1/2}/U$"
UU = r"$\langle u'u'\rangle/U^{2}$"
VV = r"$\langle v'v'\rangle/U^{2}$"
UV = r"$\langle u'v'\rangle/U^{2}$"


def save(fig, path):
    """PNG ONLY.  No pdf, no sidecar, nothing else reaches the folder.

    The retry is not defensive padding: on Windows `shutil.rmtree` marks a
    directory for deletion but the entry survives until every handle
    closes, so `makedirs(exist_ok=True)` reports success on a
    PENDING-DELETE directory and the very next `open()` inside it raises
    ENOENT.  That is what emptied FPC's 02/03/04/05 on the 2026-08-07
    rebuild.  Recreating and retrying is the only fix that works from
    inside the writer.
    """
    d = os.path.dirname(path)
    for attempt in range(6):
        os.makedirs(d, exist_ok=True)
        try:
            fig.savefig(path, dpi=220)
            plt.close(fig)
            return path
        except (FileNotFoundError, PermissionError, OSError):
            if attempt == 5:
                plt.close(fig)
                raise
            time.sleep(0.4 * (attempt + 1))
    raise AssertionError('unreachable')


def style():
    plt.rcParams.update({
        'font.size': 10.5, 'axes.grid': True, 'grid.alpha': 0.22,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.labelsize': 12.0, 'legend.frameon': False,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'lines.solid_capstyle': 'round',
    })
