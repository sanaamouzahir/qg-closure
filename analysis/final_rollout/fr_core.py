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

# QG_ABCD_PULL overrides the default delivery-tree location (same idiom
# as pp_abcd.PULL, added there 2026-08-17 after the Downloads mirror was
# removed in a cleanup; env support added HERE 2026-09-20 so a staged
# mirror serves both engines without editing either -- L009).
PULL = os.environ.get(
    'QG_ABCD_PULL',
    r'C:\Users\mouza\Downloads\Rollout_final_version_vs_fDNS\_pull')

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
    #     so 3a's ~1% criterion picked 3.0 at the short horizon and 2.0 at
    #     the long one -- against FPC-const's 1.5 / 3.0.
    #
    #     SANAA RULED 1.5 AT BOTH HORIZONS, 2026-08-10, and that is what
    #     ships.  It is a TIGHTER scale than the ~1% pick, so it saturates
    #     more -- 1.438% (3 T_s) and 1.157% (26 T_s) of the member's own
    #     stored fDNS over m_rig, read straight off the ladder above --
    #     and faint structure becomes MORE visible, not less.  Both
    #     numbers are still within half a point of the 3a criterion, and
    #     1.5 is FPC-const's ruled short-horizon limit, so the telegraph
    #     member's panels are now directly comparable with the constant
    #     member's.  The ladder itself (1.5/2/3/5) is NOT deleted: it
    #     still ships in `fieldplots/`, which exists to be chosen from.
    #     Only the DELIVERED sets 01/02/04/05 are pinned to 1.5.
    'FPC-telS-A': dict(
        key='FPC-telS-A', D=1.24840877940353,
        xc=12.550136990903122, yc=12.550136990903122,
        T_shed=2.815435513740509, t_start=44.550000000000004,
        stations=(1.06, 1.54, 2.02),
        prefix='telS_', vlim_short=(1.5,),
        vlim_long=(1.5,)),
    # ---- OOD members, registered 2026-08-11 AHEAD of their pulls so the
    # delivery runs with no manual step the day the rollouts land.
    #   * t_start / T_shed are the values the members' OWN runs carry
    #     (meta.json of NR_ref_*_33p / _32p and NR_SGSBRINK_33P / _32P,
    #     read 2026-08-11; the reference and lockstep rigs agree exactly).
    #   * D: cape_short measured on its own preflight coarse chi
    #     (ml_closure/metrics.D_FROM_CHI, PREFLIGHT_newcases); sail_6000 is
    #     the SAME body as sail_3900 (only nu changes) so it shares its D
    #     and its xc/yc exactly, the same body-sharing telS-A has with FPC.
    #   * xc/yc None => DERIVED at configure() from the member's own
    #     chi_obs by the rig formula (mask centroid), once add_member_chi
    #     has landed the map -- the fat cape is a NEW body whose centroid
    #     is measured, never guessed.
    #   * vlim None => the CONVENTIONS 3a ~1% pick is MEASURED at
    #     configure() on the member's own stored fDNS over m_rig (3a
    #     forbids inheriting another member's limit; measuring it is the
    #     section's own criterion, recorded in the provenance).
    'FPCape-const_short': dict(
        key='FPCape-const_short', D=2.6609876581600522,
        xc=None, yc=None,
        T_shed=6.3356849003810565, t_start=10.35,
        stations=(1.06, 1.54, 2.02),
        prefix='capeS_', vlim_short=None, vlim_long=None),
    'FPSub-sail_6000': dict(
        key='FPSub-sail_6000', D=3.9197387121417395,
        xc=7.4361115448425945, yc=12.598206841829157,
        T_shed=9.332711219385121, t_start=5.8500000000000005,
        stations=(1.06, 1.54, 2.02),
        prefix='sub6_', vlim_short=None, vlim_long=None),
    # FPSq-chirp -- SQUARE PRISM (new geometry) with the swept-sine
    # (sine(P1->P2)) inlet: BOTH axes are OOD at once.  Registered
    # 2026-08-12, the day all three arms landed.
    #   * MODULATED member: U(t) in [1.1282, 2.8718] -- every
    #     non-dimensionalisation runs through the per-frame `*_star`
    #     accumulators exactly as on FPC-telS-A (Case keys on the
    #     bundle's own `arm_s_om2_star`, no name branch).
    #   * T_shed = MEAN of D/(0.21 U(t)) over [23.85, 119.7]
    #     (nr_common.mean_shed_period); the two reference arms' and the
    #     ORCD lockstep's meta all carry this exact value.
    #   * t_start = 23.85, the G5 developed-flow floor shared by all
    #     three arms (LOCKSTEP_STAGE_OK.json).
    #   * D = the rig circle-equivalent from the member's own coarse
    #     chi_obs -- the CONVENTIONS 3 starring/station scale, asserted
    #     against the chi map at configure.  The manifest side (1.2566,
    #     the drag reference length) is a DIFFERENT object and lives in
    #     the cdcl stage record, not here.
    #   * xc/yc None => derived from its own chi at configure; vlim
    #     None => the 3a ~1% pick measured on its own stored fDNS.
    #   * prefix 'sq' (no underscore) -- matches the ORCD lockstep
    #     bundle sq07_subgrid_plus_brinkman.npz produced by Slurm
    #     20308318.
    'FPSq-chirp': dict(
        key='FPSq-chirp', D=1.4229738718645,
        xc=None, yc=None,
        T_shed=3.712797236995479, t_start=23.85,
        stations=(1.06, 1.54, 2.02),
        prefix='sq', vlim_short=None, vlim_long=None),
}
D_EXPECTED = {'FPC-const': 1.24840877940353,
              'FPCape-const': 2.6471,
              'FPSub-sail_3900': 3.9197,
              'FPC-telS-A': 1.24840877940353,
              'FPCape-const_short': 2.6609876581600522,
              'FPSub-sail_6000': 3.9197387121417395,
              'FPSq-chirp': 1.4229738718645}

# CONVENTIONS 3a ladder the ~1% pick is chosen from when a member has no
# ruled/measured vlim yet.  Spans every family's measured picks (FPC 1.5-3,
# cape/sub 12-14); the pick is the ladder value whose saturating fraction
# on the member's own stored fDNS over m_rig is closest to 1%.
VLIM_LADDER = (1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 12.0, 13.0, 14.0, 18.0,
               20.0, 30.0)

# ------------------------------------------------------------------ arms
# token -> bundle stem, WITHOUT the member prefix
ARM_STEM = {
    'SMAG': '01_smagorinsky_houli',
    'LES': '05_coarse_houli',
    'LES-CNN': '07_subgrid_plus_brinkman',
}
TRUTH = 'fDNS'
DNS = 'DNS'

# ------------------------------------------- WHICH fDNS RECORD IS THE TRUTH
# (Sanaa, 2026-08-10: ONE fDNS curve per canvas, and it must be the stored
# fDNS product.)
#
# Every arm bundle carries its OWN accumulation of the stored fDNS truth,
# over that arm's own frame set.  There is exactly one LES, one SMAG and one
# LES-CNN bundle per member -- verified: `bundle()` builds one explicit path
# per token, and no duplicate or variant LES bundle exists in the pull.  But
# the two rigs do not share a frame set (FINAL_ROLLOUT_PROVENANCE, "Sets 01 /
# 02 / 04 / 05"), so the truth records group two ways:
#
#   LES  (NR_ref_none_houli*)        \  mseas reference rig -- BIT-IDENTICAL
#   SMAG (NR_ref_smag_cs0.15_houli*) /  truth arrays (verified exactly equal)
#   LES-CNN (NR_SGSBRINK_*)             ORCD lockstep rig -- its own window
#
# Drawing "every distinct truth average" therefore put TWO black curves under
# one `fDNS` token.  Both are the stored product -- neither is the live twin,
# and `Case.__init__` asserts `truth_leg == 'fDNS'` on every bundle -- but the
# windows differ, and on the slowest-converging statistic that shows: the two
# records differ by up to 30.2% (FPC-const), 16.2% (cape), 13.2% (submarine)
# and 6.3% (telS-A) in <u'v'>.
#
# THE RULE: the drawn truth is the record of ONE NAMED ARM, the mseas
# reference leg.  It is selected BY TOKEN here, never by "whichever was drawn
# first", so the choice is auditable and cannot silently follow case order.
# The other rig's window is not discarded -- it is measured against this one
# and written into the provenance record by `truth_provenance`.
TRUTH_ARM = 'LES'


def truth_case(cases):
    """The ONE case whose stored-fDNS record is drawn as `fDNS`."""
    for c in cases:
        if c.token == TRUTH_ARM:
            return c
    # never silently fall back to cases[0]: that is the ordering-dependent
    # behaviour this function exists to remove
    raise KeyError('no %r arm among %s -- the truth leg is selected by name'
                   % (TRUTH_ARM, [c.token for c in cases]))


def truth_provenance(cases):
    """What the drawn truth is, and what the other rig's window would give.

    CONVENTIONS 1b keeps this off the canvas, so an alternative truth record
    that exists but is not drawn has to be recorded here or it is lost."""
    ref = truth_case(cases)
    out = dict(drawn_truth_arm=TRUTH_ARM, drawn_truth_leg='fDNS',
               drawn_run_dir=ref.run_dir, n_stats=ref.n,
               window=[ref.t0, ref.t1], selected='by token, not by order',
               others=[])
    for c in cases:
        if c is ref:
            continue
        same = (c.n == ref.n and abs(c.t0 - ref.t0) < 1e-9)
        rec = dict(arm=c.token, run_dir=c.run_dir, n_stats=c.n,
                   window=[c.t0, c.t1],
                   same_window_as_drawn=bool(same))
        if not same:
            d = {}
            for q in ('u_mean_total', 'u_rms', 'uu', 'uv', 'vv'):
                w = []
                for xd in G['stations']:
                    _, a = ref.profile('truth', xd, q)
                    _, b = c.profile('truth', xd, q)
                    den = max(float(np.nanmax(np.abs(a))), 1e-30)
                    w.append(float(np.nanmax(np.abs(a - b)) / den))
                d[q] = max(w)
            rec['max_rel_diff_vs_drawn'] = d
        out['others'].append(rec)
    return out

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
# SANAA 2026-08-12: what a READER sees for a token goes through the shared
# display map (L009) -- 'LES' renders as 'LES-NM', 'SMAG' as
# 'LES-SMAG, C_s=<the member's own recorded value>'.  Internal tokens are
# unchanged (they key bundles, colours and paths).  C_s reaches the map
# through Case.__init__, which reads it from the SMAG bundle's own run
# meta and registers it (L002) -- never a literal here.
DISP = _AP.display
# stations are ORDERED (x/D increasing), so they get a sequential ramp of
# ONE hue rather than categorical hues -- magnitude, not identity.
STATION_RAMP = ('#9ecae1', '#4292c6', '#08519c')
# secondary encoding so identity is never colour-alone
LS = dict(_AP.LS)
LW = dict(_AP.LW)
# THE canvas number format, from the same shared module (L009).  Sanaa
# 2026-08-12 (round 5): no number a reader sees carries more than two
# decimals.  It is a re-export, not a copy -- `arm_palette` is the only
# module both figure engines import, so a per-engine formatter would be
# the same drift the palette itself was created to stop.
NUM = _AP.num
TEXNUM = _AP.texnum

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

# ---------------------------------------------- the profile window (2026-08-10)
# A profile axis fixed at [-4, 4] is WIDER THAN THE DOMAIN on two of the three
# geometries, and the curve then stops short of the axis for a reason that has
# nothing to do with any population:
#
#   FPC-const        y_c = 12.5501, D = 1.2484  ->  (y-y_c)/D in [-10.05, +10.00]
#   FPCape-const     y_c =  1.4030, D = 2.6471  ->  (y-y_c)/D in [ -0.53,  +8.93]
#   FPSub-sail_3900  y_c = 12.5982, D = 3.9197  ->  (y-y_c)/D in [ -3.21,  +3.17]
#
# The cape is a HEADLAND whose centroid sits 0.53 D above the y = 0 boundary, and
# the submarine's D is 3.92 against L = 25.13, so half the domain is only 3.21 D.
# Measured at the delivered stations, the rows the m_rig profile drops are the
# y-seam sponge band (rows 211-250, both members) and, on the submarine at
# x/D = 1.06 only, the hull (rows 124-132).  NO FLUID ROW IS DISCARDED inside the
# old window on either member: the gap below -0.53 on cape is not masked data,
# it is the edge of the grid.  So the window is the INTERSECTION of the +/-4
# comparison convention with the member's own domain, and the exclusions that do
# fall inside it are SHADED rather than left as an unexplained break.
PROFILE_HALF_WIDTH = 4.0
PROFILE_XLIM = None


def profile_window(yd, half_width=None):
    """The drawn cross-stream window for a profile: the +/-half_width
    comparison convention INTERSECTED with the grid that actually exists.

    THE ONE DEFINITION.  Both figure engines call it -- `configure` below
    for the fr_sets profiles, and `pp_posteriori` for the A/B/C/D battery
    rows that `favorite_plots/posteriori/mean_stats` is drawn from.  Those
    two used to disagree, the battery keeping a hardcoded symmetric
    (-4, 4) while fr_sets had already been narrowed to the member's own
    domain, so the SAME member's profiles read as truncated in one folder
    and complete in the other.  A second copy of this arithmetic is what
    caused that, so there is exactly one.
    """
    hw = PROFILE_HALF_WIDTH if half_width is None else float(half_width)
    yd = np.asarray(yd, float)
    return (max(-hw, float(np.nanmin(yd))), min(hw, float(np.nanmax(yd))))
BODY = None            # chi_obs > 0.5 -- the coarse Brinkman obstacle
SPONGE = None          # chi_sponge > 1e-2 -- the sponge frame
WRAP_ROWS = None       # rows zeroed on field panels, or None
STRIP_ROWS = None      # detached rows above the sponge band, or None
DISPLAY_REC = None     # what display() zeroes, for the provenance record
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

# -------------------------------------- the upstream reflection (2026-08-10)
# FPC-telS-A's panels carry a spurious vorticity swath across the whole
# upstream free stream.  MEASURED (column time-rms of omega* over m_rig, arm
# against the member's own stored fDNS, from the ACCUMULATED *_star maps,
# never one frame):
#
#   ix   (x-xc)/D   x/D from inlet    arm      fDNS     ratio
#   11    -9.19        0.87         0.0771   0.00014    552
#   60    -5.34        4.72         0.0090   0.00018     51
#  106    -1.72        8.34         0.0099   0.00046     21
#  118    -0.77        9.28         0.0073   0.00105      7
#  122    -0.46        9.59         0.553    0.560        1.0   <- real flow
#
# Over the band ix 11-108 the aggregate arm/truth is 60.5; the band averages
# 0.88% and peaks at 5.29% of the wake-core column r.m.s.  It BEGINS at
# ix = 11, the first cell where chi_sponge falls below 1e-2, i.e. it is
# leakage past the INLET absorber -- and this member's sponge is the
# TWO-SIDED one (verified on its own chi_sponge: full-height absorber
# columns 0-10 AND 251-255, identical map to FPC-const's), so a reflection
# surviving it is a SOLVER FINDING, not the expected one-sided-sponge
# artifact.
#
# IT IS LARGELY ARM-SPECIFIC, and that is the part worth reporting.  Same
# band, same measure (aggregate arm/truth):
#
#            telS-A          FPC-const
#   LES-CNN   60.5             10.4
#   LES       12.9             10.7
#   SMAG      10.7              9.1
#
# So telegraph inflow leaves the two coarse arms where the constant-inflow
# member already sits (~10-13) and lifts LES-CNN alone by ~6x.  The earlier
# reading that it was common to all three arms was wrong.
#
# IT IS INSIDE m_rig: 23,912 px = 40.9% of m_rig.  It is OUTSIDE m_train
# (0 px).  So every m_rig metric has been integrating it -- but it moves
# them only in the 4th decimal (short rel-L2 0.394178 -> 0.394003, rho
# 0.922557 -> 0.922618; long rel-L2 1.324476 -> 1.324469), so it is a
# DISPLAY defect and not a metric defect.  Nothing is re-run.
#
# The cut is the m_train column floor, DERIVED from M_TRAIN here rather than
# written as a number: it lands on the same first-kept column as a round
# -1.5 D would, and it makes the drawn column range exactly m_train's.
REFLECT_DISPLAY_MASK = True          # the switch Sanaa asked for
REFLECT_MEMBERS = ('FPC-telS-A',)    # measured to need it; nothing else
REFLECT_COLS = None
REFLECT_REC = None


# ------------------------------ the feature UNDER the body (2026-08-10)
# Sanaa reported "a light reflection UNDER the cylinder, in the LES-CNN
# panel" on FPC-telS-A, distinct from the upstream COLUMN band above.  It
# was located before anything was masked, and the measurement says it is
# NOT the same kind of object, so it is NOT zeroed.  The switch exists so
# the decision is reversible by a flag rather than by an edit.
#
# WHERE.  Two small patches in the drawn 26 T_s frame, on the body's own
# grid column and just downstream of it:
#
#   patch  rows    cols     (x-xc)/D        (y-yc)/D        px
#   A      83-92   127-130  -0.07..+0.17    -3.53..-2.82    40
#   B      89-96   138-141  +0.80..+1.04    -3.05..-2.50    32
#
# i.e. directly beneath the cylinder and ~3 D below its centre, at
# x = 12.55 and 13.67, y = 8.55 and 9.06 in physical units.
#
# HOW BIG.  Peak |omega*| in the drawn 26 T_s frame, patch A / patch B:
#
#   LES-CNN 0.121 / 0.106     LES 0.029 / 0.034
#   SMAG    0.027 / 0.024     fDNS 0.006 / 0.002
#
# 0.121 is 5.0% of the frame's wake-core r.m.s. (2.403 over rows 110-146,
# cols 140-240) and 0.65% of its max |omega*| (18.74).  A single frame is
# a PHASE, though, so the ranking is taken from the 125-frame accumulated
# *_star maps, where it reverses:
#
#   time-r.m.s. |omega*|, arm / fDNS      patch A          patch B
#   LES-CNN                            0.0194 / 0.0024  0.0191 / 0.0018
#   LES                                0.0180 / 0.0024  0.0407 / 0.0018
#   SMAG                               0.0084 / 0.0024  0.0139 / 0.0018
#
# So it is present in ALL THREE coarse arms at the same order and absent
# from the stored fDNS (8-23x smaller).  It is a property of the coarse
# solution, not of the lockstep arm and not of the data.  It READS as
# LES-CNN-only because that panel is otherwise clean: pixels with
# |omega*| > 0.05 below (y-yc)/D = -1.5 at 26 T_s number 130 for LES-CNN
# against 1,402 for LES and 585 for SMAG.
#
# WHAT IT IS NOT.  The LES and SMAG haze filling that same region IS
# grid-scale ringing -- adjacent-cell sign-flip fraction 0.68-0.69 down
# the columns, i.e. a checkerboard.  THE PATCHES ARE NOT: their sign-flip
# fraction is 0.00 in BOTH directions and their mean sign is +1 (A) and
# -1 (B).  They are two smooth, single-signed lobes of opposite sign
# sitting side by side -- a weak vorticity DIPOLE, not a numerical
# oscillation.  It is also not stationary: the patch r.m.s. in the drawn
# frame (0.073) is ~4x its 125-frame accumulated r.m.s. (0.019), so it
# comes and goes rather than sitting where it is.  What generates it is
# NOT established here; the body's own grid column runs through patch A,
# and a faint smooth thread on that column (~0.003 in the arm, 0.001-0.004
# in fDNS ITSELF) runs the whole domain height, so an origin at the
# Brinkman body is plausible and is NOT claimed as measured.
#
# IT IS NOT A BOUNDARY ARTIFACT.  The cape's taper-to-zero mechanism does
# not apply: this member's chi_sponge is the two-sided one (columns 0-10
# and 251-255) plus the top band (rows 244-255), it is <= 2e-5 along the
# bottom rows, and the patches sit at rows 83-96 -- 7 D from the bottom
# edge and further from every absorber.
#
# WHY IT IS NOT ZEROED.  Both patches lie ENTIRELY inside m_rig and
# ENTIRELY inside m_train (40 px and 32 px).  The upstream band was safe
# to blank precisely because it holds 0 m_train px; blanking here would
# hide a measured defect of the arm on the very population every
# model-vs-truth metric of CONVENTIONS 2 is scored on, and would blank it
# on one panel while the same feature stays drawn, larger, in LES and
# SMAG.  Reported instead.
SUBBODY_DISPLAY_MASK = False         # flip to True to zero the two patches
SUBBODY_MEMBERS = ('FPC-telS-A',)
SUBBODY_PATCHES = ((83, 93, 127, 131), (89, 97, 138, 142))   # r0,r1,c0,c1
SUBBODY_REC = None


def _subbody_rec(member, m_train):
    """The under-body patches and the record.  Never zeroed by default."""
    if member not in SUBBODY_MEMBERS:
        return dict(applied=False, why='not measured on this member')
    ps = []
    for r0, r1, c0, c1 in SUBBODY_PATCHES:
        ps.append(dict(rows=[r0, r1 - 1], cols=[c0, c1 - 1],
                       xD=[float(XD[c0]), float(XD[c1 - 1])],
                       yD=[float(YD[r0]), float(YD[r1 - 1])],
                       px=int((r1 - r0) * (c1 - c0)),
                       px_in_m_rig=int(M_RIG[r0:r1, c0:c1].sum()),
                       px_in_m_train=int(m_train[r0:r1, c0:c1].sum())))
    return dict(
        applied=bool(SUBBODY_DISPLAY_MASK), switch='SUBBODY_DISPLAY_MASK',
        kind='display-only patch zero (OFF)', patches=ps,
        what='the faint patches Sanaa saw under the cylinder in the LES-CNN '
             'panel at 26 T_s',
        peak_abs_omega_star_drawn_frame={'LES-CNN': [0.121, 0.106],
                                         'LES': [0.029, 0.034],
                                         'SMAG': [0.027, 0.024],
                                         'fDNS': [0.006, 0.002]},
        accumulated_rms_arm_over_fDNS={'LES-CNN': [8.2, 10.8],
                                       'LES': [7.6, 23.1],
                                       'SMAG': [3.6, 7.9]},
        px_above_0p05_below_yD_minus1p5_at_26Ts={'LES-CNN': 130, 'LES': 1402,
                                                 'SMAG': 585},
        sign_flip_fraction_x_y={'patch_A': [0.0, 0.0], 'patch_B': [0.0, 0.0],
                                'LES_below_body_haze': [0.22, 0.69],
                                'SMAG_below_body_haze': [0.21, 0.68]},
        character='smooth single-signed dipole (+ then -), NOT a grid-scale '
                  'checkerboard; intermittent (frame r.m.s. 0.073 vs '
                  'accumulated 0.019)',
        why_not_masked='entirely inside m_train (40 + 32 px), present in all '
                       'three coarse arms and absent from the stored fDNS; '
                       'zeroing would hide an arm defect on the population '
                       'CONVENTIONS 2 scores the model on',
        touches_metrics=False)


# --------------------------------------------- wall band (Sanaa 2026-08-10)
# COSMETIC CONTAINMENT OF A KNOWN ARM DEFECT.  NOT A FIX.
#
# TREATMENT CHANGED 2026-08-10 (same day, second pass): the band used to be
# PUNCHED TO ZERO inside a full-height panel, which drew a white slab
# between the cape and the frame's bottom edge -- Sanaa: the fields "look
# weird as if they were detached".  The band is now handled by CROPPING
# THE DRAWN y-WINDOW instead (`DRAW_ROWS` below, consumed by
# `field_panel`): the wall band rows at the bottom AND the periodic-image
# strip rows at the top are simply OUTSIDE the drawn window, so no hole is
# punched anywhere and the body meets the panel floor.  Identical crop on
# every leg (fDNS, LES, SMAG, LES-CNN); display-only; every metric still
# reads the raw field over its CONVENTIONS 2 mask, which CONTAINS these
# rows.  The zeroing branch in `display()` is kept for the non-drawn
# consumers (the free-limit measurement), and is a no-op on the canvas
# because the rows it zeroes are never drawn.
#
# WHAT IS WRONG.  The `LES-CNN` token is the `sgs_brink` arm, which injects
# `Pi_jac + commut_brink` and DELIBERATELY WITHHOLDS the BC/sponge
# commutator (nr_perfect_run.py, SGS_MODE == 'sgs_brink').  On FPCape-const
# -- the only member whose Brinkman body is mounted ON the domain edge --
# that withheld boundary term is single-signed and persistent, and over
# 554,634 steps it integrates into a vorticity sheet pinned to the wall
# row.  Measured, accumulated over the full frame set, cols 70-235:
#
#   row 0 mean omega*   LES-CNN +4.48   fDNS +0.58   LES -0.07   SMAG -0.09
#   row 0 r.m.s.        LES-CNN  6.50   fDNS  4.23
#   rows 1-3 ratio to fDNS   1.07-1.20  (i.e. the sheet is rows 0-1 only)
#
# The truth's own wall sheet is PHYSICAL and DECAYS downstream (+2.72 at
# x/D 1-2 to +0.06 by x/D 4); the arm's does not (+6.57 to +3.76 at the
# outflow).  So the band is blanked on EVERY LEG ALIKE -- fDNS included --
# because blanking it in one panel and drawing it in another would make
# the arms differ for a reason that is purely a display choice.
#
# WHAT THIS DOES NOT DO.  It changes NO computed quantity.  The delivered
# cape rho, eps and amplitude are scored on m_rig, which CONTAINS these
# rows, so those numbers still contain the defect (measured: at 11 T_shed
# removing rows 0-1 moves LES-CNN eps 1.447 -> 1.367 and amp 1.222 ->
# 1.127).  Anyone reading a cape metric is reading a number with the
# defect in it.  See the record for the full sensitivity.
#
# THE RULE.  A member has a wall band iff its coarse Brinkman body REACHES
# the domain edge row (`chi_obs[0, :] > 1/2` somewhere).  The band is then
# the rows the scale-8 filter stencil cannot fully form because the edge
# truncates it -- the rows over which the body's own chi has not yet risen
# to WALL_CHI_FULL across its column span.  On cape chi over the body
# columns reads 0.514, 0.881, 0.990, 1.000 at rows 0, 1, 2, 3, so the
# inequality selects rows 0-1 -- which is exactly where the measurement
# puts the excess (row 2 sits at 1.07, the same as every interior row).
# Geometry-derived, so a NEW cape member -- the OOD counterpart now
# integrating -- picks the band up from its own chi map with no edit here.
WALL_DISPLAY_MASK = True         # Sanaa's ruling; flip to False to draw it
WALL_CHI_FULL = 0.95
WALL_ROWS = None
WALL_REC = None
# the drawn y-window of every field panel: (row_lo, row_hi) INCLUSIVE, or
# None for the full frame.  Set in `configure` ONLY on wall-mounted
# members: bottom = first row above the wall band, top = last row below
# the detached periodic-image strip.  One window for all four legs.
DRAW_ROWS = None


def _wall_rows(member, chi, body):
    """The wall band, its defining inequality, and the record."""
    if not bool(body[0, :].any()):
        return None, dict(applied=False, kind='display-only row zero',
                          why='the coarse Brinkman body does not reach the '
                              'domain edge row on this member, so there is '
                              'no wall band',
                          rule=r'chi_obs[0, :] > 1/2 somewhere',
                          touches_metrics=False)
    cols = np.where(body.any(axis=0))[0]
    prof = chi[:, cols].max(axis=1)
    r = 0
    while r < N and prof[r] < WALL_CHI_FULL:
        r += 1
    # r == 0: the obstacle is already fully formed in the edge row, so the
    # filter stencil was never truncated and there is no band to blank.
    # r == N would mean chi never reaches WALL_CHI_FULL anywhere, which is
    # not an obstacle at all -- refuse rather than blank the whole panel.
    assert r < N, ('%s: chi_obs never reaches %g over the body columns; '
                   'this is not a Brinkman obstacle' % (member,
                                                        WALL_CHI_FULL))
    if r == 0:
        return None, dict(applied=False, kind='display-only row zero',
                          why='the obstacle is fully formed in the edge '
                              'row, so the filter stencil is not truncated '
                              'and there is no wall band',
                          rule=r'max_{x in chi_obs > 1/2} chi_obs(0, x) '
                               r'>= %g' % WALL_CHI_FULL,
                          chi_over_body_columns=[float(v) for v in prof[:4]],
                          touches_metrics=False)
    rows = np.arange(r)
    return rows, dict(
        applied=bool(WALL_DISPLAY_MASK), switch='WALL_DISPLAY_MASK',
        kind='display-only y-WINDOW CROP, ALL LEGS ALIKE (fDNS, LES, SMAG, '
             'LES-CNN): the wall band and the periodic-image strip are '
             'outside the drawn window, never punched to zero inside it '
             '(treatment changed 2026-08-10 -- the zero slab read as the '
             'cape being detached from the ground)',
        what='cosmetic containment of a known defect of the sgs_brink arm '
             '(the LES-CNN token) -- NOT a fix',
        rule=(r'rows r with max_{x in chi_obs > 1/2} chi_obs(r, x) < %g, '
              r'on members where chi_obs[0, :] > 1/2 somewhere'
              % WALL_CHI_FULL),
        rows=[int(rows.min()), int(rows.max())],
        n_rows=int(rows.size),
        yD=[float(YD[rows.min()]), float(YD[rows.max()])],
        chi_over_body_columns=[float(v) for v in prof[:4]],
        px_zeroed_in_m_rig=int(M_RIG[rows, :].sum()),
        px_in_m_rig_fraction=float(M_RIG[rows, :].sum() / M_RIG.sum()),
        px_zeroed_in_m_train=(None if M_TRAIN is None
                              else int(M_TRAIN[rows, :].sum())),
        applies_to='FIELD PLOTS ONLY (fr_core.field_panel, i.e. the '
                   'fields_*Tshed rows and the fieldplots tree). No other '
                   'figure family, no profile, no spectrum.',
        defect=dict(
            arm='sgs_brink, delivered as the LES-CNN token; it CONTAINS NO '
                'NETWORK -- it is an analytic ablation arm with an '
                'incomplete injection',
            injects='Pi_jac + commut_brink',
            withheld='the BC/sponge commutator, DELIBERATELY, per its own '
                     'code comment in nr_perfect_run.py: "the BC/sponge '
                     'commutator is deliberately WITHHELD (this arm exists '
                     'to decide which of the two makes the slab)". The '
                     'mean-advection and jacobian-order terms cancel (both '
                     '14.208), so the net omission is that one term.',
            how_it_becomes_a_sheet='|commut_bc| ~ 0.27 against '
                                   '|p_nonjac_open| ~ 960 -- 0.03% of the '
                                   'norm -- but it is single-signed and '
                                   'BOUNDARY-SUPPORTED, so over 554,634 '
                                   'steps it integrates into a wall sheet: '
                                   'accumulated mean omega* at row 0 is '
                                   '+4.48 in the arm against +0.58 in fDNS '
                                   '(LES -0.07, SMAG -0.09), and unlike the '
                                   'truth wall sheet it does not decay '
                                   'downstream',
            reference_arm='NR_COMMUT_11P injects the FULL commutator on the '
                          'same rig and reproduces the wall row EXACTLY: '
                          'arm - truth = 0.000 at every one of 277,317 '
                          'probe samples over the full 69.3 time units, at '
                          'x/D = 1, 3 and 5',
            error_is_stationary='the sgs_brink wall-probe bias establishes '
                                'within the first T_shed and then holds -- '
                                '+1.78 in window 0, then +2.4..+4.2 flat '
                                'across 11 windows, against -0.02..-0.10 at '
                                'the interior probes. A saturating boundary '
                                'offset, not a growing split residual.',
            ood_counterpart='FPCape-const_short (mseas 1851165, '
                            'NR_SGSBRINK_33P) runs the SAME arm and will '
                            'carry the same sheet; the band is derived from '
                            "that member's own chi map, so it is blanked "
                            'automatically with no edit here'),
        still_in_the_scored_population=dict(
            wall_band_px=int(M_RIG[rows, :].sum()),
            wrap_strip_px=(0 if STRIP_ROWS is None
                           else int(M_RIG[STRIP_ROWS, :].sum())),
            fraction_of_m_rig=float(
                (M_RIG[rows, :].sum()
                 + (0 if STRIP_ROWS is None
                    else M_RIG[STRIP_ROWS, :].sum())) / M_RIG.sum()),
            what='the wall band and its periodic image beneath the wall '
                 '(the wrap strip) are 3.17% of m_rig and REMAIN INSIDE the '
                 'population every cape metric is scored on. The delivered '
                 'cape rho, eps and amplitude therefore CONTAIN the defect '
                 'and stand as delivered -- Sanaa 2026-08-10.',
            recorded_fact='LES-CNN amplitude at 11 T_shed, shells 1-32: '
                          '1.222 on m_rig as delivered, 1.114 with the two '
                          'bands removed. Recorded here as a fact, NOT '
                          'applied as a correction to any figure or number.'),
        touches_metrics=False,
        note='COSMETIC CONTAINMENT OF A KNOWN ARM DEFECT, NOT A FIX. '
             'Display only, field plots only, and applied to fDNS, LES, '
             'SMAG and LES-CNN alike so no arm is made to differ by a '
             'masking choice. Every metric reads the RAW field over its '
             'CONVENTIONS 2 mask, which includes these rows.')


def _reflection_cols(member, m_train):
    """Columns zeroed on FPC-telS-A's field panels, and the record."""
    if member not in REFLECT_MEMBERS:
        return None, dict(applied=False,
                          why='no upstream reflection measured on this member')
    cols = np.where(m_train.any(axis=0))[0]
    cut = int(cols.min())                       # first column m_train keeps
    ix = np.arange(cut)
    return ix, dict(
        applied=True, kind='display-only column zero', switch='REFLECT_DISPLAY_MASK',
        cols=[0, cut - 1], n_cols=cut,
        xD=[float(XD[0]), float(XD[cut - 1])],
        x_physical=[float(XD[0] * G['D'] + G['xc']),
                    float(XD[cut - 1] * G['D'] + G['xc'])],
        x_over_D_from_inlet=[0.0, float((XD[cut - 1] * G['D'] + G['xc'])
                                        / G['D'])],
        first_kept_col=cut, first_kept_xD=float(XD[cut]),
        px_zeroed_in_m_rig=int((M_RIG[:, ix]).sum()),
        px_zeroed_in_m_train=int((m_train[:, ix]).sum()),
        touches_metrics=False,
        note='display only; every metric in fr_sets reads the RAW field over '
             'its CONVENTIONS 2 mask, never this array')


def _strip_rows(m_rig):
    """Valid rows sitting ABOVE the topmost fully-invalid band, or None.

    Same geometry as `_wrap_strip` but with NO gate: Sanaa ruled these
    zeroed on every member that has them, so the excess measurement is
    reported rather than used to decide."""
    nval = m_rig.sum(axis=1)
    dead = np.where(nval == 0)[0]
    if dead.size == 0 or dead.max() == N - 1:
        return None
    return np.arange(dead.max() + 1, N)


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
    global WRAP_ROWS, WRAP_REC, PROFILE_XLIM, REFLECT_COLS, REFLECT_REC
    global STRIP_ROWS, DISPLAY_REC, SUBBODY_REC, WALL_ROWS, WALL_REC
    global DRAW_ROWS
    G = dict(GEOM[member])
    MEMBER = member
    assert abs(G['D'] - D_EXPECTED[member]) < 1e-3, (
        '%s: D %.6f against the registry %.6f -- the manifest must never be '
        'the source of D' % (member, G['D'], D_EXPECTED[member]))
    dx = L / N
    mp = np.load(os.path.join(PULL, 'mask_populations_%s.npz' % member),
                 allow_pickle=True)
    M_RIG = np.asarray(mp['m_rig'], bool)
    # m_train comes from the REGISTERED producer (pull_fdns_masks), which
    # documents an ABSENT case: when the family checkpoint is unreachable
    # it writes the file WITHOUT the key and records why in `info`, rather
    # than serving a fabricated population under the real name (L010).
    # Honour that case here: M_TRAIN = None, the producer's reason travels
    # into the provenance record, and every m_train-population figure is
    # WITHHELD with the gap recorded (fr_sets.transfer) -- never drawn on
    # a substitute population.  First occurrence: FPCape-const_short,
    # 2026-08-11 -- nr_cape_v4 lives on ORCD only and the ORCD control
    # socket was down on delivery day.
    if 'm_train' in mp.files:
        M_TRAIN = np.asarray(mp['m_train'], bool)
        assert not (M_TRAIN & ~M_RIG).any(), \
            'm_train must be a subset of m_rig'
    else:
        M_TRAIN = None
        why = ''
        if 'info' in mp.files:
            try:
                why = json.loads(str(mp['info'])).get('m_train_why_absent',
                                                      '')
            except Exception:
                why = ''
        G['m_train_absent'] = why or ('the mask producer wrote no m_train '
                                      'key (checkpoint unreachable)')
    ch = np.load(os.path.join(PULL, 'chi_obs_coarse.npz'))
    CHI = np.asarray(ch['%s_chi_obs' % member], float)
    # the body outline is traced from chi_obs, never from an assumed shape;
    # this is the assertion that it exists at all
    assert (CHI > 0.5).sum() > 0, '%s: no obstacle in chi_obs' % member
    BODY = CHI > 0.5
    CHI_SP = np.asarray(ch['%s_chi_sponge' % member], float)
    SPONGE = CHI_SP > 1e-2
    # xc/yc: registered members carry the measured values; a NEW-geometry
    # member registers None and gets them DERIVED here from its own chi by
    # the rig formula (mask centroid at i*dx cell coordinates -- verified
    # to reproduce all three registered members' xc/yc to every printed
    # digit).  D is likewise re-derived and asserted against the registry,
    # so a wrong chi map cannot serve a silently wrong geometry.
    ys, xs = np.nonzero(BODY)
    xc_meas, yc_meas = float(xs.mean()) * dx, float(ys.mean()) * dx
    d_meas = 2.0 * np.sqrt(BODY.sum() * dx * dx / np.pi)
    assert abs(d_meas - G['D']) < 1e-3, (
        '%s: D from the chi map %.6f against the registry %.6f'
        % (member, d_meas, G['D']))
    if G['xc'] is None or G['yc'] is None:
        G['xc'], G['yc'] = xc_meas, yc_meas
        G['xc_yc_provenance'] = 'derived from chi_obs at configure (rig ' \
                                'mask-centroid formula)'
    else:
        assert (abs(xc_meas - G['xc']) < 1e-3
                and abs(yc_meas - G['yc']) < 1e-3), (
            '%s: chi centroid (%.6f, %.6f) against the registry (%.6f, '
            '%.6f)' % (member, xc_meas, yc_meas, G['xc'], G['yc']))
    XD = (np.arange(N) * dx - G['xc']) / G['D']
    YD = (np.arange(N) * dx - G['yc']) / G['D']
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
    # the detached strip is zeroed on EVERY member that has one (Sanaa
    # 2026-08-10), not only where the excess measurement exceeded its gate
    STRIP_ROWS = _strip_rows(M_RIG)
    REFLECT_COLS, REFLECT_REC = _reflection_cols(member, M_TRAIN)
    SUBBODY_REC = _subbody_rec(member, M_TRAIN)
    WALL_ROWS, WALL_REC = _wall_rows(member, CHI, BODY)
    # the drawn y-window (wall-mounted members only).  Bottom: the first
    # row above the wall band.  Top: the last row below the detached
    # periodic-image strip -- the strip is the OTHER side of the same
    # periodic seam the wall band sits on, so the two are one cut.  The
    # sponge band itself stays drawn (as zero), exactly as before.
    if WALL_DISPLAY_MASK and WALL_ROWS is not None:
        r_lo = int(WALL_ROWS.max()) + 1
        r_hi = int(STRIP_ROWS.min()) - 1 if STRIP_ROWS is not None else N - 1
        DRAW_ROWS = (r_lo, r_hi)
        WALL_REC['drawn_row_window'] = [r_lo, r_hi]
        WALL_REC['drawn_yD'] = [float(YD[r_lo]), float(YD[r_hi])]
        WALL_REC['rows_not_drawn'] = dict(
            bottom=[0, r_lo - 1],
            top=(None if STRIP_ROWS is None
                 else [int(STRIP_ROWS.min()), N - 1]))
    else:
        DRAW_ROWS = None
    DISPLAY_REC = dict(
        zeroed=[
            dict(what='the wall band under a wall-mounted body (since '
                      '2026-08-10 handled as a drawn y-window crop, not a '
                      'zero slab -- see the record)',
                 rule=WALL_REC.get('rule'),
                 rows=WALL_REC.get('rows'),
                 px=int(WALL_REC.get('px_zeroed_in_m_rig', 0)),
                 record=WALL_REC),
            dict(what='body', rule=r'chi_obs > 1/2', px=int(BODY.sum())),
            dict(what='sponge', rule=r'chi_sponge > 10^-2',
                 px=int(SPONGE.sum())),
            dict(what='detached strip above the sponge band',
                 rule='valid rows above the topmost fully-invalid band',
                 rows=(None if STRIP_ROWS is None
                       else [int(STRIP_ROWS.min()), int(STRIP_ROWS.max())]),
                 px=(0 if STRIP_ROWS is None
                     else int(M_RIG[STRIP_ROWS, :].sum())),
                 measurement=WRAP_REC),
            dict(what='upstream reflection band', rule='columns < m_train '
                 'column floor', record=REFLECT_REC),
        ],
        not_zeroed=[
            dict(what='the patches under the cylinder', record=SUBBODY_REC),
        ],
        applies_to='every field panel, ARMS AND TRUTH ALIKE',
        touches_metrics=False,
        note='display only; every metric reads the RAW field over its '
             'CONVENTIONS 2 mask (m_rig / m_train), never this array')
    # the profile window: never wider than the grid actually is (see the
    # PROFILE_XLIM note above).  On FPC this is exactly (-4, 4), so that
    # member's delivered profiles are unchanged by construction.
    PROFILE_XLIM = profile_window(YD)
    # vlims: a member registered with None gets the CONVENTIONS 3a ~1%
    # pick MEASURED on its own stored fDNS over m_rig, at configure time.
    # 3a forbids inheriting another member's limit; this is the section's
    # own criterion applied automatically, so a new member needs no hand
    # measurement before its delivery runs.  Ruled members are untouched.
    if G['vlim_short'] is None or G['vlim_long'] is None:
        G.update(_vlim_3a_measure())
    return G


def _vlim_3a_measure():
    """The 3a ~1% vlim pick for the configured member, from its LES
    bundle's stored fDNS panels.  Returns the vlim_* entries plus the full
    measured ladder for the provenance record."""
    p = os.path.join(PULL, G['prefix'] + ARM_STEM['LES'] + '.npz')
    assert os.path.exists(p), (
        '%s: no ruled vlim and no LES bundle at %s to measure the '
        'CONVENTIONS 3a pick on -- pull the member first' % (MEMBER, p))
    z = np.load(p, allow_pickle=True)
    out = {'vlim_3a_ladder': {}}
    for h, slot in (('short', 'vlim_short'), ('long', 'vlim_long')):
        U = (float(z['%s_U' % h]) if ('%s_U' % h) in z.files
             else float(np.mean(np.asarray(z['U_series'], float))))
        w = np.asarray(z['%s_truth' % h], float) * (G['D'] / U)
        pop = np.abs(w[M_RIG])
        pop = pop[np.isfinite(pop)]
        sats = {'%g' % v: float((pop > v).mean() * 100.0)
                for v in VLIM_LADDER}
        pick = min(VLIM_LADDER, key=lambda v: abs(sats['%g' % v] - 1.0))
        # the pick, plus the +/-3 cross-geometry anchor the cape/sub sets
        # carry (see the FIELD COLOUR RANGES note above)
        out[slot] = tuple(sorted({float(pick), 3.0}))
        out['vlim_3a_ladder'][h] = dict(
            saturation_percent=sats, pick=float(pick),
            criterion='~1%% of |omega*| saturating on the member\'s own '
                      'stored fDNS over m_rig (CONVENTIONS 3a)')
    out['vlim_pick'] = ('%g' % out['vlim_3a_ladder']['long']['pick'],
                        '%g' % out['vlim_3a_ladder']['short']['pick'])
    return out


# ------------------------------------------------- shaded regions (Sanaa b)
# CONVENTIONS 1b permits mathematical symbols on a canvas and bans prose, so
# a shaded region is identified by its DEFINING INEQUALITY in the legend.
# Every span in this deliverable goes through one of these helpers, so a
# shaded area without a legend entry is now impossible by construction
# rather than by review.
# ONE string for the wake-core set (Sanaa round 5).  It lives in pp_style
# beside the shade colours the battery uses for the same region; this is a
# re-export so the two engines cannot drift (L009).  It also picks up the
# D -> D_chi correction: the axis divides by the area-equivalent diameter.
import pp_style as _PS                                       # noqa: E402
# SANAA 2026-08-12 -- THE FIELD/ERROR COLOUR SPLIT, re-exported from pp_style
# so the two figure engines cannot drift (L009).  CMAP_FIELD = 257-level bwr
# for signed FLOW FIELDS (vorticity, velocity, Pi); CMAP_ERROR = 257-level
# seismic for maps whose VALUE IS AN ERROR.  Measured reason (L014): seismic
# is not mirror-symmetric at saturation -- deep blue (0,0,76) against deep
# red (128,0,0), a 52/255 gap, so a negative vortex reads darker than its
# positive twin; bwr is exactly mirrored, (0,0,255)/(255,0,0).  257 levels
# (not 256) is what puts value 0 on an EXACT-white centre bin.  pp_style
# asserts both properties at import, so this import is also the check.
CMAP_FIELD = _PS.CMAP_FIELD
CMAP_ERROR = _PS.CMAP_ERROR
WAKE_CORE_LAB = _PS.CORE_LAB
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


def profile_provenance():
    """The population record EVERY by-station profile is drawn on.

    CONVENTIONS 1b moved the population off the canvas, so it has to be
    here or it is nowhere.  This is also the standing answer to the
    2026-08-10 question "why does the cape profile stop at -0.5 and the
    submarine one near 0": for each drawn station it reports the LOWEST
    AND HIGHEST FLUID ROW measured from the member's own chi maps, the
    window actually drawn, and every excluded run inside that window with
    its cause.  A curve that ends where `fluid_yD_lo` says the fluid ends
    is the grid boundary; a curve that ends above it would be a mask
    artifact.  The two are then distinguishable from the record alone,
    without re-reading a picture.

    Population is `m_rig` = (chi_obs <= 1/2) & (chi_sponge <= 1e-2), the
    CONVENTIONS 2 row-2 population for arm-state-vs-truth-state.  It is
    asserted equal to that expression in `configure`."""
    _req()
    dyd = float(YD[1] - YD[0])
    out = dict(
        population='m_rig',
        population_px=int(M_RIG.sum()),
        population_def=r'chi_obs <= 1/2 and chi_sponge <= 1e-2',
        quantities=['u_mean_total', 'u_rms', 'uu', 'uv', 'vv', 'u_mean_rot'],
        # the domain, in the profile's own coordinate
        domain_yD=[float(YD[0]), float(YD[-1])],
        half_width_requested=PROFILE_HALF_WIDTH,
        window_drawn_yD=[float(PROFILE_XLIM[0]), float(PROFILE_XLIM[1])],
        window_is_domain_limited=bool(
            PROFILE_XLIM[0] > -PROFILE_HALF_WIDTH + 1e-9
            or PROFILE_XLIM[1] < PROFILE_HALF_WIDTH - 1e-9),
        body_rows_yD=None, body_cols_xD=None, stations={})
    br = np.where(BODY.any(axis=1))[0]
    bc = np.where(BODY.any(axis=0))[0]
    if br.size:
        out['body_rows_yD'] = [float(YD[br.min()]), float(YD[br.max()])]
    if bc.size:
        out['body_cols_xD'] = [float(XD[bc.min()]), float(XD[bc.max()])]
    for xd in G['stations']:
        ix = int(np.argmin(np.abs(XD - xd)))
        col = M_RIG[:, ix]
        vr = np.where(col)[0]
        st = dict(col=ix, xD_actual=float(XD[ix]),
                  fluid_px=int(col.sum()),
                  fluid_yD_lo=float(YD[vr.min()]) if vr.size else None,
                  fluid_yD_hi=float(YD[vr.max()]) if vr.size else None,
                  # does the body reach the bottom boundary in this column?
                  solid_to_low_edge=bool(BODY[0, ix]),
                  open_flow_below_body=None, exclusions=[])
        # every excluded run in the column, named, with its extent
        for flag, what in ((BODY[:, ix], 'body'), (SPONGE[:, ix], 'sponge')):
            for a, b in _runs(flag):
                lo, hi = YD[a] - 0.5 * dyd, YD[b] + 0.5 * dyd
                st['exclusions'].append(dict(
                    kind=what, rows=[int(a), int(b)],
                    yD=[float(lo), float(hi)],
                    inside_window=bool(hi >= PROFILE_XLIM[0]
                                       and lo <= PROFILE_XLIM[1])))
        # THE fact that separates "solid all the way down" from "fluid
        # being discarded": is there any fluid below the lowest body run?
        bruns = _runs(BODY[:, ix])
        if bruns:
            st['open_flow_below_body'] = bool(col[:bruns[0][0]].any())
            st['fluid_px_below_body'] = int(col[:bruns[0][0]].sum())
        out['stations']['%.2f' % xd] = st
    return out


def shade_column_exclusions(ax, ix, label=True, xlim='profile'):
    """Mark, on a (y-y_c)/D axis, the segments of column `ix` that are the
    coarse Brinkman body and the sponge.

    This is what the FULL-FRAME profile variant needs (Sanaa 2026-08-07a):
    the curve is drawn everywhere, and the two segments where it is not
    flow are named rather than deleted.  A gap in the m_rig version and a
    marked band here are the SAME pixels -- that identity is asserted in
    `configure`."""
    # the default window is THE one profile window (PROFILE_XLIM), never a
    # hardcoded symmetric (-4, 4): on cape/submarine the domain is narrower
    # than +/-4 and a symmetric default would re-admit the assumption
    # profile_window exists to remove.  Callers may still pass an explicit
    # window (or None for no clipping).
    if isinstance(xlim, str):
        xlim = PROFILE_XLIM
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
    OBSTACLE and nothing else, by setting the field to 0 there; on the
    0-centred `CMAP_FIELD` that is the neutral colour -- exact white, since
    the LUT has 257 levels -- so the body reads blank and its traced outline
    sits on a seamless background.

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

    FPC-telS-A additionally has its UPSTREAM REFLECTION BAND zeroed; see
    `_reflection_cols`.  Same rule as the body and the wrap strip: DISPLAY
    ONLY, zero rather than NaN, and no metric anywhere reads this array.
    """
    _req()
    out = np.array(arr, dtype=float, copy=True)
    # ---- Sanaa's ruling, 2026-08-10 --------------------------------------
    # The BODY is zeroed on EVERY field, truth included.  Filtering across a
    # Brinkman obstacle smears wake vorticity into the solid -- the stored
    # fDNS is 1.07-3.73x MORE vortical inside chi_obs>0.5 than outside, and
    # the perfect-closure arm reproduces that faithfully -- so this is real,
    # explained, and still not to be drawn.  Applying it to all legs alike
    # is the point: a treatment applied to arms but not to truth would
    # advantage or penalise an arm by the display rule alone.
    out[BODY] = 0.0
    # The SPONGE frame likewise: it is absorption, not flow.
    out[SPONGE] = 0.0
    # ...and the DETACHED STRIP above the interior sponge band.  On cape and
    # the submarine the band spans rows 211-250 and stops there, leaving
    # rows 251-255 undamped and cut off from the flow -- the fragment that
    # reads as a floating ribbon over the sponge gap.  Zeroed unconditionally
    # now; the excess MEASUREMENT that used to gate it is kept in the record
    # rather than used as a switch.
    if STRIP_ROWS is not None:
        out[STRIP_ROWS, :] = 0.0
    # ...and the WALL BAND, on every leg alike -- see the `_wall_rows`
    # block.  Cosmetic containment of the sgs_brink arm's withheld
    # BC/sponge commutator; it changes no computed quantity, and the
    # metrics are still scored on a population that contains it.
    # SINCE 2026-08-10 these rows (and the strip above) are ALSO outside
    # the drawn y-window on wall-mounted members (`DRAW_ROWS`, applied in
    # `field_panel`), so this zero never reaches a canvas there; it is
    # kept for the non-panel consumers of display() (the free-limit
    # measurement), which must keep ignoring the same rows.
    if WALL_DISPLAY_MASK and WALL_ROWS is not None:
        out[WALL_ROWS, :] = 0.0
    if REFLECT_DISPLAY_MASK and REFLECT_COLS is not None:
        out[:, REFLECT_COLS] = 0.0
    # The under-body patches are DELIBERATELY LEFT DRAWN -- see the
    # `_subbody_rec` block for the measurement and the reason.  The branch
    # exists so the ruling is a flag, not an edit.
    if SUBBODY_DISPLAY_MASK and MEMBER in SUBBODY_MEMBERS:
        for r0, r1, c0, c1 in SUBBODY_PATCHES:
            out[r0:r1, c0:c1] = 0.0
    return out


def _req():
    if MEMBER is None:
        raise RuntimeError('fr_core.configure(<member>) first')


# ------------- Re(t) FIELD TITLE (Sanaa 2026-08-12, round 5: SYMBOLIC) ----
# EVERY delivered field figure carries a latexified two-line title:
#   line 1  Re(t) = U(t) ell / nu, ell = <this geometry's own symbol>
#   line 2  the member's own U(t) law and viscosity, IN SYMBOLS
#
# ROUND 5 IS THE NOTATION ROUND.  Round 4 printed COMPUTED NUMBERS here --
# Re ~ 3,910; U(t) = 2.00; h = 1.26; nu = 6.44e-4.  Sanaa's ruling:
#
#     "NO decimal numbers in plot titles/annotations -- variable names
#      only, consistent with the paper.  Numeric values live only in the
#      paper's tables.  EVERY symbol printed on a canvas must exist in
#      main.tex with the same meaning."
#
# So the title is now PURELY SYMBOLIC and every token below is a
# \newcommand in paper/sgs_ieee/main.tex with the identical meaning:
#
#   ell      the generic Reynolds reference length (main.tex \ellref)
#   D        circular-island DIAMETER / square-prism SIDE  (\Dcyl)
#   h_c      cape protrusion HEIGHT above the coastal wall (\Hcape)
#   L        submarine hull LENGTH                         (\Lhull)
#   Ubar     reference inlet speed                         (\Ubar)
#   a_U      inlet modulation amplitude                    (\amod)
#   nu_0     the ensemble viscosity, every member but one  (\nuz)
#   nu_1     the reduced Reynolds-OOD viscosity            (\nuo)
#   T_w      spin-up interval before the modulation starts (\Tw)
#   T_sw     frequency-sweep duration of the chirp         (\Tsw)
#   P_1      base sinusoid period                          (main.tex)
#   tau_dwell  telegraph mean dwell time                   (main.tex)
#
# SANAA'S SYMBOL RULE (2026-08-12, binding): a symbol names WHAT THE LENGTH
# IS.  A diameter is D, a length is L, a height is h.  The submarine is
# quoted on its HULL LENGTH -- the standard convention for hulls -- so its
# symbol is L and never D; the cape is quoted on its protrusion height, so
# h_c.  No symbol denotes two different lengths anywhere: the coarse
# area-equivalent diameter that scales the axes stays D_chi (subscripted),
# and the domain side is L_Omega in the paper.
#
# THE NUMBERS DO NOT DISAPPEAR, THEY MOVE.  Every value that used to be on
# the canvas is in main.tex tab:dimensions / tab:modulation, and the
# per-member measurements stay HERE, machine-readable, because they are the
# provenance of the Reynolds numbers that table quotes.  They are asserted
# against the run, not re-derived (L002):
#   * nu: the charter value for every member except where the RUN scaled it
#     (NU_RUN); FPSub-sail_6000's own DNS_FR_params.yaml is the authority --
#     it held U = Ubar and reached its Re by lowering nu to 4.1887e-4.
#   * U(t) laws read from training/modulation.py: const U = Ubar;
#     FPSq-chirp swept sine with phase 2 pi f0 tau (1 + tau/T_sw),
#     tau = t - T_w, T_sw = 90, f0 = 1/P_1, sweeping f0 -> 3 f0 (so the end
#     period is P_1/3, matching main.tex's sine(P1->P2), P2 = P1/3);
#     FPC-telS-A telegraph between (1 -/+ a_U) Ubar with Exp dwell.
#     U-ranges VERIFIED against each bundle's own stored U_series
#     (sq05_coarse min 1.128380 max 2.871789; telS_05_coarse min 1.128205
#     max 2.871795).
NU_TITLE = 6.4443e-4
# Members whose RUN scaled nu off the charter value; the member's own
# DNS_FR_params.yaml is the authority (read on mseas, 2026-08-12).
# Everyone absent here ran the shared NU_TITLE.
NU_RUN = {'FPSub-sail_6000': 4.1887e-4}
# THE REYNOLDS REFERENCE LENGTH PER MEMBER, with the SYMBOL that names it.
# (symbol, value).  Round 4 quoted the frontal height for every member;
# Sanaa's round-5 ruling replaces that with each geometry's conventional
# scale, so the submarine members move from the 1.77 sail height to the
# 10.60 hull length and their quoted Re moves with it (5,500 -> 32,900 and
# 8,450 -> 50,600).  tab:dimensions already carried those values.
ELL_REF = {
    'FPC-const':          (r'D',     1.26),   # circular island: diameter
    'FPC-telS-A':         (r'D',     1.26),   # same body, telegraph inlet
    'FPSq-chirp':         (r'D',     1.26),   # square prism: side
    'FPCape-const':       (r'h_c',   4.03),   # cape: height above the wall
    'FPCape-const_short': (r'h_c',   2.75),
    'FPSub-sail_3900':    (r'L',    10.60),   # submarine: hull length
    'FPSub-sail_6000':    (r'L',    10.60),
}
U_LAW = {
    'FPC-const': ('const', 2.00),
    'FPCape-const': ('const', 2.00),
    'FPSub-sail_3900': ('const', 2.00),
    'FPCape-const_short': ('const', 2.00),
    'FPSub-sail_6000': ('const', 2.00),
    'FPSq-chirp': ('sweep', (1.1282, 2.8718)),
    'FPC-telS-A': ('telegraph', (1.1282, 2.8718)),
}


def _nu():
    """The viscosity the configured member's run ACTUALLY used."""
    return NU_RUN.get(MEMBER, NU_TITLE)


def _nu_sym():
    """The SYMBOL for this member's viscosity -- nu_1 iff its run scaled nu.

    Keyed on NU_RUN, i.e. on the same table the numeric value comes from,
    so the symbol and the number can never disagree.
    """
    return r'\nu_1' if MEMBER in NU_RUN else r'\nu_0'


def re_value():
    """U ell / nu at U = Ubar, for the RECORD -- never for a canvas.

    Kept because it is the provenance of the Reynolds number
    tab:dimensions quotes for this member, and the driver writes it into
    rec_*.json.  Rounded to the nearest hundred, matching the table.
    """
    _req()
    u = U_LAW[MEMBER][1]
    u = u if isinstance(u, float) else 2.00
    return int(round(u * ELL_REF[MEMBER][1] / _nu() / 100.0) * 100)


def re_title():
    """The two-line SYMBOLIC field title for the configured member.

    Carries no numeral of any kind: every quantity is the symbol main.tex
    defines for it.  A reader who wants the value reads tab:dimensions.
    """
    _req()
    ell = ELL_REF[MEMBER][0]
    nu = _nu_sym()
    kind, _ = U_LAW[MEMBER]
    l1 = (r'$\mathrm{Re}(t)=U(t)\,\ell/\nu,\;\;\;\; \ell=%s,\;\;\;\; \nu=%s$'
          % (ell, nu))
    if kind == 'const':
        l2 = r'$U(t)=\bar{U}$'
    elif kind == 'sweep':
        # the phase is the charter's, written with the paper's symbols:
        # main.tex eq:chirp, f_0 = 1/P_1, tau = t - T_w, sweep to 3 f_0
        l2 = (r'$U(t)=\bar{U}\left[1+a_U\sin\left(2\pi f_0\,\tau'
              r'\left(1+\tau/T_{\mathrm{sw}}\right)\right)\right],\;\;\;\;'
              r'\tau=t-T_{\mathrm{w}},\;\;\;\; f_0=1/P_1$')
    elif kind == 'telegraph':
        l2 = (r'$U(t)\in\{(1-a_U)\bar{U},\,(1+a_U)\bar{U}\},\;\;\;\;'
              r'\Delta t_{\mathrm{dwell}}\sim'
              r'\mathrm{Exp}(\tau_{\mathrm{dwell}})$')
    else:
        raise KeyError(kind)
    return l1 + '\n' + l2


def legend_handles(tokens):
    """Line2D handles for a horizontal figure legend UNDER the axes.

    Sanaa 2026-08-12 (round 4): in-axes curve labels hide curves on the
    delivered mean plots, so every fr_sets curve figure carries ONE
    horizontal legend below the axes and NO per-axes legend."""
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=COL[t], ls=LS[t], lw=LW[t], label=DISP(t))
            for t in tokens]


def tshed(t):
    return (float(t) - G['t_start']) / G['T_shed']


def itshed(t):
    """The integer T_s label a canvas is allowed to carry."""
    return int(round(tshed(t)))


def bundle(token):
    return os.path.join(PULL, G['prefix'] + ARM_STEM[token] + '.npz')


def _product_sha(z):
    """The stored-product content hash a bundle read, wherever it kept it.

    Older bundles (FPC-const's two mseas reference arms) record it only
    inside `meta_json` rather than as a top-level key.  It is the same
    number and it is the thing that actually identifies the truth record,
    so it is read from both places rather than reported missing."""
    if 'product_sha256' in z.files:
        return str(z['product_sha256'])
    if 'meta_json' in z.files:
        try:
            return json.loads(str(z['meta_json'])).get('product_sha256')
        except Exception:
            return None
    return None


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
        # L025 defense-in-depth: the pulls already gate on the explicit
        # end-of-run stamp (arm_inventory.require_complete), and a bundle
        # whose own meta carries complete=false must never be drawn --
        # its statistics window is a moving target.  Bundles whose meta
        # predates the stamp carry no key and pass (their rigs wrote
        # products only post-loop).
        try:
            _mj = (json.loads(str(self.z['meta_json']))
                   if 'meta_json' in self.z.files else {})
        except Exception:
            _mj = {}
        assert _mj.get('complete', True), (
            '%s: bundle was reduced from a MID-FLIGHT arm (meta '
            'complete=false, step %s, t=%s). Re-pull after the run '
            'finishes.' % (self.tag, _mj.get('steps_done'),
                           _mj.get('t_reached')))
        # The truth leg must be the STORED product on every arm here.
        #
        # 2026-08-10: this used to DEFAULT a missing `truth_leg` to 'fDNS'
        # and then assert that default equals 'fDNS' -- i.e. it verified
        # nothing on exactly the bundles that carry no provenance, which
        # are the ones that need verifying.  A guard that supplies the
        # value it is meant to check is not a guard.  Missing now FAILS.
        # Verified two ways, and it must be verified SOME way -- never
        # defaulted.  The old code defaulted a missing `truth_leg` to
        # 'fDNS' and then asserted the default, i.e. it checked nothing on
        # exactly the bundles carrying no label.
        #
        # The LABEL is the weaker check; the CONTENT HASH is the stronger
        # one.  FPC-const's mseas bundles are an older vintage that carries
        # no `truth_leg` anywhere -- but they DO carry `product` and
        # `product_sha256` in `meta_json`, and those hashes are what
        # actually establish that the truth record is the stored product.
        # So a missing label is tolerated ONLY when the hash is present;
        # a bundle with neither is refused.
        self.product_sha = _product_sha(self.z)
        leg = (str(self.z['truth_leg']) if 'truth_leg' in self.z.files
               else None)
        if leg is None and not self.product_sha:
            raise AssertionError(
                '%s: bundle carries neither a truth_leg label nor a '
                'product_sha256, so its truth record cannot be verified as '
                'the stored fDNS product at all. Re-pull before drawing it.'
                % self.tag)
        assert leg in (None, 'fDNS'), (
            '%s: truth leg is %r, not the stored fDNS product' % (self.tag,
                                                                  leg))
        self.truth_leg_labelled = leg is not None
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
        # SMAG display label carries the run's OWN C_s (Sanaa 2026-08-12).
        # Read from the bundle's recorded meta -- the value the run
        # actually used -- and registered with the shared display map,
        # which refuses a second, different value (L002).  A SMAG bundle
        # whose meta carries no smagorinsky block cannot be labelled and
        # is refused rather than labelled bare.
        if token == 'SMAG':
            sm = (json.loads(str(self.z['meta_json']))
                  .get('smagorinsky') or {})
            assert 'C_s' in sm, (
                '%s: SMAG bundle meta carries no smagorinsky.C_s -- the '
                'label "LES-SMAG, C_s=..." must state the value the run '
                'used, never a guess' % self.tag)
            _AP.set_smag_cs(sm['C_s'], source=self.run_dir)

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

    CMAP_FIELD (257-level bwr -- a flow field, not an error map), centred
    at 0, origin lower, the coarse Brinkman obstacle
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
    # DRAW_ROWS: on a wall-mounted member the panel draws only the y-window
    # between the wall band and the periodic-image strip -- the periodic
    # seam is CUT AT THE FRAME EDGE, not punched to zero inside the canvas
    # (Sanaa 2026-08-10: the zero slab made the cape read as detached).
    # Identical window on every leg; the saturating fraction above is
    # measured on the RAW field over m_rig, unchanged by the window.
    dr = display(raw)
    body = CHI
    if DRAW_ROWS is not None:
        r_lo, r_hi = DRAW_ROWS
        dr = dr[r_lo:r_hi + 1, :]
        body = CHI[r_lo:r_hi + 1, :]
    # SANAA 2026-08-12 (a): 0 must render EXACT WHITE.  The stock 256-entry
    # LUT has no white bin -- the norm's midpoint falls on the red side
    # (RGB 255,253,253), which tinted every background pale pink.  A
    # 257-level LUT puts one bin exactly at the centre, so a symmetric
    # [-vlim, +vlim] norm maps 0 to pure white.  Measured: cmap(0.5) =
    # (255,255,255) at 257 levels against (255,253,253) at 256.
    #
    # SANAA 2026-08-12 (b): this is a FLOW FIELD (omega*), so it takes
    # CMAP_FIELD (bwr), not CMAP_ERROR (seismic).  seismic's two ends are
    # not mirror images -- (0,0,76) blue against (128,0,0) red, 52/255 at
    # saturation -- so on a vorticity panel the negative lobe of a shed
    # vortex reads stronger than its positive twin purely from the LUT.
    # bwr is exactly mirrored.  Error/difference maps keep seismic.
    im = ax.imshow(dr, origin='lower', cmap=CMAP_FIELD,
                   vmin=-vlim, vmax=vlim, interpolation='gaussian',
                   aspect='equal')
    ax.contour(body, levels=[0.5], colors='k', linewidths=1.3)
    if title:
        # ADVISOR 2026-09-23: itshed() is (t - t_start)/T_shed; say so.
        ax.set_title('%s        $(t - t_0)/T_{\\mathrm{shed}} = %d$'
                     % (DISP(token), itshed(t)),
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
# SANAA 2026-08-12: NO star superscript on any variable, anywhere in the
# delivery.  The quantity is unchanged (still the CONVENTIONS 3
# non-dimensionalised vorticity); only the decoration leaves the canvas.
# The non-dimensionalisation statement lives in the provenance record.
# ONE NAME PER QUANTITY (Sanaa 2026-08-12, round 5).  These labels used the
# BARE letters `\omega` and `u` while `analysis/paper_plots` used `\bar\omega`
# and `\bar u` for the SAME filtered fields, so one delivery folder carried
# two names for one quantity -- exactly what this round removes.  main.tex
# writes every resolved field with an overbar (\filt), so the overbar is the
# convention and both engines now carry it.  (The `*` superscript stays off
# every canvas per her 2026-08-12 ruling; the non-dimensionalisation is
# stated in the provenance record.)
_OM = r'\bar\omega'
_OMT = r'\bar\omega_{\mathrm{fDNS}}'
# The length that scales every spatial axis is the AREA-EQUIVALENT obstacle
# diameter, G['D'] = 2 sqrt(A_chi / pi) measured on the coarse chi map
# (nr_common.py).  main.tex calls that D_chi and reserves the bare D for the
# circular island's diameter / the square's side, which is a DIFFERENT
# measurement (1.26 vs the mask's 1.2484) and is the Reynolds length.  The
# axes therefore say D_chi, so that no canvas divides by a `D` the title
# would resolve differently.
_DCHI = r'D_{\chi}'
XD_LAB = r'$x/%s$' % _DCHI
YD_LAB = r'$(y-y_c)/%s$' % _DCHI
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
# Round 5: the resolved velocity carries the SAME overbar as in main.tex and
# in `analysis/paper_plots` -- these labels were the bare-letter half of the
# two-names-for-one-quantity split (see _OM above).
U_MEAN_TOT = r'$\langle \bar u\rangle/U$'
# the rotational panel is the total minus the free stream, exactly:
# Case.profile returns mu/U for 'u_mean_rot' and mu/U + 1 for
# 'u_mean_total', so the two labels differ by 1 and say so.
U_MEAN_ROT = r'$\langle \bar u\rangle/U-1$'
U_RMS = r"$\left[\langle \bar u'^{2}\rangle\right]^{1/2}/U$"
V_RMS = r"$\left[\langle \bar v'^{2}\rangle\right]^{1/2}/U$"
UU = r"$\langle \bar u'\bar u'\rangle/U^{2}$"
VV = r"$\langle \bar v'\bar v'\rangle/U^{2}$"
UV = r"$\langle \bar u'\bar v'\rangle/U^{2}$"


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
