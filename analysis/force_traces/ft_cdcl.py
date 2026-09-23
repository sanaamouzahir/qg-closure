"""ft_cdcl.py -- C_D(t) and C_L(t) traces, six members, every arm a CURVE.

Sanaa, 2026-08-10: "i dont want to have these weird dots".  The dots were
never a style choice -- they were the honest rendering of a force record
stored at the FIELD cadence, 2.38 samples per shedding period on FPC-const.
A line through 2.38 samples per period is a lie about resolution, so the
previous figure drew markers instead.  The fix is the record, not the
renderer: `ml_closure/nr_force_acc.py` now accumulates the Brinkman body
integral at its own dense cadence (90-150 samples per period), the twelve
coarse arms were re-run with it, and every leg here is a genuine continuous
trace.  Colour and dash only, never a marker, on every leg.

WHAT IS DRAWN (Sanaa's ruling of the same day): EACH ARM ON ITS OWN
BRINKMAN.  `DNS` is the fine 2048^2 field against the fine chi with the fine
eta; `LES`, `SMAG` and `LES-CNN` are coarse arms against the coarse
chi_obs_bar with the coarse eta.  Each is a real drag coefficient for its
own discretisation, so they share one axis legitimately.

WHAT IS NOT DRAWN.  The filtered truth's coarse-chi body integral.  It is
not a drag -- the filter does not commute with the product across a
penalised body -- and Sanaa has ruled that no ratio be formed against it.
It is absent from this module entirely rather than present and unplotted.

NORMALISATION, identical on every leg: C = 2F/(rho U(t)^2 D), rho = 1,
D the CONVENTIONS 3 half-height diameter from the coarse chi_obs, and U(t)
the INSTANTANEOUS inflow from the member's own inlet table.

HOW THE TRACES ARE DRAWN (Sanaa 2026-08-13, reversed 2026-08-14).  Each leg
is ONE curve and it is the RAW RECORD -- no running mean, no underlay.  Sanaa,
verbatim: "for these no need to show the smoothened version after all u can
just show the noisy one".  The smoothing that shipped on 08-13/08-14 is kept
in place behind `arm_palette.SMOOTH_CURVES`; setting that True restores the
centred one-T_shed running mean as the drawn curve ON THIS FIGURE, and
`arm_palette.DRAW_RAW_BEHIND` (nested inside it) additionally puts the faded
raw trace behind it.  It NO LONGER touches `pp_timeresolved.fig_C3a`: Sanaa
ruled the correlation figure smoothed and this one raw on the same day
(2026-08-14), so C3a has its own `pp_timeresolved.C3A_SMOOTH`.  The window is still
COMPUTED per leg and still written into the figure record, so the two paths
stay comparable, and the record states which one was taken.

  * The window, when it is applied, is one T_shed converted to SAMPLES from
    each leg's OWN median spacing (`arm_palette.window_samples`), never a
    shared literal: the fine reference records at ~1e3 samples per period
    and the coarse legs at ~1e2, so one sample count would be two different
    windows.  Its ends use a PARTIAL window, not a pad and not a reflection.
  * CAPTIONS.  While the curve was smoothed the caption had to say so.  Now
    that it is raw, any caption sentence claiming a running mean is FALSE
    and must be removed -- the record's `smoothing.applied` flag is the
    machine-checkable statement of which is true.

NOTHING BELOW THE CANVAS CHANGES.  Every mean, rms, ratio and jackknife
standard error in the record is computed from the RAW record on the
`nr_force_window` settle window, exactly as before; the running mean exists
on the canvas and nowhere else.  A running mean over a symmetric window is
in any case mean-preserving up to its partial-window ends, and the two are
compared leg by leg rather than assumed equal.

TWO POPULATIONS, AND THEY ARE NOT THE SAME ONE (Sanaa, 2026-08-10).

  DRAWN     every arm over its FULL record, union span, nothing trimmed to
            anything else.  A trace is a function of time and averages
            nothing, so it needs no shared window, and cutting one leg back
            to another's start would discard real recorded signal.  The
            LES-CNN rig begins recording one shedding period after the
            penalised arms restart, so that curve begins one period into the
            axis; that is a fact about the rig and is left visible.
  AVERAGED   mean C_D, mean C_L and every ratio, on the COMMON window from
            nr_force_window.settle_window -- the intersection of all four
            legs, advanced past the penalised arms' measured restart
            transient.  A mean is only comparable to another mean over the
            same interval.

Both are written into the figure record, per leg, with the sample counts,
so a reader can see that the curves span more than the numbers do.

CANVAS RULES.  No English text anywhere on the figure -- axis labels are
mathtext, and the only words are the arm TOKENS in the legend.  No shedding
number is printed, quoted or implied: this is a 2D wake with Brinkman
penalisation and a Strouhal number is not ours to claim.  `\\tfrac` is not
available in matplotlib mathtext and is not used.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                 # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'paper_plots'))
sys.path.insert(0, os.path.join(_HERE, '..', '..', 'ml_closure'))
import arm_palette as P                                         # noqa: E402
# ALL TEXT BOLD (Sanaa, 2026-08-16) -- this module's F1 panel for
# FPCape-const_short is `res_cape_cdcl.png` in the manuscript.  The rule
# lives in `arm_palette`, the module this file already imports for the
# palette, so the two figure engines cannot drift apart on it (L009).  It
# is NOT just `font.weight`: mathtext has no weight axis, so the bold
# DejaVu Serif faces go into every mathtext slot -- otherwise the C_D /
# C_L axis names and the (t-t_0)/T_shed abscissa would stay light while
# the legend tokens went bold.
P.apply_bold()
# ONE definition of the statistics window, shared with the extractor.  It
# used to be written here as well as there, and the two copies disagreed
# about whether the LES-CNN leg bounds it; see nr_force_window's docstring.
from nr_force_window import (settle_window, settled_window,     # noqa: E402
                             leg_stats, block_jackknife_ratio_se,
                             WINDOW_RULE, SETTLED_WINDOW_RULE,
                             SETTLE_PERIODS)

# TWO VIEWS OF THE SAME RECORD (Sanaa, 2026-08-10).  `full` is the delivered
# figure and is UNCHANGED -- same span, same window, same numbers.  `settled`
# starts the canvas at the measured end of the restart wash-out and computes
# its statistics there, so a persistent offset from DNS can be read without
# the startup over-shoot in the frame.  The settlement time is per member and
# per leg, from nr_force_window.settled_window; nothing here re-derives it.
VIEWS = ('full', 'settled')
PREFIX = {'full': ('F1', 'F2', 'figure_record.json'),
          'settled': ('F3', 'F4', 'figure_record_post_settlement.json')}

# draw order: reference first so the arms sit on top of it
ORDER = ('DNS', 'LES', 'SMAG', 'LES-CNN')

# SECONDARY-CUE OVERRIDE FOR `DNS` ON THIS CANVAS, and it is the palette
# file's own instruction rather than a preference of this module.
# arm_palette.py assigns `DNS` blue-DASHED and states, in terms:
#
#     "`DNS` is not in her list because it never shares a canvas with the
#      three model arms ... If a future figure ever puts `DNS` beside the
#      model arms, they must be re-checked."
#
# This figure is exactly that figure -- Sanaa's 2026-08-10 ruling makes DNS
# the reference leg ON the arm axis.  Two problems then need fixing, and
# both are fixed HERE, in the consumer, so the shared palette module is not
# altered under another figure's feet:
#   1. `DNS` and `LES` were the one same-dash pair (both '--', lw 2.0 vs
#      1.7) -- the exact failure mode the palette's secondary-cue rule
#      exists to prevent.
#   2. the palette records `SMAG`/`DNS` at deltaE 14.0 under protanomaly and
#      `LES-CNN`/`DNS` at 11.7 under tritanomaly, its two sub-15 pairs, and
#      it flags both as never having shared a canvas. They do now.
# The fix applies the palette's OWN convention rather than inventing one:
# there, the REFERENCE leg is the only heavy line (`fDNS` at lw 3.0) and
# every model arm is thin.  `fDNS` is absent from this canvas by the same
# ruling, so `DNS` takes that role and its cue -- heavy and solid.  The
# canvas is then LES dashed, SMAG dash-dot, LES-CNN thin solid, DNS heavy
# solid: every pair differs in weight or dash as well as hue, and at ~1200
# samples per shedding period the reference reads as a smooth line instead
# of the chain of segments a dash pattern degenerates into at that density.
# The no-marker law is untouched.
# COLOUR (advisor, deck v3_pl slide 20, 2026-09-23): DNS is the reference
# leg here exactly as fDNS is on the B4 stress panel beside it on the slide,
# so it takes the ONE reference colour (arm_palette.REFERENCE_COLOR = fDNS
# black; the DNS token itself is black since Sanaa's same-day ruling, so
# this is the named reference-role hook rather than a second value).  Weight
# + solid dash still separate it from every arm.
DNS_OVERRIDE = {'ls': '-', 'lw': 2.4, 'color': P.REFERENCE_COLOR}

# Y-LIMIT PERCENTILES, and the reason they are percentiles rather than the
# data range.  On the telegraph member the inflow SWITCHES, and every leg --
# DNS included, where no finite difference is taken at all -- shows a force
# impulse at each switch: 12 samples of 58526 on the DNS record reach
# |C_D| ~ 1.4e3 against a median of 1.8.  Those are real (an impulsive
# change of inflow past a penalised body is a real impulsive force), they
# are DRAWN, and they are not allowed to set the axis: min/max limits put
# 26 shedding periods of signal on a 3000-wide axis, which showed as a flat
# line.  The limits come from percentiles over every drawn leg and the
# number of samples left off-scale is RECORDED per panel, so a reader is
# told what the axis excludes instead of having to notice it.
PCT_LO, PCT_HI = 0.1, 99.9

# AXIS MARGIN outside that percentile band, as a fraction of the band.
# SANAA 2026-08-14: "wherever you have a plot that has zeroes in a big
# region, just plot the region with only the energetic part" -- applied to a
# time trace, that is: no empty strip above or below the record.  It was 0.08,
# which on this member left 0.40 of C_D (7% of the axis) below the lowest
# sample; at 0.02 the settled record fills the frame.  It is not zero because
# a curve drawn exactly on the spine reads as clipped even where it is not.
AXIS_PAD = 0.02

# LEGEND (Sanaa 2026-08-14: "make the legend text bigger").  It sits ABOVE
# the C_D axes rather than inside it: with the running mean gone the raw
# record fills the frame edge to edge, so an in-axes box now covers signal
# wherever it is put.
#
# NO 'a posteriori' ON THE CANVAS (Sanaa 2026-08-14, second ruling, verbatim:
# "remoce the posteriori, only the legend in the overleaf should say that not
# the plot itself").  The words were a legend TITLE here for a few hours on
# 08-14; they are gone.  What the figure IS belongs to the LaTeX caption, so
# the caption for this figure must now carry "a posteriori" itself -- the
# canvas no longer says it anywhere.  The legend (the ARM NAMES) stays.
LEGEND_FONTSIZE = 13.0
LEGEND_TITLE = None

# SLIDE-SCALE TYPE + RESOLUTION for the per-member F1 figure (advisor note on
# deck v3_pl slides 20-24, 2026-09-23: "x and y labels of plots are still too
# small ... Make save png with enough resolution").  The 11.0 in canvas is
# PLACED at 6.0 in on the slide (0.545 reduction), so the old sizes landed at
# 9.8 pt (C_D/C_L, 18 native), ~5.5 pt (the x name, never sized -- the rc
# default 10) and 7 pt (legend, 13).  Sized for >= 16 pt at the placed size
# on the axis names (x 30 -> 16.4 pt, y 32 -> 17.4 pt), ~12.5 pt ticks (23),
# ~13 pt legend (two rows: four entries at this size overrun one row).
# 170 dpi gave 312 dpi at the placed size; 330 dpi gives ~605 dpi placed.
# The all-members panel figure (F2/F4) is not a slide figure and keeps its
# own sizes.
F1_FS_XLABEL = 30.0
F1_FS_YLABEL = 32.0
F1_FS_TICK = 23.0
F1_FS_LEGEND = 24.0
F1_LEGEND_NCOL = 2
F1_DPI = 330

MEMBERS = ('FPC-const', 'FPCape-const', 'FPSub-sail_3900',
           'FPC-telS-A', 'FPCape-const_short', 'FPSub-sail_6000',
           'FPSq-chirp')


def load(member, stage):
    z = np.load(os.path.join(stage, 'cdcl_%s.npz' % member),
                allow_pickle=True)
    r = json.load(open(os.path.join(stage, 'cdcl_%s.json' % member)))
    # SMAG display label carries the run's own C_s (Sanaa 2026-08-12).
    # Read from the leg's recorded source path -- the run directory the
    # extractor actually consumed (NR_ref_smag_cs<value>_...), so the
    # number is the run's, never a literal here (L002).  arm_palette
    # refuses a second, different value.
    import re as _re
    src = ((r.get('legs') or {}).get('SMAG') or {}).get('source', '')
    m = _re.search(r'smag_cs([0-9.]+?)_', src)
    if m:
        P.set_smag_cs(float(m.group(1)), source=src)
    return z, r


def _legs(z, rec):
    """(token, t, Cd, Cl) for every leg CLEARED for this axis, in draw order.

    A leg is cleared only if it is the same object as the others: a drag
    coefficient formed from its own Brinkman.  The extractor MEASURES that
    for the LES-CNN leg (its coarse-chi body integral against the penalised
    coarse arms') and records the verdict; a leg it blocks is skipped here
    rather than drawn under a name it does not have.  Three definitions
    under one token is the one failure this figure exists to avoid.
    """
    out = []
    for tok in ORDER:
        if '%s_Cd' % tok not in z.files:
            continue
        if tok == 'LES-CNN' and rec.get('LES-CNN_on_Cd_axis') is False:
            continue
        out.append((tok, np.asarray(z['%s_t' % tok], float),
                    np.asarray(z['%s_Cd' % tok], float),
                    np.asarray(z['%s_Cl' % tok], float)))
    return out


def _span(legs):
    """The DRAWN span, and it is a UNION, not an intersection.

    Sanaa, 2026-08-10: C_D and C_L are plotted as FUNCTIONS OF TIME.  A trace
    involves no averaging, so nothing about it needs a shared window, and
    trimming one leg to another's start throws away real recorded signal for
    nothing.  The LES-CNN lockstep rig simply begins recording one shedding
    period after the penalised arms restart; that curve therefore begins one
    period into the axis, which is an honest fact about the rig and is left
    visible.  Every arm is drawn over its FULL record.

    The one leg that is clipped is DNS, and only at the ends: its record
    covers the whole trajectory (from t = 0, tens of periods before any arm
    exists) and drawing all of it would squeeze every arm into a corner of
    the axis.  Its full extent is written into the record next to the drawn
    one so the clipping is visible rather than assumed.

    The SUMMARY STATISTICS do not use this span -- they use the common
    window from nr_force_window.settle_window, which is narrower.  The two
    are recorded side by side, so a reader can see that the curves span more
    than the numbers do.
    """
    arms = [(t[0], t[-1]) for tok, t, _c, _l in legs if tok != 'DNS']
    if not arms:
        arms = [(t[0], t[-1]) for _tok, t, _c, _l in legs]
    return min(a for a, _b in arms), max(b for _a, b in arms)


def _settled_span(legs, data, Ts):
    """(t0, t1) drawn by the `settled` view: the wash-out is off the canvas.

    The right edge is the `full` view's, so the two figures end at the same
    instant and only differ in where they begin.  The left edge is the
    measured settlement time, which is the same instant the settled-view
    statistics start at -- one number, not two.
    """
    _f0, f1 = _span(legs)
    w0, _w1, detail = settled_window(data, Ts)
    return float(w0), float(f1), detail


def _smooth_window(t, Ts):
    """Samples spanning one T_shed on THIS leg's own clock.  See the header."""
    return P.window_samples(t, Ts)


def _draw(ax_cd, ax_cl, legs, Ts, t0, t1, settle_pad=None, record=None):
    for tok, t, Cd, Cl in legs:
        m = (t >= t0) & (t <= t1)
        if m.sum() < 2:
            continue
        x = (t[m] - t0) / Ts
        n = _smooth_window(t[m], Ts)
        st = dict(P.style(tok))
        if tok == 'DNS':
            st.update(DNS_OVERRIDE)
        if record is not None:
            record[tok] = n
        for ax, y in ((ax_cd, Cd[m]), (ax_cl, Cl[m])):
            # THE RAW MEASUREMENT underneath -- only meaningful while the
            # drawn curve is smoothed.  With P.SMOOTH_CURVES False the raw
            # record IS the drawn curve, so this underlay would be a second
            # copy of the same line and is skipped.
            if P.SMOOTH_CURVES and P.DRAW_RAW_BEHIND:
                ax.plot(x, y, color=st['color'], ls=st['ls'],
                        lw=P.RAW_LW_SCALE * st['lw'], alpha=P.RAW_ALPHA,
                        marker='none', zorder=1, solid_capstyle='round')
            # legend carries the READER-facing name (Sanaa 2026-08-12:
            # LES -> LES-NM, SMAG -> LES-SMAG, C_s=<run's own value>);
            # internal tokens stay the data keys.
            ax.plot(x, (P.running_mean(y, n) if P.SMOOTH_CURVES else y),
                    color=st['color'], ls=st['ls'], lw=st['lw'],
                    marker='none', zorder=3,
                    label=(P.display(tok) if ax is ax_cd else None),
                    solid_capstyle='round')
    # SANAA 2026-08-16: the axis names carry the time argument -- C_D(t),
    # C_L(t) -- and print larger.  The manuscript's own text writes only
    # "drag and lift" (no C_d/C_l symbol appears in main.tex), so the
    # figure keeps its standing upper-case-subscript convention.
    ax_cd.set_ylabel(r'$C_D(t)$', fontsize=F1_FS_YLABEL)
    ax_cl.set_ylabel(r'$C_L(t)$', fontsize=F1_FS_YLABEL)
    ax_cl.set_xlabel(r'$(t-t_0)/T_{\mathrm{shed}}$', fontsize=F1_FS_XLABEL)
    for ax in (ax_cd, ax_cl):
        ax.tick_params(labelsize=F1_FS_TICK)
        ax.grid(alpha=0.22)
        ax.set_xlim(0.0, (t1 - t0) / Ts)
    ax_cl.axhline(0.0, color='#888888', lw=0.8, zorder=0)
    rc = {'Cd': {}, 'Cl': {}}
    _yscale(ax_cd, legs, 2, Ts, t0, t1, rc['Cd'], settle_pad)
    _yscale(ax_cl, legs, 3, Ts, t0, t1, rc['Cl'], settle_pad)
    return rc


def _yscale(ax, legs, which, Ts, t0, t1, record=None, settle_pad=None):
    """Y limits set by the SETTLED record, with the restart transient left
    visible and allowed to run off the top.

    A penalised arm restarts from the filtered-truth frame with its body not
    yet damped.  Row 0 of the force record is that frame and the extractor
    drops it (measured at 72-123x the record median), but the body still has
    to clear: MEASURED at the first surviving sample, LES/DNS is 2.1x to
    16.6x its settled value, decaying over 0.03-0.75 T_shed.  That is a
    genuine transient of the arm -- part of the solution, not an artifact --
    and it is DRAWN.  It is simply not allowed to set the scale: at a handful
    of samples in two thousand it would otherwise squash 20 shedding periods
    into the lower third of the axis, which is the unreadable form this
    figure exists to fix.

    The allowance is PER LEG and measured from that leg's OWN start, because
    the legs start at different times: each contributes to the limits only
    from its own start + 1 T_shed, the campaign's own transient allowance
    (nr_ref_run's t0_stats) and the same one the statistics window uses.  The
    count of samples left off-scale is taken over EVERY DRAWN sample, not
    just the ones that set the limits, so the transient is reported rather
    than quietly clipped.

    `settle_pad` is that per-leg allowance and defaults to 1 T_shed.  The `settled`
    view passes 0: its canvas BEGINS at the measured settlement time, so
    there is no transient left inside the frame to protect the scale from,
    and a second allowance there would throw away a shedding period of
    settled signal per leg for nothing.  The percentile limits stay -- they
    are there for FPC-telS-A's inflow-switch impulses, which are a property
    of the member and are present at every time, not of the restart.
    """
    # NB: `pad` further down is the axis margin, a different quantity.
    # The default allowance is nr_force_window.SETTLE_PERIODS (imported,
    # never re-written here): the window module is the ONE home of that
    # figure, and a second literal copy of it in this file is exactly the
    # two-copies-that-disagreed failure the module exists to prevent.
    settle_pad = SETTLE_PERIODS * Ts if settle_pad is None else settle_pad
    vals, drawn = [], []
    for _tok, t, Cd, Cl in legs:
        y = Cd if which == 2 else Cl
        d = (t >= t0) & (t <= t1)
        if d.sum() >= 2:
            drawn.append(y[d])
        m = (t >= max(t[0], t0) + settle_pad) & (t <= t1)
        if m.sum() >= 2:
            vals.append(y[m])
    if not vals:
        return
    allv = np.concatenate(vals)
    alld = np.concatenate(drawn) if drawn else allv
    lo, hi = np.percentile(allv, [PCT_LO, PCT_HI])
    if not np.isfinite(lo) or hi <= lo:
        return
    pad = AXIS_PAD * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ax.set_ylim(lo, hi)
    if record is not None:
        record.update(y_limits=[float(lo), float(hi)],
                      y_limits_from=('percentiles %g-%g over each leg from '
                                     'its OWN start + %g T_shed, plus a %g '
                                     'margin of that band'
                                     % (PCT_LO, PCT_HI,
                                        settle_pad / Ts if Ts else 0,
                                        AXIS_PAD)),
                      settled_data_range=[float(allv.min()),
                                          float(allv.max())],
                      n_samples_off_scale=int(((alld < lo)
                                               | (alld > hi)).sum()),
                      n_samples_drawn=int(alld.size),
                      data_absmax=float(np.abs(alld).max()))


def member_figure(member, stage, out, view='full'):
    z, rec = load(member, stage)
    legs = _legs(z, rec)
    assert legs, '%s: no legs' % member
    Ts = float(rec['T_shed'])
    data = {k: np.asarray(z[k]) for k in z.files}
    if view == 'settled':
        t0, t1, settle = _settled_span(legs, data, Ts)
        w0, w1 = t0, min(t1, settled_window(data, Ts)[1])
        pad = 0.0
    else:
        settle = None
        t0, t1 = _span(legs)                  # DRAWN: union of the arms
        w0, w1 = settle_window(data, Ts)
        pad = None
    fig, ax = plt.subplots(2, 1, figsize=(11.0, 6.4), sharex=True)
    smooth_n = {}
    axis_rec = _draw(ax[0], ax[1], legs, Ts, t0, t1, pad, smooth_n)
    leg_kw = {}
    if LEGEND_TITLE:                      # None since 2026-08-14, see above
        leg_kw = dict(title=LEGEND_TITLE,
                      title_fontproperties={'size': LEGEND_FONTSIZE,
                                            'style': 'italic'})
    ax[0].legend(fontsize=F1_FS_LEGEND, ncol=min(len(legs), F1_LEGEND_NCOL),
                 frameon=False,
                 loc='lower center', bbox_to_anchor=(0.5, 1.005),
                 borderaxespad=0.0, columnspacing=1.6, handlelength=2.4,
                 **leg_kw)
    fig.tight_layout()
    p = os.path.join(out, '%s_CdCl_%s.png' % (PREFIX[view][0], member))
    fig.savefig(p, dpi=F1_DPI)
    plt.close(fig)

    # STATISTICS: in the `full` view a different, narrower population from
    # the drawn one, and the record carries both so nobody has to assume they
    # are the same.  In the `settled` view the two coincide BY CONSTRUCTION --
    # the canvas starts where the numbers start -- which is the whole point of
    # that view and is asserted rather than described.
    rows = {}
    for tok, t, Cd, Cl in legs:
        m = (t >= w0) & (t <= w1)
        d = (t >= t0) & (t <= t1)
        rows[tok] = dict(
            leg_stats(t, Cd, Cl, w0, w1),
            n_drawn=int(d.sum()),
            samples_per_T_shed=float(
                Ts / np.median(np.diff(t[m]))) if m.sum() > 2 else None,
            drawn_as=(
                'line (colour and dash only; never a marker): the RAW '
                'record, unsmoothed'
                if not P.SMOOTH_CURVES else
                ('line (colour and dash only; never a marker): a centred '
                 'running mean over one T_shed, and that curve alone'
                 if not P.DRAW_RAW_BEHIND else
                 'line (colour and dash only; never a marker): the raw '
                 'record faded at alpha %g with a centred running mean over '
                 'one T_shed on top of it' % P.RAW_ALPHA)),
            smoothing_window_samples=int(smooth_n.get(tok, 1)),
            statistics_smoothed=False)
        rows[tok]['Cd_rms'] = rows[tok].get('Cd_rms_fluct')
        rows[tok]['Cl_rms'] = rows[tok].get('Cl_rms_fluct')
    # Ratios only over legs that reached `rows`, i.e. legs `_legs` CLEARED
    # for this axis -- the same-object guard nr_force_window.finalize_ratios
    # applies via `_ok` is enforced HERE by `_legs` skipping any blocked
    # leg before this dict is built (verified: `LES-CNN_on_Cd_axis is
    # False` -> the token never enters `legs` or `rows`).  The denominator
    # is DNS, never the filtered-truth body integral (L027).
    if 'Cd_mean' in rows.get('DNS', {}) and rows['DNS']['Cd_mean']:
        b = rows['DNS']['Cd_mean']
        for tok in rows:
            if 'Cd_mean' not in rows[tok]:
                continue
            rows[tok]['Cd_mean_over_DNS'] = rows[tok]['Cd_mean'] / b
            if tok != 'DNS':
                se = block_jackknife_ratio_se(data, tok, 'DNS', w0, w1, Ts)
                if se is not None:
                    rows[tok]['Cd_mean_over_DNS_jackknife_se'] = se
    if view == 'settled':
        assert abs(t0 - w0) < 1e-9, 'settled view: canvas and window differ'
    out_rec = {
        'member': member, 'png': p, 'T_shed': Ts, 'view': view,
        'drawn_span': [t0, t1], 'drawn_span_periods': (t1 - t0) / Ts,
        'drawn_span_rule': (
            ('UNION of the arms records -- every arm is drawn over its full '
             'record and nothing is trimmed to another leg; DNS alone is '
             'clipped to this span (its record_extent below is the full one)')
            if view == 'full' else
            ('starts at the MEASURED settlement time (see settlement below) '
             'and ends where the full-record figure ends; every leg is drawn '
             'over whatever part of its own record falls inside')),
        'stats_window': [w0, w1], 'stats_window_periods': (w1 - w0) / Ts,
        'stats_window_rule': (WINDOW_RULE if view == 'full'
                              else SETTLED_WINDOW_RULE),
        'curves_span_more_than_the_numbers': view == 'full',
        'smoothing': {
            'applied': bool(P.SMOOTH_CURVES),
            'what': ('NONE -- the drawn curve is the RAW record (Sanaa '
                     '2026-08-14, second ruling)' if not P.SMOOTH_CURVES
                     else 'centred running mean of a SINGLE REALISATION'),
            'is_an_ensemble_average': False,
            'window': 'one T_shed, per leg, from that leg\'s own median '
                      'sample spacing (computed and recorded even when not '
                      'applied, so the two paths are comparable)',
            'window_samples_per_leg': {k: int(v)
                                       for k, v in smooth_n.items()},
            'ends': 'partial window (no pad, no reflection)',
            'raw_also_drawn': bool(P.SMOOTH_CURVES and P.DRAW_RAW_BEHIND),
            'raw_alpha': (P.RAW_ALPHA if (P.SMOOTH_CURVES
                                          and P.DRAW_RAW_BEHIND) else None),
            'caption_must_state_the_smoothing': bool(P.SMOOTH_CURVES),
            'caption_must_NOT_claim_smoothing': not bool(P.SMOOTH_CURVES),
            'switch': 'arm_palette.SMOOTH_CURVES',
            'applies_to': 'the drawn curves only -- every mean, rms, ratio '
                          'and jackknife standard error below is computed '
                          'from the RAW record on the statistics window'},
        'axes': axis_rec, 'legs': rows}
    if settle is not None:
        out_rec['settlement'] = settle
        out_rec['settlement_time_periods_past_published_w0'] = (
            settle['periods_dropped_vs_published'])
    return out_rec


def panel_figure(members, stage, out, which='Cd', view='full'):
    """All six members, one quantity, 3x2."""
    n = max(1, len(members))
    nrow = int(np.ceil(n / 2.0))
    fig, ax = plt.subplots(nrow, 2, figsize=(14.0, 3.2 * nrow), squeeze=False)
    axf = ax.ravel()
    for j in range(len(members), axf.size):    # never ship an empty frame
        axf[j].set_axis_off()
    handles = {}
    for i, member in enumerate(members):
        b = axf[i]
        try:
            z, rec = load(member, stage)
        except FileNotFoundError:
            b.set_axis_off()
            continue
        legs = _legs(z, rec)
        Ts = float(rec['T_shed'])
        if view == 'settled':
            t0, t1, _d = _settled_span(
                legs, {k: np.asarray(z[k]) for k in z.files}, Ts)
        else:
            t0, t1 = _span(legs)
        for tok, t, Cd, Cl in legs:
            m = (t >= t0) & (t <= t1)
            if m.sum() < 2:
                continue
            y = (Cd if which == 'Cd' else Cl)[m]
            st = dict(P.style(tok))
            if tok == 'DNS':
                st.update(DNS_OVERRIDE)
            x = (t[m] - t0) / Ts
            n = _smooth_window(t[m], Ts)
            if P.SMOOTH_CURVES and P.DRAW_RAW_BEHIND:   # see _draw
                b.plot(x, y, color=st['color'], ls=st['ls'],
                       lw=P.RAW_LW_SCALE * st['lw'], alpha=P.RAW_ALPHA,
                       marker='none', zorder=1)
            ln, = b.plot(x, (P.running_mean(y, n) if P.SMOOTH_CURVES else y),
                         color=st['color'],
                         ls=st['ls'], lw=st['lw'], marker='none', zorder=3)
            handles.setdefault(tok, ln)
        b.grid(alpha=0.22)
        b.set_xlim(0.0, (t1 - t0) / Ts)
        b.set_ylabel(r'$C_D$' if which == 'Cd' else r'$C_L$')
        b.set_xlabel(r'$(t-t_0)/T_{\mathrm{shed}}$')
        if which == 'Cl':
            b.axhline(0.0, color='#888888', lw=0.8, zorder=0)
        _yscale(b, legs, 2 if which == 'Cd' else 3, Ts, t0, t1, None,
                0.0 if view == 'settled' else None)
    fig.legend([handles[k] for k in ORDER if k in handles],
               [P.display(k) for k in ORDER if k in handles],
               loc='upper center', ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    p = os.path.join(out, '%s_%s_all_members.png' % (PREFIX[view][1], which))
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--member', nargs='*', default=list(MEMBERS))
    ap.add_argument('--view', default='full', choices=list(VIEWS),
                    help='full = the delivered figures, unchanged; settled = '
                         'the same record after the measured wash-out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec = {'members': [], 'panels': {}, 'view': a.view}
    have = []
    for m in a.member:
        if not os.path.exists(os.path.join(a.stage, 'cdcl_%s.npz' % m)):
            rec['members'].append({'member': m, 'drawn': False,
                                   'why': 'no cdcl_%s.npz in stage' % m})
            continue
        rec['members'].append(member_figure(m, a.stage, a.out, a.view))
        have.append(m)
    for w in ('Cd', 'Cl'):
        rec['panels'][w] = panel_figure(have, a.stage, a.out, w, a.view)
    # the record ships WITH the figures -- a delivered png whose window and
    # populations live only in a console log is a png nobody can check
    with open(os.path.join(a.out, PREFIX[a.view][2]), 'w') as fh:
        json.dump(rec, fh, indent=1, default=float)
    print(json.dumps(rec, indent=1, default=float))


if __name__ == '__main__':
    main()
