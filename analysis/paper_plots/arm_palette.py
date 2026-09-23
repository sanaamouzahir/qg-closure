"""arm_palette.py -- THE ONE DEFINITION of how each arm is drawn.

Sanaa's ruling, 2026-08-07, verbatim:

    fDNS     -- BOLD BLACK   (heavier than the arms; it is the reference)
    SMAG     -- PURPLE
    LES      -- DASHED RED
    LES-CNN  -- GREEN

and, 2026-08-07, her opening of the palette:

    "you can pick colours that are easy to see and inclusive."

The ASSIGNMENT above is what ships and is what she will recognise; the four
hues are the Okabe-Ito colour-blind-safe versions of it (reddish purple,
vermillion, bluish green, blue).  See VERIFICATION below -- the values are
measured into place, not asserted.

`DNS` is not in her list because it never shares a canvas with the three
model arms -- it appears only beside `fDNS`, in set 03 and on the DNS-side
force panels.  It is given BLUE, DASHED: blue is the one hue none of the
four uses, and against `fDNS`'s bold black solid line a dashed blue one is
unmistakable even in greyscale (weight and dash both differ).

WHY THIS FILE EXISTS (L009).  The campaign has TWO figure engines -- the
`analysis/final_rollout` sets 01-05 and the `analysis/paper_plots` A/B/C/D
battery -- and each carried its own colour literals.  A ruling applied to
one of them would silently not reach the other, which is exactly how a
style constant comes to differ between two figures of the same run.  Both
engines now import THIS module, and neither keeps a colour literal for an
arm.

KEYS.  Two vocabularies are in circulation and both are served here: the
TOKEN a reader sees (`fDNS`, `SMAG`, `LES`, `LES-CNN`, `DNS`) and the
internal arm key the battery uses (`truth`, `smag`, `none`, `nn`, `dns`).
`by_token` and `by_key` are the same five entries under both names, so a
consumer can never half-apply the ruling.

NO MARKERS ON ARM CURVES (Sanaa, 2026-08-07, second ruling, verbatim):

    "I don't want cross or circles ... everything just a line no dots, it
     looks weird.  Just the colours change and that's it."

So an arm curve is a LINE and nothing else, and `marker='none'` is part of
this file's spec rather than a per-figure choice -- the protocol symbol
convention ([KPC24] / [PC21]: filled circle for truth, open circle for
no-model, plus for Smagorinsky) is OFF every arm curve in both engines.
Two things this does NOT govern, because neither is an arm's data series:
a genuine point cloud (the B5 1:1 scatters) and a single ANNOTATED point
marking an identity (the `rho(t_0) = 1` / `eps(t_0) = 0` anchor, and the
`rho(k) < 0.2` not-rankable shells) -- those keep their own marks.

SECONDARY ENCODING -- NOW COMPLETE, and one line of it was earned by the
image check rather than by the numbers.  Every arm carries a cue besides
hue: `fDNS` is the only heavy line, `SMAG` is DASH-DOT, `LES` and `DNS` are
DASHED, `LES-CNN` is the only thin solid.  The dash-dot on `SMAG` is new on
2026-08-07: with the protocol marker symbols removed, `SMAG` and `LES-CNN`
were the one all-solid pair on a shared canvas, and although they clear the
numeric bar below (deltaE 14.8 deutan, better than the 12.9 of the last
checker-validated set), the deuteranopia SIMULATION OF THE RENDERED PROFILE
showed them as two greys separated by lightness alone -- legible, but not
comfortable, and comfort is the point of the ruling.  A dash costs nothing
now that the markers are gone.

VERIFICATION -- MEASURED, NOT ASSERTED (2026-08-07)
---------------------------------------------------
Tool: `colorspacious` 1.1.2 -- Machado/Oliveira/Fernandes (2009) CVD
simulation at severity 100 (full dichromacy) and CAM02-UCS deltaE.  A
library, not a local re-implementation of either step (L011).

Worst-pair CAM02-UCS deltaE over the five arms:

    vision          this palette   Sanaa's hand-picked set (superseded)
    normal              31.7                28.6
    deuteranomaly       14.8                 4.6
    protanomaly         14.0                12.4
    tritanomaly         11.7                10.9

Restricted to pairs that actually SHARE A CANVAS (`DNS` appears only beside
`fDNS`, in set 03 and the DNS-side force panels), the worst case is

    SMAG vs LES-CNN, deuteranomaly:  deltaE 14.8, of which dJ' = 7.1
                                     is LIGHTNESS (so it survives greyscale)

which clears the 12.9 of the checker-validated categorical triple this
campaign used before Sanaa's hand ruling -- i.e. the weakest pair here is
better than the weakest pair of the last set that passed a checker, and
3.2x better than the set it replaces.  `SMAG` vs `LES` bottoms out at 16.0
(tritanomaly) and carries a dash cue as well; every pair involving `fDNS`
stays above 52 under every simulation.

The two sub-15 pairs that are NOT on this list -- SMAG/DNS 14.0 protan and
LES-CNN/DNS 11.7 tritan -- never appear together on a canvas.  If a future
figure ever puts `DNS` beside the model arms, they must be re-checked.

Confirmed by RENDERING and READING: `C3_correlation_timeseries` (SMAG, LES,
LES-CNN) and `05_COMBINED/profile_u_rms_by_station` (all four) were passed
through the same simulator AS IMAGES and read under all three deficiencies.
That image check is what added the dash-dot: the numbers passed and the
deuteranopia picture did not, quite.
"""

# token -> (colour, linestyle, linewidth)
#
# OKABE-ITO, adopted 2026-08-07 on Sanaa's opening of the palette ("you can
# pick colours that are easy to see and inclusive").  Her ASSIGNMENT is
# unchanged and still recognisable -- black / purple / red-dashed / green /
# blue-dashed -- only the four hues move onto the Okabe-Ito colour-blind-safe
# set: reddish purple for SMAG, vermillion for LES, bluish green for
# LES-CNN, blue for DNS.  See the VERIFICATION block below; the measurement
# is the reason these values and not others.
# SANAA 2026-08-12 (round 5): fDNS is BLACK AND BOLD on every mean / profile
# / spectra plot.  It was already the only black line and the only heavy one,
# but at 3.0 against arms at 1.7 the contrast did not read on the delivered
# canvases, so the reference weight goes to 3.8 -- more than twice any arm.
# Changed HERE and nowhere else: `analysis/final_rollout/fr_sets` used to
# carry its own 2.6 / 2.8 literals for the truth curve, which is exactly the
# drift this module exists to prevent (L009); those literals are gone and
# both engines now read `LW['fDNS']`.
_SPEC = {
    'fDNS':    ('#000000', '-',  3.8),   # black, BOLD    (Sanaa round 5)
    'SMAG':    ('#CC79A7', '-.', 1.7),   # reddish purple, DASH-DOT (see below)
    'LES':     ('#D55E00', '--', 1.7),   # vermillion,     dashed
    'LES-CNN': ('#00D455', '-',  1.7),   # FLUORESCENT green, solid (2026-09-23)
    'DNS':     ('#000000', '--', 2.0),   # BLACK (reference), dashed (2026-09-23)
}

# SANAA 2026-09-23 (advisor feedback on deck v3_pl slide 20: "Perhaps color
# of LES-CNN-SVGP should be more visible? Maybe more green-fluo? ... DNS is
# blue on the left plot, but black on the right plot. Please use same color
# for both"), relayed as a ruling:
#   (1) the REFERENCE arm -- DNS and fDNS alike -- is BLACK everywhere, every
#       producer.  DNS keeps its DASH and its lighter weight (2.0 vs fDNS
#       3.8), so where the two share a canvas (set 03, pp_dnsfdns,
#       pp_overview_geometry) they are still told apart by dash + weight;
#       the hue cue between them is gone BY RULING.  ft_cdcl draws DNS solid
#       heavy (its DNS_OVERRIDE) because there DNS is the only reference.
#   (2) LES-CNN-SVGP is a fluorescent green.  #00D455 chosen over the
#       advisor's #00CC44 family neighbours by MEASUREMENT (colorspacious,
#       Machado 2009 severity 100, CAM02-UCS worst pair vs LES-NM #D55E00 /
#       LES-SMAG #CC79A7 / black):
#           hex       normal deutan protan tritan  contrast-vs-white
#           #009E73    48.0   14.8   20.0   46.9      3.42   (old)
#           #00CC44    51.7   13.3   27.6   49.6      2.16
#           #00D455    52.8   16.3   30.2   50.6      1.99   <- chosen
#           #00C43C    50.7   10.9   25.1   48.8      2.34
#       i.e. the only candidate of the family that IMPROVES the binding
#       deuteranopia pair (vs LES-NM) over the old colour; LES-CNN is also
#       the only thin SOLID arm, so the dash cue backs the hue.  Cost: lower
#       luminance contrast on white (1.99) -- the price of "fluorescent";
#       checked on the rendered slide figures, not only in numbers.
#   Earlier VERIFICATION numbers below describe the 2026-08-07 palette and
#   are kept as history; re-run check_palette_cvd.py for the current one.

# Sanaa 2026-08-07: lines only, on every arm, in both engines.
MARKER = 'none'

# THE REFERENCE-LEG COLOUR (advisor note on deck v3_pl slide 20, 2026-09-23:
# "DNS is blue on the left plot, but black on the right plot.  Please use
# same color for both").  On slides 20-24 the left panel (F1 C_D/C_L,
# analysis/force_traces/ft_cdcl) has DNS as its reference leg and the right
# panel (B4 stresses) has fDNS; they were blue and black.  The rule: WHEN A
# LEG PLAYS THE REFERENCE ROLE ON A MODEL-ARM CANVAS it is drawn in THIS
# colour, which is fDNS's black -- the deck-dominant reference colour (B4,
# B9, every profile/mean figure).  It is served from here so no consumer
# carries its own black literal (L009).  Since Sanaa's 2026-09-23 ruling the
# `DNS` token itself is black too (see _SPEC), so this constant and
# COLOR['DNS'] coincide; the constant stays as the named hook for the
# reference ROLE.  Consumers (grep REFERENCE_COLOR): ft_cdcl.DNS_OVERRIDE.
REFERENCE_COLOR = _SPEC['fDNS'][0]

# internal arm key -> token
KEY_TO_TOKEN = {'truth': 'fDNS', 'smag': 'SMAG', 'none': 'LES',
                'nn': 'LES-CNN', 'dns': 'DNS'}

by_token = {t: dict(color=c, ls=s, lw=w, marker=MARKER)
            for t, (c, s, w) in _SPEC.items()}
by_key = {k: dict(by_token[t]) for k, t in KEY_TO_TOKEN.items()}

COLOR = {t: v['color'] for t, v in by_token.items()}
LS = {t: v['ls'] for t, v in by_token.items()}
LW = {t: v['lw'] for t, v in by_token.items()}

COLOR_BY_KEY = {k: v['color'] for k, v in by_key.items()}
LS_BY_KEY = {k: v['ls'] for k, v in by_key.items()}
LW_BY_KEY = {k: v['lw'] for k, v in by_key.items()}


def style(name, **over):
    """Line kwargs for an arm, by TOKEN or by internal key."""
    d = dict(by_token.get(name) or by_key.get(name) or {})
    d.update(over)
    return d


# ---------------------------------------------------------------- display
# SANAA'S RELABELING, 2026-08-12 -- THE ONE DEFINITION (L009), both engines:
#
#     LES   -> LES-NM            (NM = no model)
#     SMAG  -> LES-SMAG, C_s=<the value the run actually used>
#
# The INTERNAL tokens ('LES', 'SMAG', ...) are unchanged: they key bundle
# stems, colour dicts and file paths, and renaming them would silently
# detach every existing artifact.  Only what a READER sees moves, and it
# moves through `display()` below, which every legend/title/annotation
# call goes through.
#
# C_s IS READ FROM THE RUN, NEVER ASSUMED (L002): the loaders
# (fr_core.Case for the rollout sets, pp_abcd.load_abcd for the battery)
# call `set_smag_cs()` with the value carried by the member's own SMAG
# bundle/run metadata, and `display('SMAG')` refuses to serve a bare
# label once any consumer has asked for the number.  Until a loader has
# verified it, the label stays 'LES-SMAG' with no number rather than
# carrying a guessed one.
_DISPLAY = {
    'fDNS': 'fDNS',
    'DNS': 'DNS',
    'LES': 'LES-NM',
    'SMAG': 'LES-SMAG',
    # Sanaa 2026-08-18: reader-facing name of the CNN arm gains the -SVGP
    # suffix (the closure is CNN+SVGP).  DISPLAY ONLY -- the internal token
    # 'LES-CNN' still keys bundle stems, colour dicts and file paths.
    'LES-CNN': 'LES-CNN-SVGP',
}
_SMAG_CS = None


def set_smag_cs(cs, source=''):
    """Record the member's VERIFIED Smagorinsky constant for the label.

    `source` names where the value was read (run dir / meta field) so the
    L002 verification is auditable.  Setting a different value than one
    already recorded raises: one canvas never mixes two C_s under one
    token, and a member change must go through a fresh loader call chain
    (which passes through here again with the same guard).
    """
    global _SMAG_CS
    cs = float(cs)
    if _SMAG_CS is not None and abs(_SMAG_CS - cs) > 1e-12:
        raise AssertionError(
            'SMAG C_s already recorded as %g; refusing to relabel to %g '
            '(source %r). Two C_s under one token on one canvas is the '
            'exact confusion the label exists to prevent.'
            % (_SMAG_CS, cs, source))
    _SMAG_CS = cs


# ---------------------------------------------------------------- numbers
# SANAA 2026-08-12 (round 5), BINDING on every canvas of both engines:
#
#     no number a reader sees carries more than TWO decimal places.
#
# THE ONE FORMATTER (L009).  It lives here, beside the one palette and the
# one display map, because both figure engines already import this module
# and nothing else is imported by both.  A per-call '%.4f' is precisely the
# drift this replaces: the same rho was printed .4f in one battery figure,
# .3f in another and .2g in a third.
#
# THE RULE, exactly:
#   * integers and integer-valued floats print as integers (frame counts,
#     shedding-period indices, grid sizes) -- rounding those to 2 decimals
#     would add noise, not remove it;
#   * |x| >= 0.01 prints with 2 decimals;
#   * 0 < |x| < 0.01 prints in scientific notation with a 2-decimal
#     MANTISSA (6.44e-4, not 0.00) -- Sanaa's explicit carve-out, because
#     rounding a genuinely small number to 2 decimals destroys it;
#   * exact 0 prints '0';
#   * non-finite prints 'n/a' and NEVER a formatted nan (L016(a): a nan
#     must not be able to reach a canvas looking like a number).
# `thousands` is for the large Reynolds numbers, which have no decimals and
# keep their existing 1{,}234 grouping.
def num(x, thousands=False):
    """THE canvas number format.  See the rule above."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not (v == v) or v in (float('inf'), float('-inf')):
        return 'n/a'
    if v == 0.0:
        return '0'
    if float(v).is_integer() and abs(v) < 1e15:
        s = '%d' % int(round(v))
        return s.replace(',', '{,}') if not thousands else \
            '{:,}'.format(int(round(v))).replace(',', '{,}')
    if thousands:
        return '{:,}'.format(int(round(v))).replace(',', '{,}')
    if abs(v) < 0.01:
        m, e = ('%.2e' % v).split('e')
        return r'%s\times10^{%d}' % (m, int(e))
    return '%.2f' % v


def texnum(x, thousands=False):
    """`num` wrapped in inline math -- the form a label/title wants."""
    return '$%s$' % num(x, thousands=thousands)


# --------------------------------------------------------------------------
# THE ONE RUNNING MEAN (Sanaa 2026-08-13).
#
# WHAT THIS IS, AND WHAT IT IS NOT.  It is a centred MOVING AVERAGE of a
# SINGLE REALISATION.  It is NOT an ensemble average, it does not stand in
# for one, and no caption produced from it may call it one: an ensemble
# average reduces the variance of the estimate, a running mean only removes
# the high-frequency content of the one trajectory we ran.  Every figure
# that uses it MUST say so in its caption -- that requirement is absolute
# and is enforced at the call sites.
#
# THE TWO CONSUMERS NOW DIVERGE, AND SO DO THEIR SWITCHES (Sanaa 2026-08-14,
# two rulings the same day that point opposite ways):
#
#   FORCE TRACES  `analysis/force_traces/ft_cdcl` (res_cape_cdcl) -- RAW.
#                 "for these no need to show the smoothened version after all
#                 u can just show the noisy one".  Driven by `SMOOTH_CURVES`
#                 below, which is False.
#   CORRELATION   `pp_timeresolved.fig_C3a` (res_sub6000_correlation) --
#                 SMOOTHED.  "for the corr lets keep the smooth".  Driven by
#                 `pp_timeresolved.C3A_SMOOTH`, which is True, and NOT by the
#                 flag below.
#
# THAT SPLIT IS THE WHOLE POINT: while both figures read `SMOOTH_CURVES`,
# satisfying one ruling silently broke the other.  Do not re-merge them.
# `SMOOTH_CURVES` below now governs the FORCE TRACES ONLY; setting it True
# restores the centred running mean there.  The shared machinery
# (`running_mean`, `window_samples`, the per-leg window in the figure
# records) is untouched and is exercised by both paths.
# `DRAW_RAW_BEHIND` is the SECOND, nested switch: it only means anything when
# `SMOOTH_CURVES` is True, where it puts the faded raw record behind the
# smoothed curve at alpha 0.25.  With SMOOTH_CURVES False the raw record IS
# the curve, so an underlay of itself would be a second copy and is skipped.
#
# CAPTION CONSEQUENCE, and it now runs OPPOSITE WAYS on the two figures:
#
#   res_cape_cdcl (Fig. 10)          RAW.  Any caption sentence claiming a
#                                    running mean is FALSE and must be OUT.
#   res_sub6000_correlation (Fig 11) SMOOTHED.  The caption MUST say so, and
#                                    must say single-realisation moving
#                                    average, NOT ensemble average.
#
# The figure records still state, per figure, which path was taken, so either
# caption can always be checked against the artifact.
#
SMOOTH_CURVES = False     # FORCE TRACES ONLY -- see the split above
DRAW_RAW_BEHIND = False
RAW_ALPHA = 0.25          # used only when DRAW_RAW_BEHIND is True
RAW_LW_SCALE = 0.55       # ditto
#
# WINDOW.  Given in the figure's own time units and converted to SAMPLES
# from the series' OWN median sample spacing -- never a guessed sample
# count.  The two consumers sample at very different cadences (the force
# record at ~1e3 samples per shedding period, the correlation series at ~10),
# so a shared literal count would mean two different physical windows.
#
# ENDS.  PARTIAL WINDOW: near either end the average is taken over the part
# of the window that exists.  Nothing is padded, reflected or zero-filled --
# a zero pad would drag the ends toward zero and a reflection would force a
# spurious zero derivative there.  The curve therefore keeps the full span
# of the raw trace, with a progressively shorter (and so progressively less
# smoothed) window in the last half-window at each end.
#
# MASKED/NON-FINITE input is handled by averaging only the finite samples
# inside each window; a window with no finite sample returns masked, so a
# gap in the raw series stays a gap.
def running_mean(y, n):
    """Centred running mean of `y` over `n` samples, partial at the ends."""
    import numpy as _np
    a = _np.ma.masked_invalid(_np.ma.asarray(y, dtype=float))
    n = int(max(1, n))
    if n <= 1 or a.size == 0:
        return a
    ok = (~_np.ma.getmaskarray(a)).astype(float)
    v = _np.where(ok > 0, _np.ma.filled(a, 0.0), 0.0)
    cs = _np.concatenate(([0.0], _np.cumsum(v)))
    cn = _np.concatenate(([0.0], _np.cumsum(ok)))
    half = n // 2
    i = _np.arange(a.size)
    lo = _np.maximum(i - half, 0)
    hi = _np.minimum(i + half + 1, a.size)      # half-open, so n odd -> n
    s = cs[hi] - cs[lo]
    c = cn[hi] - cn[lo]
    with _np.errstate(invalid='ignore', divide='ignore'):
        m = _np.where(c > 0, s / _np.where(c > 0, c, 1.0), _np.nan)
    return _np.ma.masked_invalid(m)


def window_samples(t, width):
    """Odd sample count spanning `width` in the units of `t`.

    MEASURED from the series' own median spacing (robust to a dropped or
    duplicated sample), forced ODD so the window is symmetric about the
    sample it is centred on, and floored at 1 so a series coarser than the
    window is returned unsmoothed rather than silently averaged over 0.
    """
    import numpy as _np
    t = _np.asarray(t, dtype=float)
    if t.size < 3 or not _np.isfinite(width) or width <= 0:
        return 1
    d = _np.median(_np.diff(t[_np.isfinite(t)]))
    if not _np.isfinite(d) or d <= 0:
        return 1
    n = int(round(float(width) / float(d)))
    if n < 2:
        return 1
    return n if n % 2 else n + 1


def display(name):
    """The label a READER sees for an arm token or internal key.

    Accepts either vocabulary ('SMAG' or 'smag').  Unknown names pass
    through unchanged -- a caller with a custom display label (e.g. the
    battery's single-model slot) is not this function's business.
    """
    tok = KEY_TO_TOKEN.get(name, name)
    lab = _DISPLAY.get(tok, name)
    if tok == 'SMAG' and _SMAG_CS is not None:
        lab = 'LES-SMAG, $C_s{=}%g$' % _SMAG_CS
    return lab


# --------------------------------------------------------------------------
# BOLD TYPE -- THE ONE DEFINITION, for every engine (Sanaa, 2026-08-16)
# --------------------------------------------------------------------------
# "if you could make all of the texts of the figures of the paper in bold
# font id prefer that".  ALL text: axis names, tick numbers, titles, legend
# entries and legend titles, colourbar labels and their ticks, in-panel
# annotations, inset type.
#
# THE TRAP, and why this is not simply `font.weight='bold'`.  Matplotlib's
# mathtext is a separate typesetter with its own font resolution, and the
# obvious ways of asking for weight do NOT all reach it.  Measured
# 2026-08-16 on `$\omega D_\chi/U(t)$` at 14 pt / 200 dpi, as the dark-pixel
# count of the rendered string:
#
#   fontset          plain   fontweight='bold'   rc font.weight   \boldsymbol
#   cm                 824          824               824            1060
#   dejavuserif       1292         1292              2079            1833
#
# Read the two middle columns.  `fontweight='bold'` PASSED AT A TEXT CALL
# SITE is inert on math under both fontsets -- bit-identical ink -- so a
# figure that bolds its labels that way silently leaves every `$...$` label
# light beside bold prose, which reads worse than leaving the whole canvas
# light.  The rcParam does reach `dejavuserif` but NOT `cm`, so a suite
# carrying both fontsets (this one did: `pp_genprot_build` was on `cm`)
# bolds inconsistently figure to figure.  `\boldsymbol` works under both but
# is a per-STRING LaTeX edit: it cannot reach a tick label, a legend entry
# or a colourbar tick, because matplotlib builds those strings itself.
#
# So the weight is taken from the FACES instead, which is fontset- and
# call-site-independent: `mathtext.fontset` is set to 'custom' with the
# DejaVu Serif Bold / Bold-Italic faces in every slot -- the same family the
# suite already uses for math (`mathtext.fontset='dejavuserif'`), one weight
# up.  This is exactly what `pp_rollout_diagram.py` does; that figure was
# bolded first and this block is its rule, lifted to the one module both
# figure engines import (L009), so `analysis/paper_plots` and
# `analysis/final_rollout` cannot drift apart on it.
#
# THE FOUR *weight* KEYS ARE NOT REDUNDANT.  `axes.labelweight`,
# `axes.titleweight` and `figure.titleweight` default to 'normal' and
# OVERRIDE `font.weight` for exactly the strings a reader looks at first.
# Setting `font.weight` alone leaves every axis name and panel title light.
# Tick labels, legend entries and colourbar labels carry no weight rcParam
# of their own and follow `font.weight`.
#
# GLYPH LOSS.  A bold face is a SMALLER character set than its regular:
# DejaVuSerif-Bold has no U+1D7D9, so `\mathbb{1}` renders as an EMPTY BOX
# rather than an error.  `glyph_guard()` below turns matplotlib's
# substitution log line into an exception, so a missing glyph stops a build
# instead of shipping in ink.  Swept 2026-08-16 over every `\command` used
# anywhere in `analysis/paper_plots`: `\mathbb` is the ONLY loss, and no
# figure in this paper draws it.  `\mathcal` has no bold script face in the
# tree and draws bold italic instead -- a substitution, not a loss.
BOLD_RC = {
    'font.weight': 'bold',
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'figure.titleweight': 'bold',
    'mathtext.fontset': 'custom',
    'mathtext.default': 'it',
    'mathtext.rm': 'DejaVu Serif:bold',
    'mathtext.it': 'DejaVu Serif:italic:bold',
    'mathtext.bf': 'DejaVu Serif:bold',
    'mathtext.cal': 'DejaVu Serif:italic:bold',
    'mathtext.sf': 'DejaVu Sans:bold',
    'mathtext.tt': 'DejaVu Sans Mono',
}


def apply_bold():
    """Put the whole canvas -- prose AND math -- one weight up, globally.

    Producers that build their own rcParams block call this AFTER it, so
    the weight keys cannot be clobbered by a size-only update."""
    import matplotlib
    matplotlib.rcParams.update(BOLD_RC)
    return dict(BOLD_RC)


class _GlyphGuard:
    """Context manager: a missing glyph RAISES instead of drawing a box.

    mathtext is parsed at DRAW time, so this must wrap `savefig`, not only
    the text calls -- guarding the text calls alone catches nothing."""

    def __enter__(self):
        import logging

        class _H(logging.Handler):
            def emit(self, record):
                m = record.getMessage()
                if 'does not have a glyph' in m or 'dummy symbol' in m:
                    raise RuntimeError(
                        'missing glyph in the bold mathtext faces: ' + m)

        self._h = _H()
        for nm in ('matplotlib', 'matplotlib.mathtext', 'matplotlib.font_manager'):
            logging.getLogger(nm).addHandler(self._h)
        return self

    def __exit__(self, *exc):
        import logging
        for nm in ('matplotlib', 'matplotlib.mathtext', 'matplotlib.font_manager'):
            logging.getLogger(nm).removeHandler(self._h)
        return False


def glyph_guard():
    return _GlyphGuard()
