"""pp_style.py -- ONE place where every paper-figure convention lives.

Binding convention sources, in precedence order:
  1. docs/paper_evaluation_protocol.md  (section 3.0 global conventions.
     Its symbol/marker mapping from [KPC24] / [PC21] / [SM23] is NO LONGER
     drawn: Sanaa ruled arm curves to be lines only on 2026-08-07, and
     `arm_palette` is where that is set for both figure engines.)
  2. rollout_diags/PLOT_CONVENTIONS.md  (locked 2026-08-05: valid-zeroed
     windowing statement, ring-index axis with physical k, symlog with a
     STATED linthresh, truth dashed black on spectral artifacts, fixed
     palette, trapezoid time integrals)
  3. CLAUDE.md project rules (aspect-preserving centered fit, mathtext
     \\frac never \\tfrac).  Its "cmap='seismic' for signed fields" line is
     SUPERSEDED by Sanaa's 2026-08-12 ruling: signed FLOW/FIELD quantities
     use bwr (CMAP_FIELD); seismic (CMAP_ERROR) is reserved for maps whose
     value IS an error.  See the CMAP_FIELD/CMAP_ERROR block below.

Sanaa's canvas rules (2026-08-05 review, batch 1 -- binding for EVERY figure
in the suite, implemented here so no individual figure can drift):
  G1  the figure CODE (A1, B7, ...) lives in the FILENAME, never in a title.
      strip_code() is applied to the suptitle and to every axes title inside
      save(), so a future figure that writes 'B7 ...' is cleaned mechanically.
  G2  the on-canvas caption block is GONE. The only retained on-canvas note
      is the bulleted averaging statement (notes_block()). The population
      statement L001 requires still exists -- it moves to the PNG metadata,
      to RECORDS and hence to _manifest.csv / README_POPULATIONS.md.
  G3  arm set for paper figures and table rows: fDNS / Smagorinsky /
      LES (no model) / LES-GPNN -- PAPER_ARMS + paper_arms(). Truth is
      labelled 'fDNS' and nothing else (never also 'filtered truth').
  G4  regions are named by their MATHEMATICAL interval with the run's own
      bounds -- region_label(); never 'formation' / 'near wake' / 'rest'.
  G5  quantities in titles and axis labels are latexified.
  G7  PHYSICS ON THE CANVAS, PLUMBING IN THE COMPANION RECORDS. Identities,
      quantities and verdicts a reader needs stay on the figure, in paper
      form; provenance counts, accumulator agreements, mask bookkeeping and
      run identifiers go to _manifest.csv / README_POPULATIONS.md /
      NOTATION.md and the PNG metadata. Standing authority to apply this
      wherever the distinction arises (Sanaa, 2026-08-05, ruling on B7) --
      it is not a per-figure question.
  G6  MATHEMATICAL/PAPER NOTATION ONLY on the canvas: no code-derived
      names, no snake_case, no internal jargon anywhere a reader can
      see -- symbols come from SYMBOLS, arm names from LABELS, and
      assert_paper_notation() refuses to save a figure that breaks it.
      (Sanaa order 2026-08-05, batch-1 ruling 4.)

Sanaa's 2026-08-06 review (PLOT_COMMENTS_2026-08-06.md) adds five GLOBAL
rules.  All five are implemented HERE, once, so no figure can drift:
  H1  EVERY script takes ANY ensemble member.  Nothing is hard-coded to
      one member: the member name travels on the Case (member_of()) and
      every geometry/scale constant is read from the run.
  H2  NON-DIMENSIONAL AXES, ONE CONVENTION (CONVENTIONS.md section 3):
      time (t - t0)/T_shed, streamwise (x - x_c)/D, Pi* = Pi D^2/U^2,
      omega* = omega D/U, psi* = psi/(U D), u* = u/U (+1 if rotational).
      tau(), nd_pi(), nd_omega(), nd_psi(), nd_u() are the ONLY converters.
  H3  NO OVERBAR ON Pi.  Pi denotes the closure; the overbar belongs to
      omega and psi alone.  assert_no_pi_overbar() refuses a figure that
      draws one.
  H4  NO 'each panel: ...' BLURB AND NO DESCRIPTIVE CAPTION ON THE CANVAS.
      subtitle() and notes_block() RECORD their text; they no longer draw.
      Captions are written in LaTeX by Sanaa, from the manifest.
  H5  MODEL SET = Smagorinsky / LES (no model) / fDNS / LES-GPNN, as
      SUBPLOTS, each labelled 'm: <model name>' -- panel_models() and
      model_panel_label().  Field panels get a colourbar the same physical
      size as the plot (colorbar_same_size) and interpolation='gaussian'.

Lessons enforced here so no individual figure has to remember them:
  L001  every figure records an explicit population string -> save(population=)
        (recorded, not drawn -- see G2)
  L013  every spectral artifact states its windowing convention -> WINDOWING
  L016  no scalar is formatted without an np.isfinite guard  -> fmt()/guard()
  L003  helpers never silently drop non-finite rows; they count and report

Nothing in this module computes physics.  It only styles, labels and
guards.  Physics comes from the run's own stored artifacts (L004).
"""
from __future__ import annotations

import os
import re
import textwrap
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import (FuncFormatter, NullLocator,  # noqa: E402
                               SymmetricalLogLocator)

# --------------------------------------------------------------------------
# 0. rcParams -- paper grade
# --------------------------------------------------------------------------
# ONE font family and ONE size ladder for the whole suite (Sanaa 2026-08-06):
#   suptitle 13 > panel title 10.5 > axis label 10 > tick 8.8 > legend 8.5.
# No figure sets its own sizes; a figure that needs a size changes it HERE.
FS_SUPTITLE = 13.0
FS_TITLE = 10.5
FS_LABEL = 10.0
FS_TICK = 8.8
FS_LEGEND = 8.5
FS_ANNOT = 8.0

# B4 SLIDE-SCALE TYPE (advisor note on deck v3_pl slides 20-24, 2026-09-23:
# "x and y labels of plots are still too small, especially for the plots to
# the right ... (see x label that is key)").  B4 is drawn on a 10.5 in wide
# canvas and PLACED on the slide at ~5.6 in, a 0.535 reduction, so the
# ladder's 10 pt axis label landed at ~5.4 pt on the slide (measured on the
# deck image: 3426 px at 330 dpi = 10.38 in, placed 5.58-5.64 in).  These
# sizes are chosen for >= 16 pt AT THE PLACED SIZE for the axis names
# (30 x 0.535 = 16.1 pt), ~12.3 pt ticks (23) and ~13 pt legend.  The y names are
# 24 -> 12.8 pt, the most a ROW can carry: a rotated label cannot be longer
# than its row (~245 pt here), and even split onto 2-3 lines the
# irreducible chunk <(ubar-<ubar>_t)^2>_t is ~12 glyphs.  B4 only; every
# other figure keeps the ladder above.
# B9 (deck slides 14-18): a ~8.8 in canvas placed at ~5.5 in (~0.62), so
# 12 pt placed needs >= 19.5 pt native.  Ticks, axis names and colourbar
# text clear it; the three-line panel TITLES cannot at their current content
# (a line is ~45 glyphs against a ~330 pt panel), so they go as large as the
# panel width allows -- see the delivery report.
FS_B9_TICK = 20.5
FS_B9_AXLABEL = 21.0
FS_B9_TITLE = 11.0
FS_B4_AXLABEL = 30.0
FS_B4_YLABEL = 24.0
FS_B4_TITLE = 25.0
FS_B4_TICK = 23.0
FS_B4_LEGEND = 24.0
B4_LEGEND_NCOL = 2      # four entries at FS_B4_LEGEND overrun the canvas on one row

RC = {
    'figure.dpi': 120,
    'savefig.dpi': 330,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'savefig.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': FS_LABEL,
    'axes.titlesize': FS_TITLE,
    'axes.labelsize': FS_LABEL,
    'figure.titlesize': FS_SUPTITLE,
    'axes.linewidth': 0.8,
    'axes.grid': False,
    # no floating 1e-3 offset text hanging off an axis corner
    'axes.formatter.useoffset': False,
    'axes.formatter.limits': (-3, 4),
    'xtick.labelsize': FS_TICK,
    'ytick.labelsize': FS_TICK,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'legend.fontsize': FS_LEGEND,
    'legend.frameon': False,
    'lines.linewidth': 1.2,
    'figure.autolayout': False,
    'image.interpolation': 'gaussian',
}

# BOLD TYPE EVERYWHERE (Sanaa, 2026-08-16: "all of the texts of the figures
# of the paper in bold font").  The rule is defined ONCE, in `arm_palette`
# -- the single module both figure engines import (L009) -- and is folded
# into RC here so every figure that calls apply_style() inherits it without
# an edit.  It is NOT just `font.weight`: mathtext has no weight axis, so
# the bold DejaVu Serif faces are installed in every mathtext slot, and the
# three *weight rcParams that override font.weight for axis names and
# titles are set explicitly.  Read the block in `arm_palette` before
# changing anything here -- in particular why a `$...$` label would
# otherwise silently stay light.
import arm_palette as _AP                                        # noqa: E402

BOLD_RC = _AP.BOLD_RC
apply_bold = _AP.apply_bold
glyph_guard = _AP.glyph_guard
RC.update(BOLD_RC)


def apply_style() -> None:
    matplotlib.rcParams.update(RC)


# --------------------------------------------------------------------------
# 1. Palette and symbols  (protocol 3.0 + PLOT_CONVENTIONS locked palette)
# --------------------------------------------------------------------------
# AMBIGUITY RESOLVED (documented in the delivery report): the protocol names
# the tandem verification arms (raw / ylp75) while PLOT_CONVENTIONS names the
# NN model cases (case1..4, v3r, v4).  Two disjoint families.  Arm colours
# follow the SHIPPED tandem producer (e4/tandem_stats_figs.py) so new figures
# overlay on the ones Sanaa has already read; model-case colours follow the
# locked convention list.  'none' is grey and truth is black in BOTH families,
# which is the only overlap that matters.  No figure mixes the two families.
import arm_palette as _AP          # noqa: E402  (THE one arm palette)

PALETTE = {
    # --- verification arms (shipped tandem producer) ---
    'truth': 'k',
    # the UNFILTERED fine field. It is not a model and not an arm of a
    # coarse run: it is the resolved reference the filtered truth is a
    # filtered copy of, and it lives on its own (finer) grid.
    'dns': 'tab:blue',
    'none': '0.45',
    'smag': 'tab:green',
    'raw': 'tab:blue',
    'ylp75': 'tab:red',
    'pres': 'tab:olive',
    'nn': 'tab:purple',
    'twin': '0.15',
    'twin_coarse': '0.55',
    # --- NN model cases (PLOT_CONVENTIONS, locked 2026-08-05) ---
    'case1': 'tab:blue', 'deploy': 'tab:blue',
    'case2': 'tab:green', 'jac32': 'tab:green',
    'case3': 'tab:orange',
    'case4': 'tab:cyan',
    'baseline': 'tab:red',
    'v3r': 'tab:purple',
    'v4': 'tab:brown',
}
# SANAA'S ARM COLOUR RULING, 2026-08-07 -- applied from the ONE definition
# (arm_palette), never as literals here.  fDNS bold black, SMAG purple,
# LES dashed red, LES-CNN green, DNS steel-blue dashed.  It overwrites the
# five paper-arm entries above and leaves the campaign-scaffolding keys
# alone; those never share a canvas with the paper arms.
PALETTE.update(_AP.COLOR_BY_KEY)

# PROFILE FIGURES ARE LINES, NOT SYMBOLS (Sanaa, 2026-08-07, second ruling:
# "I don't want cross or circles ... everything just a line no dots").  The
# protocol 3.0 symbol convention -- truth = black FILLED circles, no-model =
# OPEN circles, DSM/Smagorinsky = PLUS markers -- is therefore no longer
# drawn on any arm curve, here or in `analysis/final_rollout`.
#
# THE DECISION LIVES IN `arm_palette`, NOT HERE (L009).  This table is now
# nothing but that module's spec plus the two z-orders the profile figures
# need, so a marker cannot come back on one engine and not the other, and a
# `profile=True` curve and a `profile=False` curve of the same arm are the
# same line.  The CVD consequence -- SMAG and LES-CNN lost the protocol
# symbols that were their second cue -- was measured and answered THERE
# too, with a dash-dot on SMAG; see `arm_palette`'s VERIFICATION block and
# FINAL_ROLLOUT_PROVENANCE H3/H4.
PROFILE_STYLE = {k: dict(v) for k, v in _AP.by_key.items()}
# fDNS above every model curve: on a verification arm a model can coincide
# with truth exactly, and truth must stay visible rather than be painted
# over by whichever curve is drawn last.  DNS sits under fDNS for the same
# reason -- the two are meant to lie on each other in set 03.
PROFILE_STYLE['truth'].update(zorder=3)
PROFILE_STYLE['dns'].update(zorder=2)
DEFAULT_PROFILE_STYLE = dict(ls='-', lw=1.3, marker='none')

# G3 (Sanaa 2026-08-05): the paper's arm set is exactly these four, in this
# order, everywhere -- figures, legends and table rows.  Truth is 'fDNS' and
# ONLY 'fDNS' ("filtered truth (fDNS)" said the same thing twice).
PAPER_ARMS = ('truth', 'none', 'smag', 'nn')

# H5 (Sanaa 2026-08-06): where several models are shown they are SUBPLOTS,
# in THIS order, each panel labelled 'm: <model name>'.
PANEL_MODELS = ('smag', 'none', 'truth', 'nn')

# H6 (Sanaa 2026-08-06): ONE configurable display label for the closure
# curve/field a single-model run carries.  THIS IS THE ONLY PLACE IT IS
# DEFINED -- change this string (or call set_display_label) and every
# title, legend, model-subplot label and table row follows.  Campaign
# scaffolding vocabulary is not paper language and never reaches a
# reader (BANNED, enforced at save()).
DISPLAY_LABEL = 'LES-CNN'

# THE BOOBY TRAP THIS FLAG CLOSES (2026-08-07).  `LABELS['raw']` resolves to
# DISPLAY_LABEL, whose module default names ONE particular closure.  Every
# single-model run loads into the 'raw' slot, so a run carrying a DIFFERENT
# closure -- the injected reference commutator, a Smagorinsky arm, anything --
# rendered silently captioned as that one unless the caller happened to pass
# --display-label.  A wrong arm name on a paper figure is not recoverable by a
# reader, and it already cost one figure set its labelling (see the long
# rollout companion record, section 1).
#
# So the default is now INERT: until set_display_label() is called with a
# non-empty name, asking for the label or the style of a single-model slot
# RAISES.  Silence is no longer an option; the caller must say what the curve
# is.  Nothing else changes -- the four named paper arms (fDNS / LES (no
# model) / Smagorinsky / LES-GPNN) have fixed labels and are unaffected.
_DISPLAY_LABEL_SET = False
SINGLE_MODEL_SLOTS = ('raw', 'ylp75')

# CONVENTIONS.md section 8 (Sanaa, 2026-08-07): every FIELD panel in the
# suite is drawn at 3 T_shed after the start of the averaging window --
# never "the last stored frame", which is a different physical time in
# every run and makes two members' field panels incomparable.
FIELD_SNAPSHOT_PERIODS = 3.0

# TOKENS, 2026-08-07 (Sanaa, final).  The on-canvas vocabulary is exactly
# fDNS / DNS / LES / SMAG / LES-CNN and nothing else -- no English
# descriptors ('(no model)' was one), no expanded model names.  These are
# the same five tokens the delivered rollout sets carry
# (analysis/final_rollout/fr_core.ARM_STEM), so a reader moving between the
# two folders meets one naming system.  Changing a token here changes it
# everywhere: legends, titles, subplot labels, table rows (L009).
# SANAA 2026-08-12 RELABELING: the reader-facing names for the no-model and
# Smagorinsky arms are 'LES-NM' and 'LES-SMAG, C_s=<the run's own value>'.
# They are SERVED BY `arm_palette.display` (the L009 single source shared
# with analysis/final_rollout) -- `label_for` below consults it at call
# time, so a loader that registers the member's verified C_s
# (arm_palette.set_smag_cs, called by pp_abcd.load_abcd from the SMAG
# bundle's own meta) changes every legend/title/table row at once.  The
# entries here keep the INTERNAL tokens for the non-display consumers
# (filenames key off 'nn' -> 'LES-CNN', unchanged).
LABELS = {
    # --- the paper model set (G3) ---
    'truth': 'fDNS',
    'dns': 'DNS',
    'none': 'LES',
    'smag': 'SMAG',
    'nn': 'LES-CNN',
    # --- single-model verification runs: they carry ONE closure field and
    # it is displayed under DISPLAY_LABEL (H6).  They are excluded from the
    # four-model paper figures by paper_arms().
    'raw': DISPLAY_LABEL,
    'ylp75': DISPLAY_LABEL + r', $y$-tapered',
    'twin': 'intrinsic pair',
    'twin_coarse': 'coarse intrinsic pair',
}


def set_display_label(name):
    """H6: retarget the one configurable display label at run time.

    Calling this with a non-empty name is what ARMS the single-model slots
    (see _DISPLAY_LABEL_SET above). Calling it with nothing leaves them
    inert, so a caller that forgot gets an exception instead of somebody
    else's closure name on its figures."""
    global DISPLAY_LABEL, _DISPLAY_LABEL_SET
    if not name:
        return DISPLAY_LABEL
    DISPLAY_LABEL = str(name)
    _DISPLAY_LABEL_SET = True
    LABELS['raw'] = DISPLAY_LABEL
    LABELS['ylp75'] = DISPLAY_LABEL + r', $y$-tapered'
    return DISPLAY_LABEL


def paper_arms(available, include_truth=True):
    """The G3 arm set, canonical order, restricted to what a run has.

    `available` is any container of arm names (Case.arms, a dict, a list).
    Verification arms (raw/ylp75/twin/...) are dropped: they certify the rig,
    they are not models, and Sanaa's rule is that a paper figure shows fDNS,
    Smagorinsky, LES (no model) and LES-GPNN -- nothing else."""
    out = [a for a in PAPER_ARMS if a != 'truth' and a in available]
    if not out:
        # A verification run carries no model arm at all. Filtering it to
        # nothing would leave an empty figure (A5 asked matplotlib for zero
        # columns and crashed), so such a case shows what it does have --
        # its own injected closure against fDNS, which is exactly the
        # comparison a verification artifact exists to make.
        out = [a for a in available if a != 'truth']
    return (['truth'] if include_truth else []) + out


def panel_models(available, include_truth=True):
    """H5: the SUBPLOT model set, in Sanaa's order (Smagorinsky, LES,
    fDNS, LES-GPNN), restricted to what this run actually has.

    A verification run carries none of the four named models; rather than
    render an empty grid it shows the model it does have, in the same slot,
    exactly as paper_arms() does -- an empty figure taught nobody anything
    and A5 once crashed asking matplotlib for zero columns."""
    avail = list(available)
    models = [a for a in PANEL_MODELS if a != 'truth' and a in avail]
    if not models:
        models = [a for a in avail if a != 'truth']
    out = []
    for a in PANEL_MODELS:
        if a == 'truth':
            if include_truth and 'truth' in avail:
                out.append('truth')
        elif a in models:
            out.append(a)
    out += [a for a in models if a not in out]
    return out


def model_panel_label(arm):
    """H5: every subplot in a multi-model grid is labelled 'm: <name>'."""
    return f'm: {label_for(arm)}'


# --------------------------------------------------------------------------
# 1b. SYMBOLS -- the suite's notation, in ONE place (G6)
# --------------------------------------------------------------------------
# Sanaa order 2026-08-05: every title, axis label, legend entry, table header,
# annotation and panel caption is in MATHEMATICAL / PAPER form.  No English
# prose descriptions of quantities, and no code-derived names anywhere a
# reader can see them.  Where a quantity has no standard symbol one is DEFINED
# here and used suite-wide, so the notation cannot drift between figures.
#
#   key -> (latex symbol, what it means, the code key it corresponds to)
#
# The third column exists only for internal traceability; it is exported to
# NOTATION.md next to the figures and NEVER drawn on one.
SYMBOLS = {
    # --- fields -----------------------------------------------------------
    'omega':      (r'$\bar\omega$', 'filtered vorticity', 'om / s_om'),
    'psi':        (r'$\bar\psi$', 'filtered streamfunction', 'psi'),
    'u':          (r'$\bar u$', 'filtered streamwise velocity', 's_u'),
    'v':          (r'$\bar v$', 'filtered cross-stream velocity', 's_v'),
    # H3 (Sanaa 2026-08-06): NO OVERBAR ON Pi, ever. Pi IS the closure; the
    # overbar is reserved for the filtered state variables omega and psi.
    # The time average is carried by the angle brackets, not by a bar.
    'Pi':         (r'$\Pi$', 'sub-grid forcing (closure term)', 'pi / p0'),
    'Pi_pred':    (r'$\hat\Pi$', 'modelled sub-grid forcing', 'pi_pred'),
    # SANAA 2026-08-12: no star superscript on any variable, anywhere.  The
    # *_star KEYS stay (internal traceability names for the non-dimensional
    # quantities); the DRAWN symbols are the plain ones.  Which quantities
    # are non-dimensionalised, and how, stays stated in the meaning column
    # and in ND_STATEMENT -- only the decoration leaves the canvas.
    'Pi_star':    (r'$\Pi$', 'non-dimensional sub-grid forcing, '
                   'Pi D^2 / U^2', '-'),
    'omega_star': (r'$\bar\omega$',
                   'non-dimensional filtered vorticity, omega D / U', '-'),
    'psi_star':   (r'$\bar\psi$',
                   'non-dimensional filtered streamfunction, psi/(U D)', '-'),
    'u_star':     (r'$\bar u$',
                   'non-dimensional filtered streamwise velocity, u/U', '-'),
    # --- transfer / dissipation -------------------------------------------
    'omPi':       (r'$\langle \bar\omega,\, \Pi \rangle$',
                   'enstrophy transfer density', 'omPi'),
    'negpsiPi':   (r'$-\langle \bar\psi,\, \Pi \rangle$',
                   'energy transfer density', 'negpsiPi'),
    'eps':        (r'$\langle \varepsilon_{\mathrm{SGS}} \rangle$',
                   'sub-grid dissipation, -omega*Pi', 's_epsZ'),
    'eps_neg':    (r'$\langle \varepsilon^{\,-}_{\mathrm{SGS}} \rangle$',
                   'backscatter part of the dissipation', 's_epsZ_neg'),
    # --- spectra ----------------------------------------------------------
    'k':          (r'$k$', 'ring wavenumber index', 'k_idx'),
    'kphys':      (r'$k_{\mathrm{phys}}$', 'physical wavenumber 2 pi k / L',
                   'k_phys'),
    'E':          (r'$E(k)$', 'energy spectrum', 's_E'),
    'Z':          (r'$Z(k)$', 'enstrophy spectrum', 's_Z'),
    'T_Z':        (r'$T_Z(k)$', 'enstrophy transfer spectrum', 'T_Z'),
    'T_E':        (r'$T_E(k)$', 'energy transfer spectrum', 'T_E'),
    'S_Pi':       (r'$S_\Pi(k)$', 'shell spectrum of the sub-grid forcing',
                   'spec_every10'),
    'k_nyq':      (r'$k_{\mathrm{Nyq}}$', 'Nyquist ring', 'k_nyq'),
    'k_cut':      (r'$k_{\mathrm{cut}}$', 'de-aliasing cut', 'k_dealias'),
    # --- scores and errors -------------------------------------------------
    'rho':        (r'$\rho$', 'correlation with the reference', 'corr'),
    'rho_band':   (r'$\rho_k$', 'correlation restricted to a ring band',
                   'corr_k25 / corr_k50 / corr_k100'),
    'rho_anom':   (r"$\rho'$", 'correlation of the fluctuation about the '
                   'time mean', 'corr_anom'),
    'L2':         (r'$\epsilon(t)$',
                   'normalised L2 tracking error', 'rel / rel_l2'),
    'L1':         (r'$\mathcal{E}_1$', 'normalised L1 error of a time-mean '
                   'field', 'l1'),
    'R_sign':     (r'$R_{\mathrm{sign}}$',
                   'fraction of frames carrying the sign of the time '
                   'integral', '-'),
    'w_lobe':     (r'$w_{\mathrm{lobe}}$',
                   'share of the total |truth| carried by a k-lobe', 'share'),
    'f_band':     (r'$w_k$', 'share of the enstrophy carried by a ring band',
                   'bandfrac / zb_ratio'),
    # --- geometry, forces, time -------------------------------------------
    'xD':         (r'$x/D_{\chi}$',
                   'streamwise coordinate in area-equivalent obstacle '
                   'diameters', 'x_over_D'),
    'yD':         (r'$(y - y_c)/D_{\chi}$',
                   'cross-stream coordinate in area-equivalent obstacle '
                   'diameters', 'y_over_D'),
    'Dchi':       (r'$D_{\chi}$', 'area-equivalent obstacle diameter, '
                   '2 sqrt(A_chi / pi) on the coarse mask', 'D'),
    'Nc':         (r'$N_c$', 'coarse grid size', 'coarse_n'),
    'CD':         (r'$C_D$', 'drag coefficient', 'Cd'),
    'CL':         (r'$C_L$', 'lift coefficient', 'Cl'),
    'St':         (r'$\mathrm{St}$', 'Strouhal number', 'St'),
    'Uinf':       (r'$U_\infty$', 'free-stream speed', 'U'),
    't':          (r'$t$', 'time', 't'),
    'tT':         (r'$(t - t_0)/T_{\mathrm{shed}}$',
                   'time in shedding periods', 't / T_shed'),
    'sigma':      (r'$\sigma$', 'input-noise level, fraction of the input '
                   'rms', 'noise_levels'),
    'n_probe':    (r'$n_p$', 'number of probes', 'probes'),
    'n_bad':      (r'$n_{\mathrm{nf}}$', 'non-finite entries encountered',
                   'nbad'),
}


def sym(key):
    """The latex symbol for a quantity (G6: one notation, one source)."""
    return SYMBOLS[key][0]


def notation_table():
    """(symbol, meaning, code key) rows for NOTATION.md -- off-figure."""
    return [(v[0], v[1], v[2]) for v in SYMBOLS.values()]


# --------------------------------------------------------------------------
# 1c. G6 machine check -- a figure cannot ship with code-derived text
# --------------------------------------------------------------------------
# Lessons retro rule: a rule that has to be REMEMBERED is a rule that drifts,
# so G6 is enforced at save() by scanning every Text artist on the finished
# canvas.  Only the NON-math part of each string is scanned: inside $...$ the
# author is already writing mathematics, where underscores are subscripts.
_MATH_SPAN = re.compile(r'\$[^$]*\$')
_SNAKE = re.compile(r'\b[A-Za-z]+_[A-Za-z0-9_]+\b')
_FILE = re.compile(r'\.(npz|npy|csv|json|py|md|pt|tgz)\b', re.I)
_LESSON = re.compile(r'\bL0\d\d\b')
# words that are ours, not the reader's: run-plumbing names and internal
# jargon that must never appear on a figure
_JARGON = re.compile(
    r'\b(arm|arms|raw|ylp75|twin|twins|none-arm|dump-pi|trapz|fft2|rfft2|'
    r'bincount|accumulator|memmap|npz|ckpt|checkpoint|valid mask|'
    r'valid-masked|valid pixels|valid-zeroed|metric_row|progress|'
    r'stats|summary|meta|config|kwargs|dataframe)\b', re.I)
_ALLOW = ('MOCK', 'FIXTURE', 'UNVERIFIED', 'DATA GAP')

# H6 (Sanaa 2026-08-06, non-negotiable): campaign scaffolding vocabulary is
# not paper language.  It may appear NOWHERE a reader can see it -- titles,
# subtitles, axis labels, legends, filenames, colourbar labels, or the
# companion records.  Lessons rule 4 (a rule that must be remembered is a
# rule that drifts): enforced mechanically, on the canvas at save() and on
# every sidecar the driver writes.  Literal identifier fields (a source
# path, a recorded commit sha) are provenance, not description, and are
# exempted EXPLICITLY by the caller -- never by weakening this pattern.
BANNED_WORDS = ('sgs only', 'sgsonly', 'sgs-only', 'exact', 'true closure',
                'r-arm', 'r arm', 'perfect', 'hybrid', 'arm')
_BANNED = re.compile(
    r'(?<![\w])(?:sgs[ _-]?only|exact|true[ _-]+closure|r[-_ ]arm|perfect|'
    r'hybrid|arms?)(?![\w])', re.I)


def banned_terms(text):
    """Every banned-vocabulary hit in `text` (H6). Empty list = clean."""
    if not text:
        return []
    return [m.group(0) for m in _BANNED.finditer(str(text))]


def assert_no_banned_words(fig, name=''):
    """H6 gate: refuse to save a canvas carrying campaign vocabulary."""
    import matplotlib.text as mtext
    bad = []
    for t in fig.findobj(mtext.Text):
        hits = banned_terms(t.get_text())
        if hits:
            bad.append((' '.join(t.get_text().split())[:90], hits[0]))
    if bad:
        raise ValueError(
            f'H6 banned vocabulary in {name or "figure"}:\n' + '\n'.join(
                f'    {txt!r}  <- {w!r}' for txt, w in bad))


def notation_violations(fig):
    """Every G6 breach visible on this figure, as (text, reason) pairs."""
    import matplotlib.text as mtext
    out = []
    for t in fig.findobj(mtext.Text):
        raw = t.get_text()
        if not raw or not raw.strip():
            continue
        if any(a in raw for a in _ALLOW):
            continue
        plain = _MATH_SPAN.sub(' ', raw)
        for rx, why in ((_FILE, 'file name'), (_SNAKE, 'snake_case name'),
                        (_LESSON, 'internal lesson code'),
                        (_JARGON, 'internal jargon / code name')):
            m = rx.search(plain)
            if m:
                out.append((' '.join(raw.split())[:90], f'{why}: {m.group(0)}'))
                break
    return out


def assert_paper_notation(fig, name=''):
    """G6 gate.  PP_NOTATION=report downgrades it to a printed list, which is
    how the suite-wide sweep was done; the default is a hard refusal."""
    v = notation_violations(fig)
    if not v:
        return
    msg = f'G6 notation violations in {name or "figure"}:\n' + '\n'.join(
        f'    {txt!r}  <- {why}' for txt, why in v)
    if os.environ.get('PP_NOTATION', 'strict').lower() == 'report':
        print('[G6] ' + msg)
        return
    raise ValueError(msg)


# --------------------------------------------------------------------------
# 1d. H3 machine check -- Pi never wears an overbar
# --------------------------------------------------------------------------
# Sanaa, 2026-08-06: "No dash/overbar on Pi. Pi denotes the closure. The
# overbar is only ever on omega / psi."  Lessons retro rule 4: a rule that
# has to be remembered is a rule that drifts, so it is enforced at save()
# by scanning the finished canvas for \bar\Pi / \overline{\Pi} in any of
# the forms mathtext accepts.
_PI_BAR = re.compile(r'\\(?:bar|overline)\s*(?:\{\s*)?\\Pi\b')


def pi_overbar_violations(fig):
    import matplotlib.text as mtext
    out = []
    for t in fig.findobj(mtext.Text):
        s = t.get_text() or ''
        if _PI_BAR.search(s):
            out.append(' '.join(s.split())[:90])
    return out


def assert_no_pi_overbar(fig, name=''):
    v = pi_overbar_violations(fig)
    if not v:
        return
    msg = (f'H3 violation in {name or "figure"} -- Pi is the closure and '
           f'never carries an overbar:\n' + '\n'.join(f'    {t!r}' for t in v))
    if os.environ.get('PP_NOTATION', 'strict').lower() == 'report':
        print('[H3] ' + msg)
        return
    raise ValueError(msg)


# --------------------------------------------------------------------------
# 1e. H1/H2 -- the member, and the ONE non-dimensionalisation
# --------------------------------------------------------------------------
# CONVENTIONS.md section 3, verbatim and in one place:
#
#     Pi*    = Pi * D^2 / U(t)^2        omega* = omega * D / U(t)
#     u*     = u / U(t) + 1             psi*   = psi / (U(t) D)
#
# U comes from the member's own inlet record and D from its own coarse
# obstacle mask -- never a constant written into a diagnostic (L011), which
# is also what lets every script take ANY ensemble member (H1).
def member_of(case):
    """The ensemble member this Case belongs to, as the run recorded it.

    Returns '' when the run did not record one, so a caller can say
    'member not recorded' rather than print someone else's name (L014)."""
    m = getattr(case, 'meta', None) or {}
    for k in ('member_name', 'member', 'run_member'):
        v = m.get(k)
        if v:
            v = str(v)
            # a member is often stored as a PATH to the member directory;
            # the paper wants its name, not the machine it was staged on
            return v.replace('\\', '/').rstrip('/').split('/')[-1]
    return ''


def U_ref(case):
    """The member's reference speed U, from the run's own inlet record."""
    u = getattr(case, 'U_ref', None)
    try:
        u = float(u)
    except (TypeError, ValueError):
        return np.nan
    return u if np.isfinite(u) and u != 0 else np.nan


def T_shed(case):
    try:
        T = float((getattr(case, 'meta', None) or {}).get('T_shed'))
    except (TypeError, ValueError):
        return np.nan
    return T if np.isfinite(T) and T > 0 else np.nan


_TAU_ORIGIN_WARNED = set()


def _tau_origin(case, t):
    """The ZERO of every tau axis: the RUN'S `t_start`, not the series' own
    first sample.

    CORRECTED 2026-08-07, and the correction is load-bearing.  This used to
    return `t[0]`, i.e. each series was normalised to ITSELF.  Two things
    followed, both wrong and both measured on all three delivered members:

      * `x = 0` was the first METRIC ROW, not `t_start`.  The rig scores a
        row only where a stored product frame exists, so the first row sits
        one product frame after the start -- 0.0908 `T_shed` on FPC-const,
        0.0714 on cape, 0.0482 on the submarine.  The `rho(t_0) = 1`
        anchor was therefore drawn at the abscissa of a sample whose value
        is 0.77, which is exactly what made the curves look as though they
        began somewhere else.
      * arms with different frame sets were drawn on DIFFERENT CLOCKS.  On
        FPC-const the lockstep arm's first row is `t = 46.34` against the
        reference arms' `45.36`, so it was shifted left by 0.42 `T_shed`
        relative to curves it shares an axes with.

    The label has always read `(t - t_0)/T_shed`, and `t_0` means `t_start`
    everywhere else in this campaign -- CONVENTIONS 3b, `fr_core`, and
    `pp_c2c4`, which independently computes `(t - G['t_start'])/T_s` for
    the delivered C2/C4.  Two implementations of one axis disagreed by one
    product frame (L009); this is the one that was wrong.

    Fallback, stated rather than silent (L010): a case that records no
    usable `t_start`, or records one AFTER the series begins (so the key
    does not describe this series), keeps the old `t[0]` origin and says so
    once on stdout.
    """
    meta = getattr(case, 'meta', None) or {}
    try:
        ts = float(meta.get('t_start'))
    except (TypeError, ValueError):
        ts = None
    if ts is None or not np.isfinite(ts):
        return float(t[0])
    if ts > float(t[0]) + 1e-9:
        key = (round(ts, 9), round(float(t[0]), 9))
        if key not in _TAU_ORIGIN_WARNED:
            _TAU_ORIGIN_WARNED.add(key)
            print('[pp_style.tau] recorded t_start %.6g is AFTER the first '
                  'sample %.6g; using the first sample as the axis origin '
                  'for this series' % (ts, float(t[0])))
        return float(t[0])
    return ts


def tau(case, t):
    """H2 time axis: (t - t_start) / T_shed, from the run's own `t_start`.

    A run that did not record T_shed keeps t - t_start (raw time units)
    rather than dividing by a borrowed period -- and tau_label() then says
    so, so the axis label never claims a normalisation that was not
    applied.  The ORIGIN is chosen by `_tau_origin`; read it before
    changing anything here."""
    t = np.asarray(t, dtype=float)
    if t.size == 0:
        return t
    T = T_shed(case)
    t0 = _tau_origin(case, t)
    return (t - t0) / T if np.isfinite(T) else (t - t0)


def tau_label(case):
    return (r'$(t - t_0) \, / \, T_{\mathrm{shed}}$' if np.isfinite(T_shed(case))
            else r'$t - t_0$   ($T_{\mathrm{shed}}$ not recorded)')


def nd_pi(case, Pi):
    """Pi* = Pi D^2 / U^2 (CONVENTIONS section 3)."""
    U = U_ref(case)
    return np.asarray(Pi, dtype=float) * (case.D ** 2) / U ** 2


def nd_omega(case, om):
    """omega* = omega D / U."""
    return np.asarray(om, dtype=float) * case.D / U_ref(case)


def nd_psi(case, psi):
    """psi* = psi / (U D)."""
    return np.asarray(psi, dtype=float) / (U_ref(case) * case.D)


def nd_u(case, u):
    """u* = u/U, plus 1 when the stored field is ROTATIONAL.

    The rigs differ and the difference is a whole free stream: the R-arm
    recorder stores mean-free (rotational) moment maps with U(t) beside
    them, while the tandem accumulator stores the total.  Which one this
    run stored is READ from the run (meta['u_rotational']), never assumed
    -- guessing it wrong offsets every velocity profile by U."""
    rot = bool((getattr(case, 'meta', None) or {}).get('u_rotational'))
    return np.asarray(u, dtype=float) / U_ref(case) + (1.0 if rot else 0.0)


def nd_omPi(case, q):
    """omega* Pi* -- the enstrophy transfer density in the same units."""
    U = U_ref(case)
    return np.asarray(q, dtype=float) * (case.D ** 3) / U ** 3


def nd_negpsiPi(case, q):
    """psi* Pi* -- the energy transfer density in the same units."""
    U = U_ref(case)
    return np.asarray(q, dtype=float) * case.D / U ** 3


# --------------------------------------------------------------------------
# Pi CONVENTION MISMATCH -- the largest open defect in the a-priori set
# --------------------------------------------------------------------------
# Found 2026-08-06 while auditing Sanaa's "x100 amplitude ratios". It is
# not x100, it is x1e4-1e5, and it is a UNITS mismatch, not a model error.
#
# The recorder's own meta.json says so in as many words:
#   arm   : "p_n injected per-step residual through AB2+CN2 ... SOURCE
#            convention"
#   truth : "a-priori jac32_full commutator G[dealias_f(J_fine_rot)]
#            - J32(omega_bar) ... PRODUCT convention"
# A per-step SOURCE is a rate; the commutator is not. Measured on the
# shipped run over the valid population: mean|Pi| is 6.92e+02 on the model
# side against 2.12e-02 on the reference side, a factor 3.27e+04 (rms
# factor 8.97e+03), and sum|T_Z| differs by 1.09e+05. For scale, 1/dt is
# 4.00e+03 at this run's dt.
#
# CONSEQUENCE: every figure that puts the model Pi and the reference Pi on
# one axis or in one ratio -- the Pi profile, the transfer spectra, the
# dissipation/backscatter split, the 1:1 Pi scatter -- is comparing two
# different units, and its "model is 1e5 too large" reading is an artefact
# of that, not a result. NOTHING IS RESCALED HERE: the conversion belongs
# to the producer, and inventing one in a diagnostic is precisely the
# L002 error ("the fitted constant defines the units of whatever inverts
# it"). The figures state the mismatch instead of hiding or guessing it.
PI_CONVENTION_NOTE = (
    'CONVENTION MISMATCH -- READ BEFORE INTERPRETING THIS FIGURE '
    '(found 2026-08-06). The model Pi and the reference Pi on this figure '
    'are NOT in the same units, and the run says so itself: its meta '
    'records the model side as the injected per-step residual in the '
    'SOURCE convention and the reference side as the a-priori commutator '
    'G[dealias_f(J_fine_rot)] - J32(omega_bar) in the PRODUCT convention. '
    'A per-step source is a rate; the commutator is not. Measured over the '
    'valid population of this run, mean|Pi| is 6.92e+02 on the model side '
    'against 2.12e-02 on the reference side -- a factor 3.27e+04 (rms '
    'factor 8.97e+03) -- and sum|T_Z| differs by 1.09e+05; 1/dt is 4.00e+03 '
    'here for scale. Any magnitude, ratio or 1:1 comparison between the two '
    'sides therefore reports the convention gap, NOT model error. The SHAPE '
    'of each curve and the SIGN structure of each lobe remain readable. '
    "NOTHING HAS BEEN RESCALED: the conversion factor is the producer's to "
    'state, and manufacturing one inside a diagnostic is the L002 failure '
    'this project has already paid for once. The fix belongs upstream -- '
    'either the recorder emits both legs in one convention, or it records '
    'the factor that maps between them.')


ND_STATEMENT = ('non-dimensionalisation (CONVENTIONS section 3): '
                'Pi* = Pi D^2/U^2, omega* = omega D/U, psi* = psi/(U D), '
                'u* = u/U (+1 where the run stores the rotational part), '
                'time (t - t0)/T_shed, streamwise (x - x_c)/D. U from the '
                "member's own inlet record, D from its own obstacle mask.")


# --------------------------------------------------------------------------
# 1f. Reference decorrelation rates -- READ, never hardcoded
# --------------------------------------------------------------------------
_SIGMA_CACHE = {}


def sigma_reference():
    """{'intrinsic': s, 'coarse': s} in 1/t, parsed from docs/PAPER_NUMBERS.md.

    CONVENTIONS section 7: these are drawn as REFERENCE LINES, never as
    fits, and they are pinned in that document -- so they are read from it
    rather than copied into a plotting script, where they would silently
    go stale the day the pinned numbers change (L004)."""
    if _SIGMA_CACHE:
        return dict(_SIGMA_CACHE)
    doc = Path(__file__).resolve().parents[2] / 'docs' / 'PAPER_NUMBERS.md'
    try:
        txt = doc.read_text(encoding='utf-8', errors='ignore')
    except OSError:
        return {}
    for key, pat in (('intrinsic', r'sigma_intrinsic\s*=?\s*([0-9.]+)\s*/\s*t'),
                     ('coarse', r'sigma_coarse\s*=?\s*([0-9.]+)\s*/\s*t')):
        m = re.search(pat, txt)
        if m:
            _SIGMA_CACHE[key] = float(m.group(1))
    return dict(_SIGMA_CACHE)


def measured_decorrelation(case, arms=None, level=None):
    """MEASURED decorrelation time of THIS run, on the figure's tau axis.

    Sanaa, 2026-08-06: "Use the MEASURED value from these runs, not only
    pinned constants."  This walks the run's own correlation history and
    returns the first crossing of corr = 1/e, which on the coarse
    no-closure run of this member lands at t - t0 = 2.97 = 1.00 T_shed.

    Returns [(label, tau, arm), ...] -- one entry per arm that records a
    correlation history and actually crosses.  An arm that never crosses
    contributes NOTHING rather than a floor value, because "the run never
    decorrelated" and "the run decorrelated at the last sample" are
    different statements (L010)."""
    lvl = float(np.exp(-1.0)) if level is None else float(level)
    out = []
    for a in (arms if arms is not None else list(getattr(case, 'arms', {}))):
        p = getattr(case.arms.get(a), 'prog', None) or {}
        if 'corr' not in p or 't' not in p:
            continue
        c = np.asarray(p['corr'], dtype=float)
        t = np.asarray(p['t'], dtype=float)
        g = np.isfinite(c) & np.isfinite(t)
        c, t = c[g], t[g]
        if c.size < 3 or not (c < lvl).any():
            continue
        j = int(np.argmax(c < lvl))
        if j == 0:
            t_cross = t[0]
        else:
            # linear interpolation in t across the crossing sample
            c0, c1, t0_, t1_ = c[j - 1], c[j], t[j - 1], t[j]
            w = 0.0 if c1 == c0 else (c0 - lvl) / (c0 - c1)
            t_cross = t0_ + w * (t1_ - t0_)
        # tau() is written for ARRAYS (it reads t[0] as the origin), so the
        # crossing is passed through the run's own time vector rather than
        # as a bare scalar -- a scalar silently indexed a 0-d array.
        tau_c = float(np.asarray(tau(case, np.append(t, t_cross)))[-1])
        out.append((r'measured $1/e$ crossing, ' + label_for(a),
                    tau_c, a))
    return out


def decorrelation_times(case):
    """(1/sigma) expressed on the figure's own tau axis, per reference rate.

    Returns [(label, tau_value), ...]; empty when the rates or T_shed are
    unavailable, so a figure omits the marker instead of drawing one at a
    made-up place.  These are the PINNED reference rates from
    docs/PAPER_NUMBERS.md and are labelled as such -- the measured
    crossing from this run comes from measured_decorrelation()."""
    s = sigma_reference()
    T = T_shed(case)
    if not s or not np.isfinite(T):
        return []
    out = []
    for key, tex in (('intrinsic', r'pinned $1/\sigma_i$ (reference system)'),
                     ('coarse', r'pinned $1/\sigma_c$ (model system)')):
        if key in s and s[key] > 0:
            out.append((tex, (1.0 / s[key]) / T))
    return out


def mark_decorrelation(ax, case, arms=None, y=0.02, measured=True):
    """Draw the decorrelation time on any time-series axis (Sanaa,
    2026-08-06: "Every time series -- mark the decorrelation time").

    Draws the MEASURED 1/e crossing of this run as a solid rule and the
    pinned reference rates as dotted rules, each LABELLED with which it is,
    and returns the handles so a caller can put them in its own legend.
    Silently draws nothing when neither is available."""
    # `measured=False` -- Sanaa 2026-08-07: the "measured 1/e crossing,
    # <arm> = ... T_shed" rules and their legend entries come off the time
    # series (she will tabulate those numbers herself).  The PINNED
    # reference rates stay: they are reference lines, never fits
    # (CONVENTIONS 7), and they are not a measurement of ours.
    handles = []
    for tex, tau_v, _a in (measured_decorrelation(case, arms=arms)
                           if measured else []):
        if not np.isfinite(tau_v):
            continue
        ax.axvline(tau_v, color='#8c1d40', lw=1.1, ls='-', alpha=0.85,
                   zorder=1)
        handles.append(Line2D([], [], color='#8c1d40', lw=1.1, ls='-',
                              label=f'{tex} = {tau_v:.2f} ' +
                                    r'$T_{\mathrm{shed}}$'))
    for tex, tau_v in decorrelation_times(case):
        if not np.isfinite(tau_v):
            continue
        ax.axvline(tau_v, color='0.35', lw=0.9, ls=':', alpha=0.8, zorder=1)
        handles.append(Line2D([], [], color='0.35', lw=0.9, ls=':',
                              label=f'{tex} = {tau_v:.2f} ' +
                                    r'$T_{\mathrm{shed}}$'))
    return handles


def style_for(arm: str, profile: bool = False) -> dict:
    """Line kwargs for an arm: colour, dash and weight, no marker.

    `profile=True` selects the profile table, which since Sanaa's ruling of
    2026-08-07 differs from the default only in z-order -- the protocol 3.0
    symbol convention it used to carry is gone, and every arm curve in the
    suite is a plain line."""
    _assert_display_label(arm)
    if profile and arm in PROFILE_STYLE:
        return dict(PROFILE_STYLE[arm])
    d = dict(DEFAULT_PROFILE_STYLE)
    d['color'] = PALETTE.get(arm, 'tab:gray')
    # SANAA 2026-08-07: line STYLE and WEIGHT come from the one palette
    # too, not only the colour -- 'LES dashed red' is a dash ruling as much
    # as a colour one, and 'fDNS bold' is a weight ruling.
    if arm in _AP.by_key:
        d.update(_AP.by_key[arm])
    if arm == 'truth':
        # spectral / time-series artifacts: truth = black DASHED
        # (PLOT_CONVENTIONS) -- distinct from the profile symbol convention.
        # zorder above every model curve: on a verification arm the model can
        # coincide with truth exactly, and truth must stay visible rather
        # than being painted over by whichever curve is drawn last.
        # fDNS is the REFERENCE and Sanaa ruled it BOLD BLACK SOLID
        # (2026-08-07), replacing the old black-dashed convention.  zorder
        # above every model curve: on a verification arm a model can
        # coincide with truth exactly and truth must stay visible.
        d.update(_AP.by_key['truth'])
        d.update(zorder=5)
    return d


def _assert_display_label(arm):
    if arm in SINGLE_MODEL_SLOTS and not _DISPLAY_LABEL_SET:
        raise RuntimeError(
            f'arm {arm!r} is a single-model slot: its name on the figures is '
            f'whatever set_display_label() was told, and it has not been '
            f'told. Refusing to fall back on the module default '
            f'({DISPLAY_LABEL!r}), which names one specific closure and '
            f'would caption this run as that one. Pass --display-label '
            f'"<the closure this run injected>" (make_paper_plots) or call '
            f'pp_style.set_display_label(...) before rendering.')


def label_for(arm: str) -> str:
    _assert_display_label(arm)
    # Sanaa 2026-08-12: the reader-facing names for 'none'/'smag' come from
    # the shared display map (arm_palette.display -- LES-NM / LES-SMAG with
    # the run's own verified C_s).  Consulted at CALL time so a loader that
    # registers C_s retitles every consumer at once.
    lab = LABELS.get(arm, arm)
    return _AP.display(lab) if arm in ('none', 'smag', 'nn', 'truth',
                                       'dns') else lab


# --------------------------------------------------------------------------
# CLOSURE-SPECIFIC PLOTS: what the reference curve actually is
# --------------------------------------------------------------------------
# Sanaa, 2026-08-06: "Transfers are plotted, but what does the fDNS
# correspond to? There is no transfer in fDNS since there is no closure
# model."  She is right, and the curve was mislabelled rather than wrong.
#
# T_Z, T_E, <omega,Pi>, <psi,Pi>, eps_SGS and the backscatter split are all
# properties of a SUB-GRID FORCING FIELD Pi.  fDNS is a filtered DNS state;
# it runs no closure and therefore has no transfer of its own.  What the
# black curve carries is the sub-grid forcing DIAGNOSED a priori from the
# filtered DNS -- the run's meta records it as
# `G[dealias_f(J_fine)] - J32(omega_bar)`, rotational both legs -- i.e. the
# reference Pi that a closure is trying to reproduce.  That is a different
# object from a model arm and it is named as one.
#
# Consequence, enforced per figure and not globally (Sanaa's rule): on a
# CLOSURE-SPECIFIC figure the reference curve is this reference Pi, and the
# no-closure arms (coarse LES, fDNS-as-a-state) do not appear at all,
# because they have no Pi to show.  On every other comparison they do.
PI_REFERENCE_LABEL = r'$\Pi_{\mathrm{fDNS}}$'


def label_for_closure(arm: str) -> str:
    """Label for a curve on a CLOSURE-SPECIFIC figure (transfers, Pi
    statistics, backscatter).  'truth' there is not the fDNS state, it is
    the reference sub-grid forcing diagnosed from it."""
    if arm == 'truth':
        return PI_REFERENCE_LABEL
    return label_for(arm)


def legend_handles(arms, profile: bool = False, closure: bool = False):
    lab = label_for_closure if closure else label_for
    return [Line2D([], [], label=lab(a), **style_for(a, profile))
            for a in arms]


# SHADED AREAS ARE IDENTIFIED IN THE LEGEND (Sanaa, 2026-08-07).  English
# explanations are banned from the canvas, so a shaded band that is not in
# the legend is simply unexplained -- the reader sees a grey stripe and has
# nothing to read it by.  Every axvspan/axhspan/fill_between in the suite
# gets an entry whose text is the MATHEMATICAL identification of the region
# (a set condition, an interval, a token), never a description of it.
SHADE_INVALID = ('0.85', 0.55)
SHADE_CORE = ('0.85', 0.35)
# THE wake-core condition, written ONCE (Sanaa 2026-08-12, round 5).  It had
# three renderings on delivered canvases -- `|y-y_c|/D<1/2` in
# `analysis/final_rollout`, `|y-y_c|/D<0.5` in the annotation box and
# `|y-y_c|/D < 0.5` in the legend swatch -- one set, three strings.  The
# fraction form is the one that survives, because the bound is exactly one
# half and not a rounded decimal, and `fr_core.WAKE_CORE_LAB` re-exports
# this constant rather than keeping its own copy.
CORE_LAB = r'$|y-y_c|/D_{\chi}<1/2$'
SHADE_IDENTITY = ('#f3e2c0', 0.55)
SHADE_STARTUP = ('0.88', 1.0)


def shade_handle(spec, label):
    """The legend entry for one shaded band, keyed to the same colour and
    alpha the band is drawn with, so the swatch a reader matches is the
    band itself."""
    color, alpha = spec
    return Patch(facecolor=color, edgecolor='none', alpha=alpha,
                 label=label)


# --------------------------------------------------------------------------
# 2. Standing convention strings (L001 / L013)
# --------------------------------------------------------------------------
WINDOWING = ('windowing: valid-zeroed (fields x m, m^2 = m) BEFORE the FFT; '
             'the window convolves the spectrum, so bands below the first '
             'physical band of an amputated injection are LEAKAGE-ONLY')
TIME_INTEGRAL = ('time integrals: trapezoid on the actual metric time grid '
                 '(never mean-of-rows); "average" = trapz / (t_hi - t_lo)')

# ONE recipe string for E(k) and Z(k), written out because Sanaa asked for
# it in writing (2026-08-06) and because two figures had been carrying
# mutually inconsistent claims about the binning.  Every statement here was
# checked against the shipped run's own stats.npz, not inferred.
SPECTRUM_RECIPE = (
    'HOW E(k) AND Z(k) ARE COMPUTED. (i) POPULATION: the field is '
    'multiplied by the training valid mask (m^2 = m; chi_obs <= 0.5 and '
    'chi_sponge <= 1e-2) and the outside is set to ZERO BEFORE the '
    'transform -- the same window on truth and on every model, so the '
    'comparison is like-for-like (CONVENTIONS section 2, L013). Windowing '
    'convolves the spectrum, so what is shown is the band content of the '
    'WINDOWED field. (ii) TRANSFORM: a single real-input half-plane FFT of '
    'the whole 256^2 frame (256 x 129 stored modes = 33,024, verified '
    'against shell_count.sum()). It is UNNORMALISED -- no 1/N^2 -- so '
    'absolute levels carry this pipeline\'s units and only ratios are '
    'comparable across pipelines. (iii) NO kx>0 DOUBLING IS APPLIED: each '
    'stored mode is counted once. Both sides of every ratio use the same '
    'convention, so ratios are unaffected; absolute levels are a '
    'half-spectrum sum and are never compared against a full-plane one. '
    '(iv) SHELL BINNING: shell index = rint(sqrt(kx^2 + ky^2)) on integer '
    'mode indices, giving 182 shells (0..181). This run does NOT clamp '
    'corner modes into a final shell: ring counts fall away smoothly past '
    'the Nyquist ring 128 (383 modes at ring 128, 220 at 140, 81 at 160, 1 '
    'at 181), so shells 129-181 are PARTIAL rings sampled only in the '
    'diagonal directions and are not isotropic shell averages. Only the '
    'single last shell is dropped by the reader. (v) E(k) IS DERIVED, NOT '
    'MEASURED: the reported energy spectrum is E(k) = Z(k)/k_phys^2 '
    '(metrics.py THE E(k) RULING item 2), which holds identically for a '
    'periodic '
    'incompressible field and inherits only Z\'s small trendless window '
    'error. The direct velocity transform is retained as a diagnostic '
    'channel only -- the sharp valid window inflates it up to 17x at '
    'Nyquist because velocity is nonlocal in omega and is still O(1) at '
    'the mask edge. (vi) PHYSICAL k ALWAYS: k_phys = 2 pi k_idx / L, '
    'L = 8 pi, so k_phys = k_idx/4 (L019).')
FORCE_NORM = ('forces normalised by the INSTANTANEOUS 0.5 U(t)^2 D '
              '(no reference paper has U(t); stated per [MOD-INLET])')
# SANAA 2026-08-12 (a): signed quantities render through a 257-LEVEL LUT.
# The stock 256-entry LUT has no exact-white bin, so the symmetric norm's
# midpoint (value 0) landed on the red side -- RGB (255,253,253) -- and
# every field background read pale pink.  With 257 levels the centre bin is
# exact white ((255,255,255), measured), so 0-centred means 0-is-white.
#
# SANAA 2026-08-12 (b) -- THE FIELD/ERROR SPLIT.  Two named maps, never one
# shared name, because the two jobs have opposite requirements:
#
#   CMAP_FIELD (bwr)     signed FLOW/FIELD quantities -- vorticity, velocity,
#                        stream function, and the Pi/closure fields themselves.
#   CMAP_ERROR (seismic) quantities whose VALUE IS AN ERROR -- prediction
#                        minus truth, residuals, difference maps.
#
# The reason is measured, not aesthetic (L014).  matplotlib's seismic is NOT
# mirror-symmetric at its extremes: its deep-blue end is (0,0,76) against a
# deep-red end of (128,0,0), a 52/255 asymmetry at saturation, so equal-
# magnitude negative and positive values read with unequal intensity -- on a
# vorticity panel the negative lobe of a shed vortex looks stronger than its
# positive twin.  bwr is exactly mirrored, (0,0,255) / (255,0,0), so a field
# panel makes no sign look heavier than the other.  On an ERROR map that
# asymmetry is harmless (the eye reads magnitude, and seismic's darker blue
# end usefully separates the two maps at a glance), so error maps keep it.
CMAP_FIELD = plt.get_cmap('bwr', 257)        # signed FLOW FIELDS, 0 = white
CMAP_ERROR = plt.get_cmap('seismic', 257)    # ERROR/DIFFERENCE maps
CMAP_MAG = 'magma'           # protocol 3.2: l1-error maps are magnitudes


def _lut8(cmap, i, n=257):
    """LUT entry i as integer RGB (0-255) -- the units the PNG is written in."""
    return np.round(np.asarray(cmap(i)[:3]) * 255.0).astype(int)


def assert_field_lut(cmap=CMAP_FIELD):
    """Machine check (universal invariant 4) for the two properties a field
    LUT must have: an EXACT-white centre bin, and mirror symmetry of the two
    signs.  Runs at import, so a future LUT edit cannot silently break either.
    Returns the worst mirror mismatch in 0-255 units (must be 0)."""
    mid = _lut8(cmap, 128)
    assert tuple(mid) == (255, 255, 255), ('field LUT centre not white: %s'
                                           % (tuple(mid),))
    worst = max(int(np.abs(_lut8(cmap, 128 - i)[::-1]
                           - _lut8(cmap, 128 + i)).max())
                for i in range(1, 129))
    assert worst == 0, ('field LUT not mirror-symmetric, max %d/255' % worst)
    return worst


assert_field_lut()


def provenance_line(case):
    """The on-canvas provenance strip, in paper notation (G6): grid size and
    averaging window, nothing else.  The run label and the internal metric
    version are code-side identifiers -- they are recorded by save() into the
    PNG metadata and the manifest, never drawn."""
    m = getattr(case, 'meta', None) or {}
    n = m.get('coarse_n')
    bits = []
    # H1: the member is part of the figure's identity -- a reader must never
    # have to ask which one they are looking at, and nothing in this suite
    # assumes a particular one.
    mem = member_of(case)
    if mem:
        bits.append(mem)
    if n:
        bits.append(r'$N_c = %s^2$' % n)
    p = m.get('periods')
    try:
        p = float(p)
        bits.append(r'$%.2f\,T_{\mathrm{shed}}$ averaging window' % p)
    except (TypeError, ValueError):
        pass
    return ',    '.join(bits)


def full_provenance(case):
    """Everything the figure no longer says out loud -- for the manifest."""
    m = getattr(case, 'meta', None) or {}
    return (f"member {member_of(case) or 'not recorded'} | "
            f"{getattr(case, 'label', '')} | coarse {m.get('coarse_n')}^2 | "
            f"{m.get('periods')} shedding periods | "
            f"metric version {m.get('metric_version')}")


def population_strip_text(case):
    """The ONE-LINE population statement that is DRAWN on every figure.

    CONVENTIONS section 2, as amended 2026-08-07: "Every artifact NAMES its
    mask and its pixel count. There is no default. An unnamed population is
    a defect."  G2 had moved the population off the canvas into the PNG
    metadata and the manifest, and that was fine while section 2 named one
    implicit mask -- it is not fine now that two are in circulation and the
    choice carries meaning. A reader holding the printed figure must be
    able to see which pixels it is about.

    It is BUILT HERE from the counts rather than echoing the run's stored
    population prose, for two reasons: the prose is full of code-side
    vocabulary that G6/H6 rightly refuse on a canvas, and a count is a
    fact this function can verify while a sentence is one it would only be
    forwarding. Returns '' when the run records no count, so a figure says
    nothing rather than something unchecked (L014).
    """
    meta = getattr(case, 'meta', None) or {}
    valid = getattr(case, 'valid', None)
    n_val = meta.get('n_valid')
    if n_val is None and valid is not None:
        n_val = int(np.asarray(valid, dtype=bool).sum())
    if n_val is None:
        return ''
    n_tot = None
    if valid is not None:
        n_tot = int(np.size(valid))
    elif meta.get('coarse_n'):
        n_tot = int(meta['coarse_n']) ** 2
    if not n_tot:
        return ''
    frac = 100.0 * float(n_val) / float(n_tot)
    return (f'population: {int(n_val):,} of {int(n_tot):,} grid cells '
            f'({frac:.1f}%); obstacle interior and outflow damping region '
            f'excluded')


# CONVENTIONS 1b (Sanaa ruling 2026-08-07): no English prose on any
# canvas. Permitted on-canvas text is mathematical symbols and units,
# station values, and short arm tokens. Everything descriptive --
# population, provenance, horizon, frame count, caveats -- travels in the
# sidecar and the manifest, which save() writes from caption_text.
#
# Implemented here rather than in each figure function so that every
# figure inherits it, including the ones not yet regenerated.
MATH_ONLY_CANVAS = True


def _strip_canvas_prose(fig):
    """Remove the figure-level descriptive text 1b forbids.

    Only FIGURE-level text is touched: the suptitle and any fig.text note.
    Axis labels, panel titles, tick labels, legends and in-axes annotations
    are left alone -- those are where the permitted math, station values
    and arm tokens live, and blanket-removing them would strip the figure
    of its units.
    """
    # SANAA-RULED EXEMPTIONS.  Section 1b is her rule and she may suspend
    # it for a named string; the exemption is a LIST OF EXACT STRINGS, so
    # it can never widen into "some prose is fine".  Each entry records the
    # order that granted it.
    #   'A priori model evaluation'  -- A5, Sanaa 2026-08-07, verbatim
    SUPTITLE_EXEMPT = ('A priori model evaluation',)
    if getattr(fig, '_suptitle', None) is not None:
        if fig._suptitle.get_text().strip() not in SUPTITLE_EXEMPT:
            fig._suptitle.set_visible(False)
    # DEFECT FIXED 2026-08-07, found by RENDERING AND READING a canvas.
    # This used to walk fig.findobj(Text) and hide everything whose
    # `.axes` attribute was None.  Matplotlib does not set `.axes` on an
    # AXIS's own artists -- `ax.xaxis.label`, `ax.yaxis.label` and every
    # tick label have `.axes is None` while `ax.title` does not -- so the
    # sweep silently removed EVERY axis label and EVERY tick number from
    # EVERY figure in the suite, and `savefig.bbox='tight'` then cropped
    # the empty margins away so the loss left no trace on the canvas.
    # Section 1b removes PROSE, and explicitly keeps "mathematical symbols
    # and units": a figure with no axis units is not math-only, it is
    # unreadable.  Only FIGURE-level free text (fig.text / fig.suptitle)
    # is touched now -- by list, never by a `.axes is None` proxy.
    # FIGURE-LEVEL LEGENDS (fig.legends) ARE DELIBERATELY NOT TOUCHED:
    # they carry arm tokens and math entries, and hiding them would strip
    # the identity off multi-panel canvases.  The consequence -- verified
    # 2026-08-11 by reading this function against a rendered B7 -- is that
    # a legend LABEL is never stripped, so every label handed to
    # fig.legend/ax.legend must itself be math or an arm token (the
    # 'band mean' string on B7 reached the delivered canvas this way and
    # was rewritten to its defining operation in pp_posteriori).
    for t in list(getattr(fig, 'texts', [])):
        if t is getattr(fig, '_suptitle', None):
            continue
        if t.get_text().strip():
            t.set_visible(False)


def draw_population_strip(fig, case, y=None, fontsize=None):
    """Draw it, once, below the canvas. Applied centrally in save().

    PLACEMENT (2026-08-07): the strip sits at y < 0, OUTSIDE the figure
    box, exactly as the provenance banner sits at y > 1. savefig uses
    bbox_inches='tight', so the saved image expands to include it and it
    cannot land on an axis label. Drawing it inside the box at y = 0.004
    was tried first and immediately collided with the bottom tick labels
    of the A4 and A5 panels -- caught by report_text_collisions, which is
    why that check exists."""
    txt = population_strip_text(case)
    if not txt:
        return ''
    if y is None:
        # MEASURED, not guessed: sit below the lowest thing already on the
        # canvas. A fixed offset works until a figure draws its own legend
        # or note below the axes (A3 does), and then the strip lands on it.
        y = -0.012
        try:
            import matplotlib.text as mtext
            fig.canvas.draw()
            r = fig.canvas.renderer
            inv = fig.transFigure.inverted()
            lo = 0.0
            for t in fig.findobj(mtext.Text):
                if not t.get_text().strip() or not t.get_visible():
                    continue
                bb = inv.transform_bbox(t.get_window_extent(r))
                lo = min(lo, float(bb.y0))
            for ax in fig.axes:
                lo = min(lo, float(ax.get_position().y0))
            y = min(y, lo - 0.012)
        except Exception:                                    # noqa: BLE001
            pass
    fig.text(0.008, y, txt, ha='left', va='top',
             fontsize=fontsize or (FS_ANNOT - 0.6), color='0.30')
    return txt


def population(text: str) -> str:
    """Wrap a population statement (L001).

    G2: this string is no longer DRAWN on the canvas.  It travels with the
    figure through save(): into the PNG metadata, into RECORDS and from
    there into _manifest.csv and README_POPULATIONS.md.  The lesson asks
    that the population be stated, not that it be printed under the axes."""
    return f'population: {text}'


# --------------------------------------------------------------------------
# 2b. Region naming (G4) -- the MATHEMATICAL interval, with the run's bounds
# --------------------------------------------------------------------------
# The production region map (ml_closure/dataset_piff.RunData) is
# STREAMWISE-ONLY: whole columns, split by (x - x_c)/D at bounds
# b = [b0, b1, b2] (default [-1.5, 1.5, 6.0]):
#     region 0 : b0 <= x/D <  b1        (the body column)
#     region 1 : b1 <= x/D <  b2        (downstream column)
#     region 2 : x/D < b0  or  x/D >= b2
# Verified against dataset_piff.py lines 288-300 (colreg construction) and
# against the shipped mask e4_valid_region_fpc_const.npz, whose
# region_bounds are [-1.5, 1.5, 6.0] and whose region counts are exact
# multiples of 512 (= whole columns), i.e. row-independent as required.
REGION_BOUNDS_DEFAULT = (-1.5, 1.5, 6.0)


def region_bounds_from_map(region, x_over_D):
    """Read [b0, b1, b2] off the region MAP itself.

    The production map is column-based (row-independent), so the bounds are
    exactly the x/D of the 0- and 1-region edges. Used when a run does not
    record region_bounds in its meta: deriving them from the data keeps the
    interval labels TRUE for that run (L014 -- a label is a claim), where a
    hardcoded default would silently assert someone else's geometry.
    Returns None when the map is absent or not column-based."""
    if region is None:
        return None
    r = np.asarray(region)
    if r.ndim != 2 or not np.all(r == r[0][None, :]):
        return None                      # not a streamwise-only map
    col = r[0]
    x = np.asarray(x_over_D, dtype=float)
    if col.shape != x.shape:
        return None
    i0 = np.where(col == 0)[0]
    i1 = np.where(col == 1)[0]
    if not i0.size or not i1.size:
        return None

    def edge(i):
        # production compares CELL CENTRES against the bound, so the bound
        # itself is only recoverable to within one cell; the cell edge is
        # the best estimator. Rounded to 2 dp, which is finer than a cell
        # (0.039 in x/D at 512^2) and coarser than the recovery error.
        v = 0.5 * (x[i - 1] + x[i]) if i > 0 else x[0]
        return round(float(v), 2)

    hi = i1[-1] + 1
    return (edge(i0[0]), edge(i1[0]),
            edge(hi) if hi < x.size else round(float(x[-1]), 2))


def region_is_wake_only(region, x_over_D, bounds):
    """True when region 2 of THIS run's map is purely downstream.

    Sanaa's A4 ruling (2026-08-06) names the third bin 'wake'.  That name
    is only TRUE if the map's region 2 contains no upstream columns; the
    production map lumps the upstream cut in with the far field, and
    calling that 'wake' would be a false claim about half the pixels
    (L014).  So the name is EARNED here, per run, or not used."""
    if region is None or bounds is None:
        return False
    r = np.asarray(region)
    x = np.asarray(x_over_D, dtype=float)
    if r.ndim != 2 or not np.all(r == r[0][None, :]) or r.shape[1] != x.size:
        return False
    col = r[0]
    return not bool(np.any((col == 2) & (x < float(bounds[0]))))


def region_label(rid, bounds=None, tex=True, wake_only=False):
    """Interval label for a region id (G4: never 'formation'/'near wake').

    Sanaa 2026-08-06 (A4): the bins are the body interval, the near
    interval and then the WAKE -- so region 2 reads as the wake wherever
    the run's own map earns that name (region_is_wake_only), and falls
    back to the honest complement form where it does not.

    With no bounds available the label says so rather than printing the
    default geometry as if it were this run's (L014)."""
    if bounds is None:
        return (f'region {int(rid)} (bounds not recorded by this run)')
    b0, b1, b2 = [float(v) for v in bounds]
    if tex:
        s = {0: r'$%g \leq x/D < %g$' % (b0, b1),
             1: r'$%g \leq x/D < %g$' % (b1, b2),
             2: (r'wake,  $x/D \geq %g$' % b2 if wake_only
                 else r'$x/D \notin [%g,\, %g)$' % (b0, b2))}
    else:
        s = {0: '%g <= x/D < %g' % (b0, b1),
             1: '%g <= x/D < %g' % (b1, b2),
             2: ('wake, x/D >= %g' % b2 if wake_only
                 else 'x/D outside [%g, %g)' % (b0, b2))}
    return s.get(int(rid), f'region {rid}')


def region_labels(bounds=None, tex=True, wake_only=False):
    return [region_label(r, bounds, tex, wake_only) for r in (0, 1, 2)]


ALL_REGIONS_LABEL = 'all regions'


# --------------------------------------------------------------------------
# 2c. Titles (G1) -- the figure code belongs to the filename, not the canvas
# --------------------------------------------------------------------------
_CODE_RE = re.compile(r'^\s*[A-D]\d{1,2}\b[\s:.\-‐-―]*')


def strip_code(s):
    """Remove a leading figure code ('A1  ...', 'B7 -- ...') from a title."""
    if not isinstance(s, str):
        return s
    return _CODE_RE.sub('', s, count=1)


def _strip_codes_in_figure(fig):
    """Applied inside save() to the suptitle and every axes title, so G1
    holds for figures written after this batch without further edits."""
    st = getattr(fig, '_suptitle', None)
    if st is not None:
        st.set_text(strip_code(st.get_text()))
    for ax in fig.axes:
        # set_text, never set_title: set_title re-applies the rcParams
        # fontsize/loc defaults and would silently undo per-panel styling.
        t = ax.title.get_text()
        if t:
            ax.title.set_text(strip_code(t))


def kphys_label(L_dom: float) -> str:
    """PHYSICAL-k axis label (CONVENTIONS section 1, L019).

    CORRECTED 2026-08-07.  This used to return an axis titled bare `$k$`
    with the conversion in parentheses -- i.e. the abscissa was the RING
    INDEX while the label invited the reader to read it as a wavenumber.
    CONVENTIONS section 1 forbids exactly that ("Never report a bare mode
    index as k"; ring index may appear only as a secondary column named
    k_index).  At L = 8*pi the two differ by a factor 4, and on a spectrum
    ratio that rises from 1.2 to 14 between index 8 and index 60 the
    mis-read is up to an order of magnitude.  Every caller now plots
    Case.k_phys.
    """
    fac = 2.0 * np.pi / L_dom
    if abs(L_dom - 8.0 * np.pi) < 1e-9:
        conv = r'$= 2\pi k_{\mathrm{index}}/L$,  $L = 8\pi$'
    else:
        conv = (r'$= 2\pi k_{\mathrm{index}}/L = %.4f\,k_{\mathrm{index}}$'
                % fac)
    return r'$k_{\mathrm{phys}}$    (' + conv + ')'


def kphys(k_idx, L_dom: float):
    return 2.0 * np.pi * np.asarray(k_idx, dtype=float) / float(L_dom)


# CONVENTIONS section 1a (Sanaa override, 2026-08-07): SPECTRA AND SHELL
# PLOTS are drawn against the MODE INDEX -- physical wavenumber "looks a bit
# odd" on these axes.  The axis is labelled `k` and the conversion
# k_phys = 2 pi k / L is recorded in the sidecar, so nothing is lost.
#
# THIS OVERRIDES SECTION 1 FOR PLOT ABSCISSAE ONLY.  Section 1 still binds
# wherever a spectral quantity MEETS A PHYSICAL CONSTANT -- a band edge in a
# table, a dealias ring compared against a viscosity, any quadratic in k --
# and `kphys` above is still what those call.  That is where the factor
# (L/2pi)^2 = 16 bites (L019), and that risk is unchanged.
def kaxis(k_idx, L_dom=None):
    """The abscissa a spectrum is PLOTTED against: the mode index."""
    return np.asarray(k_idx, dtype=float)


def kaxis_label(L_dom=None) -> str:
    return r'$k$'


# --------------------------------------------------------------------------
# 3. Numeric guards (L016)
# --------------------------------------------------------------------------
def guard(a):
    """Return (finite-masked array, n_nonfinite).  Never silently drops."""
    a = np.asarray(a, dtype=float)
    bad = ~np.isfinite(a)
    return np.ma.masked_array(a, mask=bad), int(bad.sum())


def fmt(x, spec='.3f', na='n/a'):
    """Format a scalar only if it is finite (L016a: `if x:` passes NaN).

    THIS IS THE RECORD FORMATTER, not the canvas one.  Captions, sidecars
    and the provenance JSON keep full precision because they are the
    audit trail; `num()` below is what anything a reader sees ON A CANVAS
    goes through (Sanaa 2026-08-12: at most two decimals).  The two are
    deliberately different and the difference is the population of the
    string, not a style choice.
    """
    try:
        xv = float(x)
    except (TypeError, ValueError):
        return na
    return format(xv, spec) if np.isfinite(xv) else na


# THE CANVAS NUMBER FORMAT (Sanaa 2026-08-12, round 5): no number a reader
# sees on a plot carries more than two decimals.  Re-exported from
# `arm_palette`, the one module BOTH figure engines import, so the battery
# and `analysis/final_rollout` cannot drift apart on it (L009).  See that
# module for the exact rule, including the <0.01 scientific carve-out and
# the non-finite guard.
num = _AP.num
texnum = _AP.texnum

# THE ONE RUNNING MEAN, re-exported from the same shared module for the same
# reason (L009): the correlation series here and the force traces in
# `analysis/force_traces` must be smoothed by ONE definition over ONE
# physical window, or the two figures in the manuscript would disagree about
# what "one shedding period" means.  See `arm_palette.running_mean` for the
# contract -- in particular that this is a single-realisation moving average
# and NOT an ensemble average, and that the raw trace stays on the canvas.
running_mean = _AP.running_mean
window_samples = _AP.window_samples
# SMOOTH_CURVES governs the FORCE TRACES ONLY since 2026-08-14 -- the two
# consumers were ruled opposite ways the same day and no longer share a
# switch.  `pp_timeresolved.fig_C3a` reads `pp_timeresolved.C3A_SMOOTH`
# instead.  `DRAW_RAW_BEHIND` is nested inside whichever switch applies and
# only means anything while that switch is True.  See
# `arm_palette.SMOOTH_CURVES` for the full split.
SMOOTH_CURVES = _AP.SMOOTH_CURVES
DRAW_RAW_BEHIND = _AP.DRAW_RAW_BEHIND
RAW_ALPHA = _AP.RAW_ALPHA
RAW_LW_SCALE = _AP.RAW_LW_SCALE


def at_step_label(step, n_steps):
    """L016b: never call a sampled value 'final'."""
    if step is None or n_steps is None:
        return 'at last sampled row'
    return ('final (true end state)' if int(step) >= int(n_steps)
            else f'at step {int(step)} of {int(n_steps)} (sampled)')


def symlog(ax, ref, frac=1e-3, axis='y'):
    """symlog with an explicitly STATED linthresh = frac * max|ref| in the
    plotted range (PLOT_CONVENTIONS).  Returns the caption fragment.

    TICK LABELS (2026-08-07): a symlog axis puts decade ticks on BOTH sides
    of zero AND inside the linear window, and the window is by construction
    the part of the range declared negligible -- so those ticks land on top
    of the zero label while carrying nothing a reader can use at that
    scale.  Their LABELS are blanked; the decades outside the window all
    keep theirs, so both signed halves stay readable.  Minor ticks are
    dropped for the same reason.  No datum, limit or scale changes."""
    r, _ = guard(ref)
    m = float(np.max(np.abs(r))) if r.count() else 1.0
    lt = max(frac * m, 1e-300)
    a = ax.yaxis if axis == 'y' else ax.xaxis
    if axis == 'y':
        ax.set_yscale('symlog', linthresh=lt)
    else:
        ax.set_xscale('symlog', linthresh=lt)
    _loc = SymmetricalLogLocator(linthresh=lt, base=10.0)
    _loc.set_params(numticks=9)
    a.set_major_locator(_loc)
    a.set_minor_locator(NullLocator())
    # Inside the linear window the axis is compressed to almost nothing, so
    # the decade ticks that fall there land on top of the zero label. They
    # carry no information a reader can use at that scale -- the window is
    # by construction the part of the range declared negligible -- so their
    # LABELS are blanked while the ticks themselves stay. Only labels are
    # affected; no datum and no limit moves.
    base_fmt = a.get_major_formatter()

    def _blank_inside(v, pos):
        if v != 0 and abs(v) < lt:
            return ''
        return base_fmt(v, pos)

    a.set_major_formatter(FuncFormatter(_blank_inside))
    return f'symlog, linthresh = {lt:.3e} (= {frac:g} x max|truth| shown)'


# --------------------------------------------------------------------------
# 4. Field rendering -- aspect-preserving centred fit, CMAP_FIELD for signed
# --------------------------------------------------------------------------
# H5 (Sanaa 2026-08-06): field panels are drawn with interpolation='gaussian'
# and carry a colourbar the SAME PHYSICAL SIZE as the plot.  Both live here so
# a new field figure gets them without asking.
FIELD_INTERPOLATION = 'gaussian'


# ONE accessor for the shared numeric conventions (L009).  Every helper
# this suite needs -- the valid-mask definition, central moments, the
# valid-zeroed spectrum, safe_ratio, the time-pairing guard, the band edges
# and the section 3a vorticity limits -- lives in ml_closure/metrics.py and
# is imported through here, so the sys.path dance appears once instead of
# in four modules.
_METRICS = None


def metrics():
    """ml_closure.metrics, or None where it is not importable.

    Callers that need a CONVENTION to hold must use require_metrics(); the
    soft form exists only for optional decorations."""
    global _METRICS
    if _METRICS is None:
        import sys as _s
        _ml = str(Path(__file__).resolve().parents[2] / 'ml_closure')
        if _ml not in _s.path:
            _s.path.insert(0, _ml)
        try:
            import metrics as _M
            _METRICS = _M
        except Exception:                                    # noqa: BLE001
            _METRICS = False
    return _METRICS or None


def require_metrics(what=''):
    m = metrics()
    if m is None:
        raise ImportError(
            f'{what or "this figure"} needs ml_closure/metrics.py (the '
            f'single source for the population, moment and ratio '
            f'conventions, L009) and it is not importable. Refusing to '
            f're-implement a convention locally.')
    return m


# --------------------------------------------------------------------------
# CONVENTIONS section 3a -- the FIXED vorticity colour scale
# --------------------------------------------------------------------------
# Free scaling is BANNED for vorticity.  On the DNS frame omega* ranges
# -189.9 .. +206.8 while p99(|omega*|) is 1.67, so a full-range map (or a
# robust percentile chosen per panel) puts 99% of the pixels inside 1% of
# the colour bar and the field renders as empty white.  The extremes are the
# Brinkman penalization sheet at the body, not flow.  The two ruled limits
# and the saturating-fraction measurement live in metrics.py so the paper
# suite and the scratchpad renderers cannot drift apart.
def vorticity_norm(horizon, member='FPC'):
    """(vmin, vmax) for an omega* panel.

    FPC gets Sanaa's ruled pair (+/-3 long, +/-1.5 short). Cape and sub
    get the PROVISIONAL derived pair -- section 3a forbids transferring
    FPC's 3, so theirs were derived by the section's own ~1% saturation
    criterion. Use vorticity_note() for the label the panel must carry."""
    return require_metrics('vorticity_norm').omega_star_vlim(horizon, member)


def vorticity_note(horizon, member='FPC'):
    """The scale statement a vorticity panel is required to display."""
    return require_metrics('vorticity_note').omega_star_vlim_note(
        horizon, member)


def vorticity_saturation(field, horizon, *, mask, member='FPC'):
    """The clipped fraction of the stated population, which section 3a
    requires a panel to state rather than hide."""
    M = require_metrics('vorticity_saturation')
    return M.saturating_fraction(field, M.omega_star_vlim(horizon, member),
                                 mask=mask)


def display_array(F, chi=None, wrap_rows=None, chi_sponge=None,
                  strip_rows=None):
    """THE array a field panel DRAWS.  Display only -- never a metric.

    Sanaa's ruling of 2026-08-07, and the reason it is this and not a mask:

      * the panel sets the field to **0** inside the coarse Brinkman
        obstacle (`chi_obs > 0.5`) and blanks NOTHING else.  On a diverging
        map centred at zero that is the neutral colour (exact white in the
        257-level CMAP_FIELD), so the body reads blank
        against a seamless background and the sponge frame and upstream cut
        are DRAWN.
      * `np.nan` is what produced the white halo: `imshow` with
        `interpolation='gaussian'` BLENDS NaN outward, so every masked
        region grew a soft collar of undefined pixels and the traced
        contour sat inside it.  0 interpolates; NaN cannot.  The
        interpolation is kept -- with no NaN in the array there is nothing
        for it to spread.
      * `wrap_rows` is the member-specific periodic-image strip (cape's
        rows 251-255 carry the Brinkman sheet at the body's base wrapped
        through the seam, r.m.s. 2.633 against the sponge band's 0.0027).
        FIELD PANELS ONLY.

    THE DISPLAY MASK AND THE METRIC POPULATION ARE DIFFERENT OBJECTS, ON
    PURPOSE.  Every number stays on its ruled population (CONVENTIONS 2);
    this function exists only to build a picture, and the saturating
    fraction beside it is deliberately measured on the RAW field over the
    ruled population so that a reported number cannot drift with a display
    rule.
    """
    out = np.array(F, dtype=float, copy=True)
    if chi is not None:
        out[np.asarray(chi, dtype=float) > 0.5] = 0.0
    if wrap_rows is not None and len(np.atleast_1d(wrap_rows)):
        out[np.asarray(wrap_rows, dtype=int), :] = 0.0
    # CONVENTIONS 15 (2026-08-10): the sponge and any detached strip above
    # an interior damping band are zeroed on display too.  These two are
    # OPTIONAL here because this engine's Case objects carry only chi_obs
    # (stats.npz stores no sponge map); a caller that has the member's
    # chi_sponge passes it and gets the ruled treatment, a caller that does
    # not stays on the body-only rule -- the delivered field plots all come
    # from fr_core.display(), which applies the full section 15 set.
    if chi_sponge is not None:
        out[np.asarray(chi_sponge, dtype=float) > 1e-2] = 0.0
    if strip_rows is not None and len(np.atleast_1d(strip_rows)):
        out[np.asarray(strip_rows, dtype=int), :] = 0.0
    return out


def show_vorticity(ax, om_star, horizon, *, mask, extent=None, member='FPC',
                   interpolation=None, chi=None, wrap_rows=None,
                   chi_sponge=None, strip_rows=None):
    """THE omega* panel (section 3a + 3b): fixed symmetric CMAP_FIELD (bwr)
    scale, zero-centred, origin='lower'.  Vorticity is a FLOW FIELD, so it
    takes the mirror-symmetric map, not the error map (Sanaa 2026-08-12).

    Returns (im, saturating_fraction, note).  `mask` is keyword-only with
    no default because the saturating fraction is a population statement
    and is measured on the RAW field over that population.  `chi` switches
    the panel to the ruled display rule (see `display_array`); without it
    the legacy blanking is used, which is correct only where no chi_obs is
    available."""
    vlim = vorticity_norm(horizon, member)
    F = np.asarray(om_star, dtype=float)
    frac = vorticity_saturation(F, horizon, mask=mask, member=member)
    if chi is None:
        F = np.ma.masked_array(F, mask=~np.asarray(mask, dtype=bool))
    else:
        F = display_array(np.where(np.isfinite(F), F, 0.0), chi, wrap_rows,
                          chi_sponge=chi_sponge, strip_rows=strip_rows)
    im = show_field(ax, F, extent=extent, signed=True, vlim=vlim,
                    interpolation=interpolation)
    return im, frac, vorticity_note(horizon, member)


def show_field(ax, F, extent=None, signed=True, vlim=None, cmap=None,
               robust_q=99.5, interpolation=None):
    """imshow with the project's field rules: signed -> CMAP_FIELD (bwr)
    centred on zero; magnitude -> sequential; aspect equal (never stretched);
    interpolation 'gaussian' (H5).

    A caller drawing a quantity whose VALUE IS AN ERROR passes
    `cmap=CMAP_ERROR` explicitly -- `signed=True` alone means "this quantity
    has a sign", and the default for that is the FIELD map.

    `vlim=None` picks a robust per-panel range.  That is legitimate for a
    Pi or error map and BANNED for vorticity (CONVENTIONS section 3a) --
    vorticity goes through show_vorticity(), which supplies the ruled fixed
    scale and the saturating fraction."""
    F = np.asarray(F, dtype=float)
    finite = F[np.isfinite(F)]
    if vlim is None:
        s = (np.percentile(np.abs(finite), robust_q) if finite.size else 1.0)
        s = s if s > 0 else 1.0
        vlim = (-s, s) if signed else (0.0, s)
    im = ax.imshow(F, origin='lower', extent=extent, aspect='equal',
                   cmap=cmap or (CMAP_FIELD if signed else CMAP_MAG),
                   vmin=vlim[0], vmax=vlim[1],
                   interpolation=interpolation or FIELD_INTERPOLATION)
    ax.set_adjustable('box')
    return im


def colorbar_same_size(fig, ax, im, label='', size='4.5%', pad=0.09):
    """A colourbar whose bar is the same physical size as its plot (H5).

    fig.colorbar(..., fraction=) sizes the bar as a fraction of the FIGURE
    and drifts panel to panel; an axes divider ties the bar to the axes box
    itself, so the two always match and adding a panel cannot change it."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    cax = make_axes_locatable(ax).append_axes('right', size=size, pad=pad)
    cb = fig.colorbar(im, cax=cax)
    if label:
        cb.set_label(label)
    return cb


def draw_obstacle(ax, chi, extent, color='k'):
    """Outline the obstacle so every field panel shows where the body is."""
    if chi is None:
        return
    chi = np.asarray(chi, dtype=float)
    if chi.max() <= 0:
        return
    ny, nx = chi.shape
    x = np.linspace(extent[0], extent[1], nx)
    y = np.linspace(extent[2], extent[3], ny)
    ax.contour(x, y, chi, levels=[0.5], colors=color, linewidths=0.8)


# --------------------------------------------------------------------------
# 5. MOCK marking -- must be impossible to mistake a demo for a result
# --------------------------------------------------------------------------
MOCK_BANNER = ('MOCK - SYNTHETIC DATA - PLOT-CONVENTION DEMO ONLY - '
               'NOT A RESULT')

# --------------------------------------------------------------------------
# MARKING FOLLOWS DATA PROVENANCE, NOT THE INVOCATION FLAG.
#
# Incident 2026-08-05 (Sanaa): 26 figures rendered from a SYNTHETIC schema
# fixture carried no banner and PNG metadata reading "real data", because
# marking keyed on `case.mock` -- a flag set by WHICH LOADER RAN, not by
# what the data is. A fixture pushed through the real loader was therefore
# indistinguishable from a result, and review very nearly started on it.
#
# The rule is now inverted: UNMARKED REQUIRES POSITIVE PROOF. A Case is
# rendered clean only when its loader can demonstrate real provenance;
# anything unproven is marked, so the failure mode of a new/careless
# loader is an over-marked figure, never an under-marked one.
# --------------------------------------------------------------------------
MARKS = {
    'real': None,
    'mock': dict(
        prefix='MOCK_', water='MOCK', color='#c00000',
        banner=MOCK_BANNER,
        meta='MOCK - synthetic data - plot-convention demo only - '
             'NOT A RESULT'),
    'fixture': dict(
        prefix='FIXTURE_', water='FIXTURE', color='#b25000',
        banner='SCHEMA FIXTURE - SYNTHETIC DATA SHAPED LIKE A REAL RUN - '
               'NOT A RESULT',
        meta='SCHEMA FIXTURE - synthetic data written to the output '
             'schema of a real run to test the loader - NOT A RESULT'),
    'unverified': dict(
        prefix='UNVERIFIED_', water='UNVERIFIED', color='#8a6d00',
        banner='UNVERIFIED PROVENANCE - THIS RUN CARRIES NO PROVENANCE '
               'STAMP - DO NOT CITE',
        meta='UNVERIFIED PROVENANCE - the source run carries no code/data '
             'provenance stamp (L017); treat as untrusted'),
}


def mark_kind(mark):
    """Normalise a marking argument to a MARKS key.

    'real' is returned ONLY for the explicit string 'real' (or a Case
    whose .mark says so after inspecting its data). A bare False, None,
    a missing argument, or anything unrecognised yields 'unverified' and
    IS MARKED -- the old behaviour, where False meant "clean", is exactly
    what let a synthetic fixture render as a result on 2026-08-05."""
    k = getattr(mark, 'mark', mark)
    if k is True:
        return 'mock'
    if isinstance(k, str) and k in MARKS:
        return k
    return 'unverified'


def mark_figure(fig, kind):
    """Banner + diagonal watermark for any non-real provenance."""
    spec = MARKS.get(kind)
    if spec is None:
        return
    st = getattr(fig, '_suptitle', None)
    if st is not None:
        # The banner sits ABOVE the canvas (y > 1), so the title only needs
        # to clear the canvas edge -- nudging it to 0.965 used to drop it
        # onto the explanatory subtitle line of the A-series grids.
        x, y = st.get_position()
        st.set_position((x, min(y, 0.992)))
    fig.text(0.5, 1.012, spec['banner'], ha='center', va='bottom',
             fontsize=11, fontweight='bold', color='white',
             bbox=dict(boxstyle='round,pad=0.35', fc=spec['color'],
                       ec='none'), zorder=1000)
    fig.text(0.5, 0.5, spec['water'], ha='center', va='center',
             fontsize=140 if len(spec['water']) <= 5 else 95,
             color=spec['color'], alpha=0.10, rotation=30, zorder=999,
             fontweight='bold')


def mark_mock(fig):
    """Red banner + diagonal watermark across the whole canvas.  The banner
    sits ABOVE the canvas (y > 1, picked up by bbox_inches='tight') and any
    existing suptitle is nudged down, so the mark never hides the title."""
    st = getattr(fig, '_suptitle', None)
    if st is not None:
        x, y = st.get_position()
        st.set_position((x, min(y, 0.965)))
    fig.text(0.5, 1.012, MOCK_BANNER, ha='center', va='bottom', fontsize=11,
             fontweight='bold', color='white',
             bbox=dict(boxstyle='round,pad=0.35', fc='#c00000', ec='none'),
             zorder=1000)
    fig.text(0.5, 0.5, 'MOCK', ha='center', va='center', fontsize=140,
             color='#c00000', alpha=0.10, rotation=30, zorder=999,
             fontweight='bold')


# --------------------------------------------------------------------------
# 6. Caption / provenance block, and the single save entry point
# --------------------------------------------------------------------------
_MATH = [
    (r'\mathrm', ''), (r'\langle', '<'), (r'\rangle', '>'),
    (r'\varepsilon', 'eps'), (r'\omega', 'omega'), (r'\psi', 'psi'),
    (r'\Pi', 'Pi'), (r'\tau', 'tau'), (r'\rho', 'rho'), (r'\sigma', 'sigma'),
    (r'\Delta', 'Delta'), (r'\ell', 'l'), (r'\times', 'x'), (r'\leq', '<='),
    (r'\geq', '>='), (r'\pm', '+/-'), (r'\sqrt', 'sqrt'), (r'\hat', ''),
    (r'\infty', 'inf'), (r'\,', ' '), (r'\;', ' '), (r'\ ', ' '),
    (r'\rm', ''), (r'\left', ''), (r'\right', ''),
]


def _demath(s):
    """Captions are dense wrapped text: mathtext breaks whenever textwrap
    splits a $...$ pair across lines, and then the raw LaTeX ships INTO the
    figure.  Captions are therefore always plain ASCII -- symbols live in
    axis labels and titles, which are short and never wrapped."""
    out = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'(\1)/(\2)', s)
    for a, b in _MATH:
        out = out.replace(a, b)
    out = re.sub(r'\\[A-Za-z]+', '', out)
    return out.replace('$', '').replace('{', '').replace('}', '')


def caption(fig, text, y=0.005, fontsize=7.6, wrap=155):
    """Kept for the record: this is what USED to be drawn under every figure.
    G2 retired it from the canvas -- save() routes the same text into the PNG
    metadata and the manifest instead.  No figure calls this any more."""
    body = '\n'.join(textwrap.wrap(' '.join(_demath(text).split()), wrap))
    fig.text(0.01, y, body, ha='left', va='bottom', fontsize=fontsize,
             color='0.15', family='serif')


BULLET = '• '


def notes_block(fig, bullets, y=0.005, fontsize=8.4):
    """RETIRED FROM THE CANVAS by H4 (Sanaa, 2026-08-06).

    G2 had already removed the caption block and left this one bulleted
    line (the averaging statement).  The 2026-08-06 review removes that
    too: "remove all descriptive captions under plots -- legends go in
    LaTeX, not in the figure."  The text is still REQUIRED to exist (L001
    /L014: a time-averaged figure must state its window), so it is
    recorded on the figure object, travels into the PNG metadata and lands
    in _manifest.csv / README_POPULATIONS.md, where Sanaa writes the
    LaTeX caption from it.  Nothing is drawn."""
    if not bullets:
        return
    fig._pp_notes = [_demath(b) for b in bullets]


def subtitle_record(fig, text):
    """RETIRED FROM THE CANVAS by H4: the 'each panel: ...' explanatory
    line under a title is gone.  Recorded, never drawn -- the row/column
    structure it described belongs in the LaTeX caption."""
    prev = getattr(fig, '_pp_subtitle', '')
    now = ' '.join(_demath(text).split())
    fig._pp_subtitle = f'{prev}  |  {now}' if prev else now


# name kept short for the figure modules, which call it once each
subtitle = subtitle_record


def averaging_note(case):
    """'Quantities are time averaged over <N> shedding periods'.

    The count is read from the run's own summary (meta['periods']); a run
    that did not record it says so rather than inventing a number (L016b:
    a label is a claim about the data)."""
    p = (getattr(case, 'meta', None) or {}).get('periods')
    try:
        p = float(p)
    except (TypeError, ValueError):
        p = None
    if p is None or not np.isfinite(p):
        return ('Quantities are time averaged over the recorded run window '
                '(shedding-period count not recorded by this run)')
    return f'Quantities are time averaged over {p:.2f} shedding periods'


# Protocol 3.5 targets >= 20 shedding cycles for a constant-inflow member
# ([KPC24] average 40). The threshold is pre-registered and is NOT relaxed
# here; what is graduated is the WORDING, so a window that misses by a
# rounding error is not described in the same terms as one that is half the
# target -- an unqualified "not converged" on a 19.99-period average would
# mislead exactly as badly as silence about a 10-period one.
AVG_TARGET_PERIODS = 20.0


def averaging_shortfall(case):
    p = (getattr(case, 'meta', None) or {}).get('periods')
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ''
    if not np.isfinite(p) or p >= AVG_TARGET_PERIODS:
        return ''
    if p >= 0.95 * AVG_TARGET_PERIODS:
        return (f'Averaging window {p:.2f} shedding periods, marginally '
                f'short of the {AVG_TARGET_PERIODS:g} the protocol targets')
    return (f'UNDER-AVERAGED: {p:.2f} shedding periods against a target of '
            f'{AVG_TARGET_PERIODS:g}; time-averaged differences of order the '
            f'cycle-to-cycle scatter are not resolvable here')


def no_notes(fig):
    """Mark a figure as one the averaging statement does not apply to
    (gap cards, instantaneous fields, time traces)."""
    fig._pp_no_notes = True
    return fig


# Every figure written by the suite is recorded here: the population string
# L001 demands, the retired caption text, and the provenance line.  The
# driver turns RECORDS into _manifest.csv + README_POPULATIONS.md, which is
# where the population statement now lives (G2 removed it from the canvas).
RECORDS = []
_pending_notation_check = []


def _population_of(case, caption_text, population):
    if population:
        return population
    if caption_text:
        m = re.search(r'population:\s*(.*?)(?:\.\s|\.$|$)', caption_text,
                      flags=re.S)
        if m:
            return ' '.join(m.group(1).split())
    meta = getattr(case, 'meta', None) or {}
    return meta.get('population_stored') or 'NOT STATED BY THIS FIGURE'


def _enforce_size_ladder(fig):
    """ONE size ladder for the whole suite, applied centrally so no figure
    can carry its own idiosyncratic sizing (Sanaa 2026-08-06).

    EXEMPTION (Sanaa 2026-08-16, res_sub6000_correlation: "bigger font
    everywhere"): a figure she has explicitly ruled onto its own larger
    sizes sets `fig._pp_size_ladder_exempt = True` and keeps the sizes its
    producer wrote.  Default is off, so every other figure is untouched --
    this also documents why the C3a fontsize arguments were silently 10 pt
    on the delivered raster until today: the ladder overwrote them here."""
    if getattr(fig, '_pp_size_ladder_exempt', False):
        return
    st = getattr(fig, '_suptitle', None)
    if st is not None:
        st.set_fontsize(FS_SUPTITLE)
    for ax in fig.axes:
        if ax.get_title():
            ax.title.set_fontsize(FS_TITLE)
        ax.xaxis.label.set_fontsize(FS_LABEL)
        ax.yaxis.label.set_fontsize(FS_LABEL)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontsize(FS_TICK)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(FS_LEGEND)
    for leg in getattr(fig, 'legends', []):
        for t in leg.get_texts():
            t.set_fontsize(FS_LEGEND)


def _fold_exponent_into_labels(fig):
    """No scientific-notation offset floating at an axis corner: the decade
    moves INTO the axis label as an explicit x10^n factor."""
    import matplotlib.ticker as mticker
    for ax in fig.axes:
        for which in ('x', 'y'):
            axis = getattr(ax, f'{which}axis')
            scale = getattr(ax, f'get_{which}scale')()
            if scale != 'linear':
                continue
            if not isinstance(axis.get_major_formatter(),
                              mticker.ScalarFormatter):
                continue
            if isinstance(axis.get_major_locator(), mticker.FixedLocator):
                continue
            lab = axis.label.get_text()
            if not lab:
                axis.get_offset_text().set_visible(False)
                continue
            lo, hi = getattr(ax, f'get_{which}lim')()
            m = max(abs(float(lo)), abs(float(hi)))
            if not np.isfinite(m) or m == 0:
                continue
            n = int(np.floor(np.log10(m)))
            if -2 <= n <= 3:
                axis.get_offset_text().set_visible(False)
                continue
            axis.set_major_formatter(mticker.FuncFormatter(
                lambda v, _p, e=n: f'{v / 10.0 ** e:g}'))
            axis.get_offset_text().set_visible(False)
            axis.label.set_text(lab + r'$\;\times 10^{%d}$' % n)


def _tidy_ticks(fig, nbins=5):
    """Readable at column width: no crowded or colliding tick labels.

    In a multi-panel figure the END ticks of neighbouring panels are the
    pair that collides, so they are pruned there (standard practice) and
    kept on a single-panel figure, where they carry the range."""
    import matplotlib.ticker as mticker
    multi = len([a for a in fig.axes if a.axison]) > 2
    for ax in fig.axes:
        for which in ('x', 'y'):
            axis = getattr(ax, f'{which}axis')
            if getattr(ax, f'get_{which}scale')() != 'linear':
                continue
            if isinstance(axis.get_major_locator(), mticker.FixedLocator):
                continue
            axis.set_major_locator(mticker.MaxNLocator(
                nbins=(4 if multi else nbins), min_n_ticks=3,
                prune=('both' if multi else None)))


def _close_title_gap(fig):
    """A single-panel figure must not carry a band of empty canvas between
    its title and its axes."""
    st = getattr(fig, '_suptitle', None)
    axs = [a for a in fig.axes if a.get_visible()]
    if st is None or not axs or len(axs) > 3:
        return
    if any(not a.axison for a in axs):        # tables / matrices
        return
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    top = max(a.get_position().y1 for a in axs)
    for a in axs:
        t = a.title
        if t.get_text():
            bb = inv.transform_bbox(t.get_window_extent(fig.canvas.renderer))
            top = max(top, bb.y1)
    x, y = st.get_position()
    want = min(0.985, top + 0.02)
    if want < y:
        st.set_position((x, want))
        st.set_va('bottom')     # y is the BASELINE of the title, not its top


def assert_mathtext_parses(fig, name=''):
    """Every mathtext label must RENDER, not print its own source.

    An unbalanced '$' on any line is exactly the failure mode that put
    literal '$-1.48 \\leq x/D$' on a table header, so it is refused here."""
    import matplotlib.text as mtext
    bad = []
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if '$' not in s:
            continue
        for line in s.split('\n'):
            if line.count('$') % 2:
                bad.append(' '.join(s.split())[:70])
                break
    if bad:
        raise ValueError(f'unbalanced mathtext in {name or "figure"}: '
                         + '; '.join(repr(b) for b in bad))


# --------------------------------------------------------------------------
# CONVENTIONS section 11 machine check -- signed quantities are never on a
# log axis
# --------------------------------------------------------------------------
# "Spectra log-log. Transfers linear, or symlog with the threshold stated."
# A log axis carrying negative data does not error: matplotlib silently
# MASKS the negative points, so the backscatter lobe simply disappears and
# the panel looks clean.  That is the failure this catches -- it inspects
# the DATA on each axis, not the author's intention.
_SIGNED_LOG_TOL = 1e-12


def signed_on_log_violations(fig):
    """[(axis, artist label, n_negative)] for every log-scaled axis whose
    own plotted data carries negative values."""
    out = []
    for ax in fig.axes:
        for which in ('x', 'y'):
            if getattr(ax, f'get_{which}scale')() != 'log':
                continue
            for ln in ax.get_lines():
                d = np.asarray(getattr(ln, f'get_{which}data')(),
                               dtype=float)
                d = d[np.isfinite(d)]
                n = int((d < -_SIGNED_LOG_TOL).sum())
                if n:
                    out.append((which, ln.get_label() or '<unlabelled>', n))
            for coll in ax.collections:
                try:
                    pts = np.asarray(coll.get_offsets(), dtype=float)
                except Exception:                            # noqa: BLE001
                    continue
                if pts.ndim != 2 or pts.shape[1] != 2:
                    continue
                d = pts[:, 0 if which == 'x' else 1]
                d = d[np.isfinite(d)]
                n = int((d < -_SIGNED_LOG_TOL).sum())
                if n:
                    out.append((which, coll.get_label() or '<collection>', n))
    return out


def assert_no_signed_on_log(fig, name=''):
    """CONVENTIONS section 11 gate, applied at save()."""
    v = signed_on_log_violations(fig)
    if not v:
        return
    msg = (f'CONVENTIONS section 11 violation in {name or "figure"}: signed '
           f'data on a LOG axis -- matplotlib drops the negative points '
           f'silently, so the sign structure (which IS the physics, L005) '
           f'never reaches the reader. Use a linear axis, or symlog() with '
           f'its stated linthresh.\n' + '\n'.join(
               f'    {w}-axis, {lab!r}: {n} negative point(s)'
               for w, lab, n in v))
    if os.environ.get('PP_NOTATION', 'strict').lower() == 'report':
        print('[s11] ' + msg)
        return
    raise ValueError(msg)


def report_text_collisions(fig, name='', frac=0.30):
    """Machine check for the one defect a reader always notices: two pieces
    of text printed on top of each other. Reported, per figure, at save."""
    import matplotlib.text as mtext
    fig.canvas.draw()
    r = fig.canvas.renderer
    items = []
    for t in fig.findobj(mtext.Text):
        if not t.get_text().strip() or not t.get_visible():
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:                                    # noqa: BLE001
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((t.get_text(), bb))
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ta, a), (tb, b) = items[i], items[j]
            ov = (max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
                  * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0)))
            if ov > frac * min(a.width * a.height, b.width * b.height):
                bad.append((' '.join(ta.split())[:40],
                            ' '.join(tb.split())[:40]))
    if bad:
        msg = ('[layout] ' + name + ': overlapping text -> '
               + '; '.join(f'{a!r} x {b!r}' for a, b in bad[:6]))
        print(msg.encode('ascii', 'replace').decode('ascii'))
    return bad


def save(fig, outdir, name, mark='unverified', caption_text=None,
         provenance='', population=None, time_averaged=True):
    """Write the figure, marked according to its DATA PROVENANCE.

    `mark` is normally the Case itself (Case.mark derives the kind from
    provenance, and save() also reads meta['periods'] from it for the
    averaging note). A bool is still accepted for backwards compatibility,
    and anything unrecognised is marked 'unverified' rather than passed
    through clean -- see the MARKING block above.

    G1/G2 are applied HERE so they cannot drift per figure: figure codes are
    stripped from the titles, `caption_text` is recorded rather than drawn,
    and the only on-canvas note is the bulleted averaging statement."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _strip_codes_in_figure(fig)
    bullets = []
    _pending_notation_check.append((fig, name))
    if time_averaged and not getattr(fig, '_pp_no_notes', False):
        bullets.append(averaging_note(mark))
        short = averaging_shortfall(mark)
        if short:
            bullets.append(short)
    notes_block(fig, bullets)
    # H7 (Sanaa, 2026-08-06): "I don't want to see text anywhere."  The
    # provenance strip is RECORDED, never drawn -- it lands in the PNG
    # metadata, in RECORDS and hence in the sidecar manifest.
    _tidy_ticks(fig)
    _fold_exponent_into_labels(fig)
    _enforce_size_ladder(fig)
    _close_title_gap(fig)
    # CONVENTIONS 1b (Sanaa ruling 2026-08-07) SUPERSEDES the amendment
    # that had the population DRAWN. The canvas is math-only; the
    # population moves to the sidecar/manifest, which already carry it
    # through caption_text. The requirement did not weaken -- an
    # UNRECORDED population is still a defect, and that is now asserted
    # here instead of being satisfied by a strip of text under the axes.
    drawn_pop = ''
    if MATH_ONLY_CANVAS:
        _strip_canvas_prose(fig)
    else:
        drawn_pop = draw_population_strip(fig, mark)
    _pending_notation_check.clear()
    assert_paper_notation(fig, name)
    assert_no_pi_overbar(fig, name)
    assert_no_banned_words(fig, name)
    assert_mathtext_parses(fig, name)
    assert_no_signed_on_log(fig, name)
    report_text_collisions(fig, name)
    kind = mark_kind(mark)
    spec = MARKS.get(kind)
    if spec is not None:
        mark_figure(fig, kind)
        name = spec['prefix'] + name
    stem = name[:-4] if name.endswith('.png') else name
    path = outdir / (stem + '.png')
    why = getattr(getattr(mark, 'provenance', None), 'get', lambda *_: '')(
        'why', '')
    pop = _population_of(mark, caption_text, population)
    # H4: bullets and the panel-structure subtitle are RECORDED, not drawn.
    notes = '  |  '.join([b for b in bullets]
                         + ([getattr(fig, '_pp_subtitle')]
                            if getattr(fig, '_pp_subtitle', '') else []))
    member = member_of(mark)
    meta = {'Software': 'qg-closure analysis/paper_plots',
            'DataProvenance': kind,
            'Member': member or 'not recorded by this run',
            'NonDimensionalisation': ND_STATEMENT,
            # L001 lives here now (G2 took it off the canvas):
            'Population': pop,
            'Description': ' '.join((caption_text or '').split()),
            'Comment': (spec['meta'] if spec is not None else
                        'real data; conventions per '
                        'docs/paper_evaluation_protocol.md')
            + (f' [{why}]' if why else '')}
    fig.savefig(path, metadata=meta)
    # The PDF is what goes into the manuscript; the PNG is for screen
    # review.  Same basename, same canvas, vector output (Sanaa 2026-08-06).
    pdf_path = outdir / (stem + '.pdf')
    fig.savefig(pdf_path, metadata={'Title': stem, 'Creator': meta['Software'],
                                    'Subject': meta['Description'][:900]})
    plt.close(fig)
    RECORDS.append({'figure': path.name, 'population': pop,
                    'vector': pdf_path.name,
                    'member': member,
                    'run_provenance': full_provenance(mark),
                    'on_canvas_notes': notes,
                    'provenance': provenance,
                    'data_provenance': kind,
                    'caption_recorded_not_drawn':
                        ' '.join((caption_text or '').split())})
    print(f'[paper_plots] wrote {path}')
    return path


# --------------------------------------------------------------------------
# 7. Table and gap cards -- rendered as figures so the suite is one folder
# --------------------------------------------------------------------------
def table_figure(colnames, rows, title, subtitle='', colw=None,
                 figw=None, row_colors=None, fontsize=9.0):
    """Protocol 3.0 table layout: truth/DNS row first, then models.

    Column widths follow the CONTENT (2026-08-06): a header that does not
    fit its column used to overprint its neighbour, which is the one defect
    a table cannot survive.  The canvas is sized to the table, so no band
    of empty paper hangs below it."""
    ncol = len(colnames)
    body = [[str(c) for c in r] for r in rows]

    def _vis(s):
        # visual width: mathtext markup does not occupy space on the canvas
        return re.sub(r'\\mathrm|\\rm|[\\${}^_]', '', str(s))

    def _w(s):
        return max((len(ln) for ln in _vis(s).split('\n')), default=0)

    def _wrap(s, width=17):
        """Wrap on spaces that are OUTSIDE mathtext, so a long header uses
        two lines instead of overprinting its neighbour."""
        s = str(s)
        if _w(s) <= width:
            return s
        out, line, depth = [], '', 0
        for tok in s.split(' '):
            # a break is only legal where the line SO FAR closes its math:
            # splitting inside $...$ leaves mathtext unparseable and the
            # label prints as literal source (observed on A4).
            can_break = (depth == 0)
            depth = (depth + tok.count('$')) % 2
            cand = (line + ' ' + tok).strip()
            if line and can_break and len(_vis(cand)) > width:
                out.append(line)
                line = tok
            else:
                line = cand
        if line:
            out.append(line)
        return '\n'.join(out)

    colnames = [_wrap(c) for c in colnames]
    body = [[_wrap(c, 22) for c in r] for r in body]
    widths = [max([_w(colnames[j])] + [_w(r[j]) for r in body])
              for j in range(ncol)]
    widths = [max(6.0, w + 2.6) for w in widths]
    tot = sum(widths)
    colw = colw or [w / tot for w in widths]
    nline = max([max(str(c).count('\n') for c in colnames) + 1]
                + [max(str(c).count('\n') for c in r) + 1 for r in body])
    figw = figw or min(max(4.5, 0.115 * tot), 19.0)
    figh = 0.55 + 0.33 * (len(rows) + 1) + 0.20 * (nline - 1)
    fig, ax = plt.subplots(figsize=(figw, figh))
    ax.axis('off')
    tab = ax.table(cellText=body,
                   colLabels=colnames, cellLoc='center', loc='center',
                   colWidths=colw)
    tab.auto_set_font_size(False)
    tab.set_fontsize(fontsize)
    tab.scale(1, 1.45)
    hdr_lines = max(str(c).count('\n') + 1 for c in colnames)
    for (i, j), cell in tab.get_celld().items():
        cell.set_linewidth(0.5)
        if hdr_lines > 1 and i == 0:
            # a wrapped header needs a taller cell or it prints outside it
            cell.set_height(cell.get_height() * (1.0 + 0.62 *
                                                 (hdr_lines - 1)))
        if i == 0:
            cell.set_text_props(fontweight='bold')
            cell.set_facecolor('#e8e8e8')
        elif row_colors is not None and (i - 1) < len(row_colors):
            if row_colors[i - 1]:
                cell.set_facecolor(row_colors[i - 1])
    # G1: the figure code lives in the filename, never in the title.
    fig.suptitle(strip_code(title), y=0.995)
    # H4: a table's explanatory line is a descriptive caption. Recorded,
    # never drawn -- same rule as subtitle() above.
    if subtitle:
        subtitle_record(fig, subtitle)
    return fig


# H7 (Sanaa 2026-08-06): a publication set contains figures, not notices.
# When SKIP_GAP_CARDS is on, an unsupported protocol item produces NO file;
# what is missing and why is recorded in the sidecar manifest instead, so
# nothing is lost and nothing text-only reaches the reader.
SKIP_GAP_CARDS = True


class GapCard(Exception):
    """Raised in place of drawing a data-gap notice (H7)."""

    def __init__(self, title, missing, supplied_by, protocol_item):
        self.title = strip_code(title)
        self.missing = ' '.join(str(missing).split())
        self.supplied_by = ' '.join(str(supplied_by).split())
        self.protocol_item = protocol_item
        super().__init__(f'NOT SUPPORTED BY THIS RUN -- {self.missing}')


def gap_card(title, what_is_missing, what_would_supply_it, protocol_item,
             figsize=(11.0, 5.4)):
    """A figure that says, unmistakably, 'this protocol item has no data in
    this run'.  Better than a silently absent file: the requirement stays
    visible in the folder."""
    if SKIP_GAP_CARDS:
        raise GapCard(title, what_is_missing, what_would_supply_it,
                      protocol_item)
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    ax.add_patch(plt.Rectangle((0.01, 0.05), 0.98, 0.86, transform=ax.transAxes,
                               fc='#f4f4f0', ec='#999999', lw=1.2, ls='--'))
    ax.text(0.5, 0.86, 'DATA GAP - NOT A RESULT', ha='center', va='top',
            transform=ax.transAxes, fontsize=17, fontweight='bold',
            color='#7a5c00')
    # G1 also applies to a gap card's title, which is drawn as text rather
    # than as an axes title and so is not reached by _strip_codes_in_figure.
    ax.text(0.5, 0.74, strip_code(title), ha='center', va='top',
            transform=ax.transAxes, fontsize=12.5)
    ax.text(0.06, 0.60, 'protocol item:', transform=ax.transAxes,
            fontsize=9.5, fontweight='bold')
    ax.text(0.24, 0.60, protocol_item, transform=ax.transAxes, fontsize=9.5)
    ax.text(0.06, 0.50, 'missing:', transform=ax.transAxes, fontsize=9.5,
            fontweight='bold')
    ax.text(0.24, 0.50, '\n'.join(textwrap.wrap(what_is_missing, 88)),
            transform=ax.transAxes, fontsize=9.5, va='top')
    ax.text(0.06, 0.28, 'supplied by:', transform=ax.transAxes, fontsize=9.5,
            fontweight='bold')
    ax.text(0.24, 0.28, '\n'.join(textwrap.wrap(what_would_supply_it, 88)),
            transform=ax.transAxes, fontsize=9.5, va='top')
    # A gap card plots nothing, so the averaging statement would be a claim
    # about data that is not there (L014).
    return no_notes(fig)
