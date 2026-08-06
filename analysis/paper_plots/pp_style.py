"""pp_style.py -- ONE place where every paper-figure convention lives.

Binding convention sources, in precedence order:
  1. docs/paper_evaluation_protocol.md  (section 3.0 global conventions;
     symbol/marker mapping copied from [KPC24] / [PC21] / [SM23])
  2. rollout_diags/PLOT_CONVENTIONS.md  (locked 2026-08-05: valid-zeroed
     windowing statement, ring-index axis with physical k, symlog with a
     STATED linthresh, truth dashed black on spectral artifacts, fixed
     palette, trapezoid time integrals)
  3. CLAUDE.md project rules (cmap='seismic' for signed fields,
     aspect-preserving centered fit, mathtext \\frac never \\tfrac)

Lessons enforced here so no individual figure has to remember them:
  L001  every figure carries an explicit population string  -> population()
  L013  every spectral artifact states its windowing convention -> WINDOWING
  L016  no scalar is formatted without an np.isfinite guard  -> fmt()/guard()
  L003  helpers never silently drop non-finite rows; they count and report

Nothing in this module computes physics.  It only styles, labels and
guards.  Physics comes from the run's own stored artifacts (L004).
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# --------------------------------------------------------------------------
# 0. rcParams -- paper grade
# --------------------------------------------------------------------------
RC = {
    'figure.dpi': 120,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 10.0,
    'axes.titlesize': 10.0,
    'axes.labelsize': 10.5,
    'axes.linewidth': 0.8,
    'axes.grid': False,
    'xtick.labelsize': 9.0,
    'ytick.labelsize': 9.0,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'legend.fontsize': 8.5,
    'legend.frameon': False,
    'lines.linewidth': 1.2,
    'figure.autolayout': False,
}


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
PALETTE = {
    # --- verification arms (shipped tandem producer) ---
    'truth': 'k',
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

# protocol 3.0: truth = black FILLED circles (symbols, not a line) in profile
# plots; no-model = OPEN circles; DSM/Smagorinsky = plus markers; every other
# model = coloured line.
PROFILE_STYLE = {
    'truth': dict(ls='none', marker='o', ms=3.4, mfc='k', mec='k', color='k'),
    'none': dict(ls='none', marker='o', ms=3.8, mfc='none', mec='0.35',
                 color='0.45', mew=0.9),
    'smag': dict(ls='none', marker='+', ms=5.0, mew=1.0, color='tab:green'),
}
DEFAULT_PROFILE_STYLE = dict(ls='-', lw=1.3, marker='none')

LABELS = {
    'truth': 'filtered truth (fDNS)',
    'none': 'no model',
    'smag': 'Smagorinsky',
    'raw': 'true closure, raw',
    'ylp75': 'true closure, ylp75 taper',
    'nn': 'NN closure',
    'twin': 'intrinsic twin (fine pair)',
    'twin_coarse': 'coarse-model twin',
}


def style_for(arm: str, profile: bool = False) -> dict:
    """Line/marker kwargs for an arm.  profile=True uses the paper symbol
    convention (protocol 3.0); otherwise a coloured line."""
    if profile and arm in PROFILE_STYLE:
        return dict(PROFILE_STYLE[arm])
    d = dict(DEFAULT_PROFILE_STYLE)
    d['color'] = PALETTE.get(arm, 'tab:gray')
    if arm == 'truth':
        # spectral / time-series artifacts: truth = black DASHED
        # (PLOT_CONVENTIONS) -- distinct from the profile symbol convention.
        # zorder above every model curve: on a verification arm the model can
        # coincide with truth exactly, and truth must stay visible rather
        # than being painted over by whichever curve is drawn last.
        d.update(color='k', ls='--', lw=1.5, zorder=5)
    return d


def label_for(arm: str) -> str:
    return LABELS.get(arm, arm)


def legend_handles(arms, profile: bool = False):
    return [Line2D([], [], label=label_for(a), **style_for(a, profile))
            for a in arms]


# --------------------------------------------------------------------------
# 2. Standing convention strings (L001 / L013)
# --------------------------------------------------------------------------
WINDOWING = ('windowing: valid-zeroed (fields x m, m^2 = m) BEFORE the FFT; '
             'the window convolves the spectrum, so bands below the first '
             'physical band of an amputated injection are LEAKAGE-ONLY')
TIME_INTEGRAL = ('time integrals: trapezoid on the actual metric time grid '
                 '(never mean-of-rows); "average" = trapz / (t_hi - t_lo)')
FORCE_NORM = ('forces normalised by the INSTANTANEOUS 0.5 U(t)^2 D '
              '(no reference paper has U(t); stated per [MOD-INLET])')
CMAP_SIGNED = 'seismic'      # project rule: signed fields
CMAP_MAG = 'magma'           # protocol 3.2: l1-error maps are magnitudes


def population(text: str) -> str:
    """Wrap a population statement so every figure carries one (L001)."""
    return f'population: {text}'


def kphys_label(L_dom: float) -> str:
    """Ring-index axis label carrying the physical-k conversion (L019)."""
    fac = 2.0 * np.pi / L_dom
    if abs(L_dom - 8.0 * np.pi) < 1e-9:
        conv = r'$k_{\mathrm{phys}} = 2\pi k_{\mathrm{idx}}/L = k_{\mathrm{idx}}/4$ at $L = 8\pi$'
    else:
        conv = (r'$k_{\mathrm{phys}} = 2\pi k_{\mathrm{idx}}/L = %.4f\,k_{\mathrm{idx}}$'
                % fac)
    return r'ring index $k_{\mathrm{idx}}$    (' + conv + ')'


def kphys(k_idx, L_dom: float):
    return 2.0 * np.pi * np.asarray(k_idx, dtype=float) / float(L_dom)


# --------------------------------------------------------------------------
# 3. Numeric guards (L016)
# --------------------------------------------------------------------------
def guard(a):
    """Return (finite-masked array, n_nonfinite).  Never silently drops."""
    a = np.asarray(a, dtype=float)
    bad = ~np.isfinite(a)
    return np.ma.masked_array(a, mask=bad), int(bad.sum())


def fmt(x, spec='.3f', na='n/a'):
    """Format a scalar only if it is finite (L016a: `if x:` passes NaN)."""
    try:
        xv = float(x)
    except (TypeError, ValueError):
        return na
    return format(xv, spec) if np.isfinite(xv) else na


def at_step_label(step, n_steps):
    """L016b: never call a sampled value 'final'."""
    if step is None or n_steps is None:
        return 'at last sampled row'
    return ('final (true end state)' if int(step) >= int(n_steps)
            else f'at step {int(step)} of {int(n_steps)} (sampled)')


def symlog(ax, ref, frac=1e-3, axis='y'):
    """symlog with an explicitly STATED linthresh = frac * max|ref| in the
    plotted range (PLOT_CONVENTIONS).  Returns the caption fragment."""
    r, _ = guard(ref)
    m = float(np.max(np.abs(r))) if r.count() else 1.0
    lt = max(frac * m, 1e-300)
    if axis == 'y':
        ax.set_yscale('symlog', linthresh=lt)
    else:
        ax.set_xscale('symlog', linthresh=lt)
    return f'symlog, linthresh = {lt:.3e} (= {frac:g} x max|truth| shown)'


# --------------------------------------------------------------------------
# 4. Field rendering -- aspect-preserving centred fit, seismic for signed
# --------------------------------------------------------------------------
def show_field(ax, F, extent=None, signed=True, vlim=None, cmap=None,
               robust_q=99.5):
    """imshow with the project's field rules: signed -> 'seismic' centred on
    zero; magnitude -> sequential; aspect equal (never stretched)."""
    F = np.asarray(F, dtype=float)
    finite = F[np.isfinite(F)]
    if vlim is None:
        s = (np.percentile(np.abs(finite), robust_q) if finite.size else 1.0)
        s = s if s > 0 else 1.0
        vlim = (-s, s) if signed else (0.0, s)
    im = ax.imshow(F, origin='lower', extent=extent, aspect='equal',
                   cmap=cmap or (CMAP_SIGNED if signed else CMAP_MAG),
                   vmin=vlim[0], vmax=vlim[1], interpolation='nearest')
    return im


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
        x, y = st.get_position()
        st.set_position((x, min(y, 0.965)))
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
    body = '\n'.join(textwrap.wrap(' '.join(_demath(text).split()), wrap))
    fig.text(0.01, y, body, ha='left', va='bottom', fontsize=fontsize,
             color='0.15', family='serif')


def save(fig, outdir, name, mark='unverified', caption_text=None,
         provenance=''):
    """Write the figure, marked according to its DATA PROVENANCE.

    `mark` is normally the Case itself (Case.mark derives the kind from
    provenance). A bool is still accepted for backwards compatibility,
    and anything unrecognised is marked 'unverified' rather than passed
    through clean -- see the MARKING block above."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if caption_text:
        caption(fig, caption_text)
    if provenance:
        fig.text(0.99, 0.005, provenance, ha='right', va='bottom',
                 fontsize=6.6, color='0.45')
    kind = mark_kind(mark)
    spec = MARKS.get(kind)
    if spec is not None:
        mark_figure(fig, kind)
        name = spec['prefix'] + name
    path = outdir / (name if name.endswith('.png') else name + '.png')
    why = getattr(getattr(mark, 'provenance', None), 'get', lambda *_: '')(
        'why', '')
    meta = {'Software': 'qg-closure analysis/paper_plots',
            'DataProvenance': kind,
            'Comment': (spec['meta'] if spec is not None else
                        'real data; conventions per '
                        'docs/paper_evaluation_protocol.md')
            + (f' [{why}]' if why else '')}
    fig.savefig(path, metadata=meta)
    plt.close(fig)
    print(f'[paper_plots] wrote {path}')
    return path


# --------------------------------------------------------------------------
# 7. Table and gap cards -- rendered as figures so the suite is one folder
# --------------------------------------------------------------------------
def table_figure(colnames, rows, title, subtitle='', colw=None,
                 figw=None, row_colors=None, fontsize=9.0):
    """Protocol 3.0 table layout: truth/DNS row first, then models."""
    ncol = len(colnames)
    figw = figw or min(3.0 + 1.35 * ncol, 19.0)
    figh = 1.5 + 0.34 * (len(rows) + 2)
    fig, ax = plt.subplots(figsize=(figw, figh))
    ax.axis('off')
    tab = ax.table(cellText=[[str(c) for c in r] for r in rows],
                   colLabels=colnames, cellLoc='center', loc='upper center',
                   colWidths=colw)
    tab.auto_set_font_size(False)
    tab.set_fontsize(fontsize)
    tab.scale(1, 1.45)
    for (i, j), cell in tab.get_celld().items():
        cell.set_linewidth(0.5)
        if i == 0:
            cell.set_text_props(fontweight='bold')
            cell.set_facecolor('#e8e8e8')
        elif row_colors is not None and (i - 1) < len(row_colors):
            if row_colors[i - 1]:
                cell.set_facecolor(row_colors[i - 1])
    ax.set_title(title, fontsize=11, pad=16, loc='left')
    if subtitle:
        ax.text(0.0, 1.005, subtitle, transform=ax.transAxes, fontsize=8.2,
                va='bottom', color='0.3')
    return fig


def gap_card(title, what_is_missing, what_would_supply_it, protocol_item,
             figsize=(11.0, 5.4)):
    """A figure that says, unmistakably, 'this protocol item has no data in
    this run'.  Better than a silently absent file: the requirement stays
    visible in the folder."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    ax.add_patch(plt.Rectangle((0.01, 0.05), 0.98, 0.86, transform=ax.transAxes,
                               fc='#f4f4f0', ec='#999999', lw=1.2, ls='--'))
    ax.text(0.5, 0.86, 'DATA GAP - NOT A RESULT', ha='center', va='top',
            transform=ax.transAxes, fontsize=17, fontweight='bold',
            color='#7a5c00')
    ax.text(0.5, 0.74, title, ha='center', va='top', transform=ax.transAxes,
            fontsize=12.5)
    ax.text(0.06, 0.60, 'protocol item:', transform=ax.transAxes,
            fontsize=9.5, fontweight='bold')
    ax.text(0.24, 0.60, protocol_item, transform=ax.transAxes, fontsize=9.5)
    ax.text(0.06, 0.50, 'missing:', transform=ax.transAxes, fontsize=9.5,
            fontweight='bold')
    ax.text(0.24, 0.50, '\n'.join(textwrap.wrap(what_is_missing, 96)),
            transform=ax.transAxes, fontsize=9.5, va='top')
    ax.text(0.06, 0.28, 'supplied by:', transform=ax.transAxes, fontsize=9.5,
            fontweight='bold')
    ax.text(0.24, 0.28, '\n'.join(textwrap.wrap(what_would_supply_it, 96)),
            transform=ax.transAxes, fontsize=9.5, va='top')
    return fig
