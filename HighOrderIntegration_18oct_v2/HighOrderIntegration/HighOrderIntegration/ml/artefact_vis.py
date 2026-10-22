"""ml/artefact_vis.py — shared figure conventions of the training-artefact plots (vis lane v2, Sanaa 21 Oct feedback).

Folder layout (one tree for v2 and v3 nets, PNG-only folders, csv/json/md in their own by-extension trees):
  results/validation/png/network_inputs/<kind>/<split>/<model>__<tag>.png      kind = predictor | N2 | estimator
  results/validation/<ext>/training_artefacts/<model>/<sub>/...                 ext = png | csv | json | md
Titles: every PNG carries fig.suptitle(step_title(model, split)) (STEP_TITLES below). NO code names on any canvas (titles,
labels, legends, ticks): no net tags, family codes, scheme codes, 'ch0'; families in words or by equation; split in words.
Every variable on an axis/legend is shown WITH its formula in mathtext, except the normalisation scale written $s$
(defined in the caption md). File/folder names may keep code names; captions md state the mapping. No other canvas text.
Math: every label with math is matplotlib mathtext ($...$); \\tfrac is forbidden and \\left( is never combined with
\\frac; check_mathtext(fig) draws the figure to an Agg canvas so a label that does not parse raises at render time.
stdlib + numpy at module level; matplotlib imported lazily (Agg)."""
import os

from .. import paths

STAGE = 'validation'
KIND_OF = {'predictor3_v2': 'predictor', 'n2_v3': 'N2', 'n2_v3_loop1': 'N2', 'n3_v3': 'estimator', 'estimator3_v2': 'estimator'}
STEP_TITLES = {          # Sanaa ruling 21 Oct: NO code names on any canvas; plain words only
    'predictor3_v2': 'Step 1: ML predictor correction',
    'n2_v3': 'Step 2: ML increment correction',
    'n2_v3_loop1': 'Step 2: ML increment correction, trained in the loop',
    'n3_v3': 'Step 3: ML error estimate, with the ML increment correction (Step 2)',
    'estimator3_v2': 'Step 3: ML error estimate, with the ML predictor (Step 1)',
    # agent A (21 Oct, additive): the N_2 offline vs in-loop comparison folder
    'compare_n2_v3_vs_n2_v3_loop1': 'Step 2: ML increment correction, trained offline vs trained in the loop',
}
SPLIT_WORDS = {'train': 'training records', 'val': 'validation records',
               # agent A (21 Oct, additive): the records of the runs made with the N_2 net inside the pass loop
               'train_loop': 'training records of the runs with the ML correction in the loop',
               'val_loop': 'validation records of the runs with the ML correction in the loop'}
# time-level legend labels for panels that overlay history levels (Sanaa: "it should say t-2 t-1 t")
TLEVEL = {-2: r'$t-2$', -1: r'$t-1$', 0: r'$t$'}
# the two explained-variance definitions, always reported together where EV appears
EV_UNCENTRED = r'$1-\overline{r^2}/\overline{y^2}$'
EV_CENTRED = r'$1-{\rm mse}/{\rm var}(y)$'
C_TRAIN, C_VAL, C_TRUE, C_PRED, C_LINE = 'C0', 'C1', 'k', 'C1', '0.5'


def kind_of(model):
    for k, v in KIND_OF.items():
        if model == k: return v
    if model.startswith('predictor3'): return 'predictor'
    if model.startswith('n2_'): return 'N2'
    if model.startswith('n3_') or model.startswith('estimator'): return 'estimator'
    raise ValueError(f'artefact_vis.kind_of: unknown model {model!r}')


def step_title(model, split=None):
    """suptitle text: plain words, no code names (Sanaa ruling 21 Oct); the split in words after a comma"""
    t = STEP_TITLES.get(model)
    if t is None:
        k = kind_of(model)
        t = {'predictor': 'Step 1: ML predictor correction', 'N2': 'Step 2: ML increment correction',
             'estimator': 'Step 3: ML error estimate'}[k]
    return t + (', ' + SPLIT_WORDS.get(split, str(split)) if split else '')


def _root(root):
    return root or os.environ.get('HOI_RESULTS') or None


def inputs_dir(model, split, root=None, make=True):
    """results/validation/png/network_inputs/<kind>/<split>/ (PNG only)"""
    d = paths.results_dir(STAGE, 'png', 'network_inputs', kind_of(model), split, root=_root(root))
    if make: os.makedirs(d, exist_ok=True)
    return d


def inputs_md_dir(model, split, root=None, make=True):
    """captions of the network_inputs PNGs: results/validation/md/network_inputs/<kind>/<split>/"""
    d = paths.results_dir(STAGE, 'md', 'network_inputs', kind_of(model), split, root=_root(root))
    if make: os.makedirs(d, exist_ok=True)
    return d


def artefact_dir(ext, model, *sub, root=None, make=True):
    """results/validation/<ext>/training_artefacts/<model>/<sub...>/"""
    d = paths.results_dir(STAGE, ext, 'training_artefacts', model, *sub, root=_root(root))
    if make: os.makedirs(d, exist_ok=True)
    return d


def _plt():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; return plt


def check_mathtext(fig):
    """draw to an Agg canvas: an unparsable mathtext label raises here (ValueError from the mathtext parser)"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig).draw()


def check_label(s):
    """parse one label string with the mathtext parser (raises on failure); returns s"""
    if '\\tfrac' in s: raise ValueError(f'\\tfrac is not supported by mathtext: {s!r}')
    if '$' in s:
        from matplotlib.mathtext import MathTextParser
        MathTextParser('agg').parse(s)
    return s


def titled_save(fig, path, model, split=None, dpi=110):
    """suptitle = step_title(model, split); render check; save; close"""
    fig.suptitle(step_title(model, split), y=1.02)   # above a tight_layout'ed grid; bbox_inches='tight' keeps it
    check_mathtext(fig)
    fig.savefig(path, dpi=dpi, bbox_inches='tight'); _plt().close(fig)
    return path


def grid_shape(n):
    import math
    nc = min(4, n) if n > 3 else n
    return int(math.ceil(n / nc)), nc


def network_inputs_figure(path, model, split, panels, xlabel):
    """One PNG = every input channel + the target (last panel).
    panels: list of dict(title='channel 0' | 'target', ylabel=<mathtext definition>, curves=[(x, y, legend_or_None), ...]).
    A legend is drawn on a panel when it carries more than one labelled curve (history levels t-2, t-1, t; runs)."""
    plt = _plt()
    nr, nc = grid_shape(len(panels))
    fig, ax = plt.subplots(nr, nc, figsize=(3.6 * nc, 2.7 * nr), squeeze=False)
    for a in ax.ravel()[len(panels):]: a.set_visible(False)
    for a, p in zip(ax.ravel(), panels):
        labelled = 0
        for c in p['curves']:
            x, y, lab = (tuple(c) + (None,))[:3]
            a.plot(x, y, lw=0.9, label=lab); labelled += lab is not None
        a.set_title(check_label(p['title'])); a.set_ylabel(check_label(p['ylabel'])); a.set_xlabel(check_label(xlabel))
        if labelled > 1: a.legend(fontsize=7)
    fig.tight_layout()
    return titled_save(fig, path, model, split)


# ---- benchmark families in plain words (Sanaa ruling R1, 21 Oct): never put 'F1'..'F6' on a canvas ----
# Each entry is transcribed from the family's equation docstring (registry: equations/__init__.py:7 FAMILIES).
FAMILY_WORDS = {
    # equations/conduction.py:56 (Heater1D docstring) and :3 (module docstring)
    'F1': r'heated nonlinear conduction $u_t=(\kappa(u)u_x)_x+S\,g(x)(1-e^{-t/\tau})$',
    # equations/conduction.py:66 (HotSpot1D docstring)
    'F2': r'nonlinear conduction of a hot spot $u_t=(\kappa(u)u_x)_x$',
    # equations/burgers.py:3 (F3 Burgers-conduction)
    'F3': r'Burgers with nonlinear conduction $u_t+(u^2/2)_x=(\nu(u)u_x)_x$',
    # equations/burgers.py:8 (F4 bistable Burgers)
    'F4': r'bistable Burgers $u_t+(u^2/2)_x=(\nu(u)u_x)_x+r(u-1)(u-a)(2-u)$',
    # equations/lowmach.py:1,5 (F5 low-Mach heated gas, energy equation)
    'F5': r'low-Mach heated gas $\rho c_p(T_t+uT_x)=(\kappa(T)T_x)_x+Q+\dot p_0$',
    # equations/advection.py:4 (F6 advected scalar)
    'F6': r'advected scalar $\theta_t+(a(x,t)\theta)_x=(\kappa(\theta)\theta_x)_x$',
}
# short forms (no equation) for tight spaces such as tick labels; same sources as above
FAMILY_SHORT = {'F1': 'heater', 'F2': 'hot spot', 'F3': 'Burgers with conduction', 'F4': 'bistable Burgers',
                'F5': 'low-Mach heated gas', 'F6': 'advected scalar'}
# transport laws as the code computes them: kappa(u) = kappa0 u^n (conduction.py:3, burgers.py:3 nu(u), lowmach.py:5,
# advection.py:4)
KAPPA_LAW = r'$\kappa(u)=\kappa_0u^n$'


def family_words(fam, short=False):
    """plain-words (+ mathtext equation) description of a benchmark family code; unknown codes -> 'other problem' (logged)"""
    d = FAMILY_SHORT if short else FAMILY_WORDS
    if fam in d: return d[fam]
    import logging
    logging.getLogger(__name__).warning('artefact_vis.family_words: unknown family %r -> "other problem"', fam)
    return 'other problem'


def M_label(M):
    """grid-size label in mathtext: M_label(512) -> '$M = 512$'"""
    return r'$M = %d$' % int(M)
