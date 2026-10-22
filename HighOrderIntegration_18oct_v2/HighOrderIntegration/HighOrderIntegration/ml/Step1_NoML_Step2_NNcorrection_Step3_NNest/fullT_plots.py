"""fullT_plots.py -- the v3 fullT cost plots (Sanaa ruling, 22 Oct): EXACTLY the comparator plots of the cost lane
(benchmark/perf_plots.plot_cost_v1, the function that drew data/comparators/testing/cost_v1_comparators_and_v2/comparators/
<group>/png/cost_v1_<family>__<setting>__N<M>.png), same code path, with the v3 arms added as extra curves in colours no
comparator uses, and the setting's equation (benchmark/figures.equation_title, with its parameter values) as the title.

  compare_plots(cells, stem, ...)   test groups: evaluate.compare's joined cells (v3 arms + comparators), error vs the Radau
                                    reference at T (err), per (family, setting, M) one figure: err vs Cmeas | err vs wall
  figure_plots(rows, stem, ...)     the arms alone (val: no comparators). val rows have err empty by design: the error is
                                    err_vs_base = ||u_arm(T) - u_base(T)|| / ||u_base(T)|| (the base arm itself is 0: not drawn)
Output: <dir of png_dir>/cost_v1/<stem>/{png,pdf,csv}/  (one folder per file type, as the comparator plots; per-cell stems
cost_v1_<family>__<physics label>__N<M>, the comparator naming). A figure with no finite point is not written (logged);
a method with no finite point in a panel is not in that panel's legend."""
import os, json
import numpy as np
from ...benchmark import perf_plots as PP
from ...benchmark.figures import equation_title
from ...io.naming import run_label
from ..training import splits

ARM_LABELS = {'base': 'SANAA exact', 'est': 'SANAA + NN3',                       # Sanaa's legend names (22 Oct, binding)
              'NE': 'SANAA + NN2 + NN3 (out-of-loop training)',
              'NEloop': 'SANAA + NN2 + NN3 (in-loop training)'}
# comparator ids that are internal codes -> plain words (published scheme names are kept as they are)
# SANAA5-num (integrators/registry.py:43) = RHEM3 hybrid with the numerical QUINTIC predictor (pred='quintic'), theta E1 = 0.2, the exact
# error estimate, no ML -- not an error-estimate variant
COMPARATOR_LABELS = {'rHEM3': 'SANAA exact, comparator run', 'SANAA5-num': 'SANAA + quintic predictor'}
# none of these is a perf_plots.HUE colour or a tab10 / tab20 colour (the fallback of plot_cost_v1): tests/test_fullT_plots.py
ARM_HUE = {ARM_LABELS['base']: '#002db3', ARM_LABELS['est']: '#ff1493', ARM_LABELS['NE']: '#ffc400', ARM_LABELS['NEloop']: '#00d084'}
# a renamed comparator keeps its comparator-plot colour
HUE = dict(ARM_HUE, **{v: PP.HUE[k] for k, v in COMPARATOR_LABELS.items() if k in PP.HUE})
YLABELS = {'Cmeas': r'$C_{\mathrm{meas}}=\sum_k n_k\pi_k/\pi_f$', 'wall': r'$t_{\mathrm{wall}}\ [\mathrm{s}]$'}
XLABEL_VS_BASE = r'$\|u_{N}-u_{N}^{\mathrm{exact}}\|_2/\|u_{N}^{\mathrm{exact}}\|_2$'
ROW_KEYS = ('M', 'Nt', 'dt', 'label', 'stable', 'rejected_regime', 'Cmeas', 'Cmeas_def', 'Cmeas_source', 'Cmeas_olddef', 'wall',
            'wall_rule', 'T_model', 'coverage', 'price_table', 'price_table_sha256', 'ledger_json', 'node')

def arm_label(key): return ARM_LABELS.get(str(key), str(key))

def out_root(stem, png_dir=None, pdf_dir=None):
    """<dir of png_dir (else pdf_dir)>/cost_v1/<stem>: plot_cost_v1 writes png/ pdf/ csv/ below it"""
    d = png_dir or pdf_dir
    if not d: raise ValueError('fullT_plots: png_dir or pdf_dir is required')
    return os.path.join(os.path.dirname(os.path.abspath(d)), 'cost_v1', stem)

def _physics_label(r):
    """the comparator setting key of a row: its run label without _Nt<k> (perf_plots._setting_of of the label)"""
    return PP._setting_of({'label': r.get('label', '')})

def _kw(r):
    st = r.get('setting')
    if isinstance(st, dict): return st
    try: return json.loads(st) if isinstance(st, str) and st.startswith('{') else None
    except ValueError: return None

def _num(r, k):
    v = r.get(k)
    try: return float(v) if v not in (None, '') else np.nan
    except (TypeError, ValueError): return np.nan

def to_plot_rows(rows, err_col='err'):
    """v3 arm rows / compare cells -> plot_cost_v1 rows + the title map {(family, physics label): kwargs}. A v3 arm (kind
    'v3_arm', or a row with 'arm') becomes arm=<display label>; a comparator (kind 'comparator') scheme=<its name>.
    err = the row's err_col."""
    out, kws = [], {}
    for r in rows:
        fam = r.get('family'); st = _physics_label(r); kw = _kw(r)
        if kw is not None: kws.setdefault((fam, st), kw)
        p = {k: r.get(k) for k in ROW_KEYS}; p.update(family=fam, setting=st, err=_num(r, err_col))
        if r.get('kind') == 'comparator': sc = r.get('method') or r.get('scheme'); p['scheme'] = COMPARATOR_LABELS.get(str(sc), sc)
        else: p['arm'] = arm_label(r.get('method') or r.get('arm'))
        out.append(p)
    return out, kws

def title_fn(kws):
    """(family, physics label, M) -> the setting's equation with its parameter values (figures.equation_title on the
    equation's own params, as perf_plots); None when the setting's kwargs are unknown"""
    cache = {}
    def t(fam, st, M):
        if (fam, st) not in cache:
            kw = kws.get((fam, st)); cache[(fam, st)] = None
            if kw is not None: cache[(fam, st)] = equation_title(fam, splits.make_equation(fam, dict(kw)).params, M)
        return cache[(fam, st)]
    return t

def render(rows, root, err_col='err', xlabel=None):
    """plot_cost_v1 of the mapped rows into root; returns the png / pdf files written ([] and a log line when no row)"""
    pr, kws = to_plot_rows(rows, err_col)
    if not pr: print(f'fullT_plots: no rows for {root}: no figure written', flush=True); return []
    res = PP.plot_cost_v1(pr, root, hue=HUE, title=title_fn(kws), xlabel=xlabel, skip_empty=True, legend_per_panel=True,
                          ylabels=YLABELS)
    return [f for f in res['files'] if f.endswith(('.png', '.pdf'))]

def compare_plots(cells, stem, png_dir=None, pdf_dir=None):
    """evaluate.compare's cells (v3 arms + comparators of one (group, M)) -> per-cell figures, error vs the reference (err)"""
    return render(cells, out_root(stem, png_dir, pdf_dir))

def figure_plots(rows, stem, arms=None, png_dir=None, pdf_dir=None):
    """the arms' rows alone -> per-cell figures. A no-reference campaign (val: no row with a finite positive err, err_vs_base
    present) is drawn against the base arm (err_vs_base, its own x label)"""
    rows = [r for r in rows if not arms or r.get('arm') in arms]
    has_err = any(np.isfinite(_num(r, 'err')) and _num(r, 'err') > 0 for r in rows)
    vs_base = not has_err and any(np.isfinite(_num(r, 'err_vs_base')) for r in rows)
    root = out_root(stem, png_dir, pdf_dir)
    if vs_base: return render(rows, root, 'err_vs_base', XLABEL_VS_BASE)
    return render(rows, root)
