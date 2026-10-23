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
a method with no finite point in a panel is not in that panel's legend.

ORDER + LARGEST STABLE STEP (Sanaa 22 Oct: 'the other plots: max dt, order'): EXACTLY the comparator figures of the earlier
comparator set (benchmark/perf_plots.make_group -> testing/png/Step1_NNpredictor_noMLinStep2_Step3_NNestimator/<group>/), drawn
by THE SAME functions perf_plots.fig_order (order_<physics>__N<M>: error at T vs dt per method) and perf_plots.fig_D (F-D_<family>:
the largest stable dt and the dt reaching |e| = 1e-3, 1e-6, 1e-8 vs sigma), with the v3 arms added through their `view` hook:
  colours / names     HUE and the legend names above (comparator ids renamed as in the cost plots)
  legend of fig_order 'method ($p=...$)', p = the observed order of the cost_v1_order.csv table plot_cost_v1 wrote for this
                      figure set (evaluate.order_table: least-squares slope over every stable, non-rejected rung; one source)
  fig_D dt_max        comparators: their bisection file (cost.dt_max, as before); a v3 arm has no bisection: its dt_max is the
                      cost_v1_stability.csv dt_max_stable (the largest stable rung of its ladder) and its legend says so
  sigma, dt_cap       from the comparator rows (evaluate.compare carries them into the cells); val (no comparator) has no sigma:
                      no F-D figure there (logged), the order figures are drawn (error vs the exact arm)
Output (folder convention of 22 Oct, <what the folder has>/<campaign>/<subfolder>): <testing dir>/order_dt_max/
Step1_NoML_Step2_NNcorrection_Step3_NNest/<stem>/{png,pdf,csv}/, <testing dir> = the parent of the run folder holding png_dir."""
import os, json
import numpy as np
from ...benchmark import perf_plots as PP
from ...benchmark.figures import equation_title
from ...io.naming import run_label
from ..training import splits
from ...io.naming import parse_label

ARM_LABELS = {'base': 'SANAA exact', 'est': 'SANAA + NN3',                       # Sanaa's legend names (22 Oct, binding)
              'NE': 'SANAA + NN2 + NN3 (out-of-loop training)',
              'NEloop': 'SANAA + NN2 + NN3 (in-loop training)',
              # NN2-only arms (22 Oct, scripts/submit_nn2only_trace.sh): the NN2 pass correction, the EXACT step 3 (no NN3)
              'N2': 'SANAA + NN2 (out-of-loop training)', 'N2loop': 'SANAA + NN2 (in-loop training)',
              # traced stop-rule arms (22 Oct, scripts/submit_nn2only_trace.sh TRACE_ARMS): drop c_k = the NN2 correction of the
              # stopping pass is not applied; Phi-hat rate = the stop test on Phi^ = Phi + NN2; gated = NN2 runs only when q_Phi > q
              'NEdrop':       r'SANAA + NN2 + NN3 (out-of-loop training), drop $c_k$ at stop',
              'NEloopdrop':   r'SANAA + NN2 + NN3 (in-loop training), drop $c_k$ at stop',
              'NE-Drate':      r'SANAA + NN2 + NN3 (out-of-loop training), stop on $\hat\Phi$ rate',
              'NEloop-Drate':  r'SANAA + NN2 + NN3 (in-loop training), stop on $\hat\Phi$ rate',
              'N2-Drate':      r'SANAA + NN2 (out-of-loop training), stop on $\hat\Phi$ rate',
              # pass_prestop='base': before NN2 runs, the base test fac(q_Phi) |d_k| <= theta e_prev may already stop the pass
              'NE-Drate-pre':     r'SANAA + NN2 + NN3 (out-of-loop training), stop on $\hat\Phi$ rate, base test first',
              'NEloop-Drate-pre': r'SANAA + NN2 + NN3 (in-loop training), stop on $\hat\Phi$ rate, base test first',
              'NEgate05':     r'SANAA + NN2 + NN3 (out-of-loop training), NN2 gated at $q_\Phi>0.05$',
              'NEgate10':     r'SANAA + NN2 + NN3 (out-of-loop training), NN2 gated at $q_\Phi>0.1$',
              'NEgate20':     r'SANAA + NN2 + NN3 (out-of-loop training), NN2 gated at $q_\Phi>0.2$',
              'NEloopgate10': r'SANAA + NN2 + NN3 (in-loop training), NN2 gated at $q_\Phi>0.1$',
              # NN2-only stop-rule arms (Sanaa 22 Oct: no NN3 in this job): rHEM3-base + the pass net, the exact step 3
              'N2drop': r'SANAA + NN2 (out-of-loop training), drop $c_k$ at stop',
              'N2loopdrop': r'SANAA + NN2 (in-loop training), drop $c_k$ at stop',
              'N2loop-Drate': r'SANAA + NN2 (in-loop training), stop on $\hat\Phi$ rate',
              'N2-Drate-pre': r'SANAA + NN2 (out-of-loop training), stop on $\hat\Phi$ rate, base test first',
              'N2loop-Drate-pre': r'SANAA + NN2 (in-loop training), stop on $\hat\Phi$ rate, base test first',
              'N2gate05': r'SANAA + NN2 (out-of-loop training), NN2 gated at $q_\Phi>0.05$',
              'N2gate10': r'SANAA + NN2 (out-of-loop training), NN2 gated at $q_\Phi>0.1$',
              'N2gate20': r'SANAA + NN2 (out-of-loop training), NN2 gated at $q_\Phi>0.2$',
              'N2loopgate10': r'SANAA + NN2 (in-loop training), NN2 gated at $q_\Phi>0.1$',
              'N2-q0': r'SANAA + NN2 (out-of-loop training), first-pass rate as in training',
              'N2loop-q0': r'SANAA + NN2 (in-loop training), first-pass rate as in training',
              # pass0_q='train': the first-pass rate fed to NN2 is $q=\min(1, q_{\mathrm{carried}})$, as in training
              'NE-q0':        r'SANAA + NN2 + NN3 (out-of-loop training), first-pass rate as in training',
              'NEloop-q0':    r'SANAA + NN2 + NN3 (in-loop training), first-pass rate as in training'}
TRACE_KEYS = ('N2drop', 'N2loopdrop', 'N2loop-Drate', 'N2-Drate-pre', 'N2loop-Drate-pre', 'N2gate05', 'N2gate10', 'N2gate20', 'N2loopgate10', 'N2-q0', 'N2loop-q0', 'NEdrop', 'NEloopdrop', 'NE-Drate', 'NEloop-Drate', 'N2-Drate', 'NE-Drate-pre', 'NEloop-Drate-pre', 'NEgate05', 'NEgate10', 'NEgate20', 'NEloopgate10', 'NE-q0', 'NEloop-q0')
TRACE_HUE = {'N2drop': '#14213d', 'N2loopdrop': '#1b4332', 'N2loop-Drate': '#74c69d', 'N2-Drate-pre': '#457b9d', 'N2loop-Drate-pre': '#40916c', 'N2gate05': '#6b4f00', 'N2gate10': '#a67c00', 'N2gate20': '#e0b000', 'N2loopgate10': '#606c38', 'N2-q0': '#3a0ca3', 'N2loop-q0': '#2d6a4f', 'NEdrop': '#0a1f66', 'NEloopdrop': '#0b4f1c', 'NE-Drate': '#6fa8ff', 'NEloop-Drate': '#86d886', 'N2-Drate': '#d6a3ff', 'NE-Drate-pre': '#3d5a80', 'NEloop-Drate-pre': '#5f9e6e',
             'NEgate05': '#7a5c00', 'NEgate10': '#b8860b', 'NEgate20': '#f0d000', 'NEloopgate10': '#556b2f', 'NE-q0': '#4a2bd1', 'NEloop-q0': '#2e7d5b'}   # by arm key
# stage-1 (fullT) arm keys spell '-' as '_' (the fullT script refuses '-'; scripts/submit_nn2only_trace.sh ARMS1), the trace keeps
# '-' (TRACE_ARMS): each '_' key is an alias of its '-' twin -- the same legend name, hence the same colour / style (keyed by name)
ARM_ALIASES = {k.replace('-', '_'): k for k in TRACE_KEYS if '-' in k}
ARM_LABELS.update({a: ARM_LABELS[k] for a, k in ARM_ALIASES.items()})
# comparator ids that are internal codes -> plain words (published scheme names are kept as they are)
# SANAA5-num (integrators/registry.py:43) = RHEM3 hybrid with the numerical QUINTIC predictor (pred='quintic'), theta E1 = 0.2, the exact
# error estimate, no ML -- not an error-estimate variant
COMPARATOR_LABELS = {'rHEM3': 'SANAA exact, comparator run', 'SANAA5-num': 'SANAA + quintic predictor'}
# none of these is a perf_plots.HUE colour or a tab10 / tab20 colour (the fallback of plot_cost_v1): tests/test_fullT_plots.py
ARM_HUE = {ARM_LABELS['base']: '#002db3', ARM_LABELS['est']: '#ff1493', ARM_LABELS['NE']: '#ffc400', ARM_LABELS['NEloop']: '#00d084',
           ARM_LABELS['N2']: '#7a00cc', ARM_LABELS['N2loop']: '#b35900',
           **{ARM_LABELS[k]: c for k, c in TRACE_HUE.items()}}
# a renamed comparator keeps its comparator-plot colour
HUE = dict(ARM_HUE, **{v: PP.HUE[k] for k, v in COMPARATOR_LABELS.items() if k in PP.HUE})
YLABELS = {'Cmeas': r'$C_{\mathrm{meas}}=\sum_k n_k\pi_k/\pi_f$', 'wall': r'$t_{\mathrm{wall}}\ [\mathrm{s}]$'}
XLABEL_VS_BASE = r'$\|u_{N}-u_{N}^{\mathrm{exact}}\|_2/\|u_{N}^{\mathrm{exact}}\|_2$'
ROW_KEYS = ('M', 'Nt', 'dt', 'label', 'sigma', 'dt_cap', 'ref_floor', 'git_hash', 'stable', 'rejected_regime', 'Cmeas', 'Cmeas_def', 'Cmeas_source', 'Cmeas_olddef', 'wall',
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

def render(rows, root, err_col='err', xlabel=None, od=None):
    """plot_cost_v1 of the mapped rows into root; returns the png / pdf files written ([] and a log line when no row).
    od = dict(stem=, png_dir=, pdf_dir=, group=): also the order / largest-stable-step figures (order_dt_max_plots)"""
    pr, kws = to_plot_rows(rows, err_col)
    if not pr: print(f'fullT_plots: no rows for {root}: no figure written', flush=True); return []
    res = PP.plot_cost_v1(pr, root, hue=HUE, title=title_fn(kws), xlabel=xlabel, skip_empty=True, legend_per_panel=True,
                          ylabels=YLABELS)
    files = [f for f in res['files'] if f.endswith(('.png', '.pdf'))]
    if od is not None: files += order_dt_max_plots(pr, res['tables'], kws, od['stem'], od.get('png_dir'), od.get('pdf_dir'), od.get('group'), xlabel)
    return files

# ---------------------------------------------------------------------------------------------- order + largest stable step
PKG = 'Step1_NoML_Step2_NNcorrection_Step3_NNest'
DTMAX_RUNG_NOTE = 'largest stable rung of the ladder (no bisection): cost_v1_stability.csv dt_max_stable'
def od_root(stem, png_dir=None, pdf_dir=None):
    """<testing dir>/order_dt_max/<PKG>/<stem>: <testing dir> = the parent of the run folder holding png_dir (else pdf_dir).
    A tagged run folder <PKG>_<TAG> (fullT --run-tag, e.g. the NN2-only job) gets order_dt_max/<PKG>_<TAG>/<stem>, so it never
    writes into the untagged run's figures; any other run folder name keeps <PKG> (unchanged)"""
    d = png_dir or pdf_dir
    if not d: raise ValueError('fullT_plots: png_dir or pdf_dir is required')
    run_dir = os.path.dirname(os.path.abspath(d)); run = os.path.basename(run_dir)
    return os.path.join(os.path.dirname(run_dir), 'order_dt_max', run if run.startswith(PKG + '_') else PKG, stem)

def _b(v): return v is True or (isinstance(v, str) and v.strip().lower() in ('true', '1', 'yes'))

def perf_rows(pr, kws):
    """plot_cost_v1 rows (to_plot_rows) -> the row dicts perf_plots.fig_order / fig_D read (perf_table's keys they use):
    physics, M, scheme (= the display name), family, params (the setting's equation parameters, for the title), dt, err,
    stable, rejected_regime, Nt, T, label, sigma / dt_cap / ref_floor (comparator rows), source_row, row_commit"""
    out, pcache = [], {}
    for r in pr:
        lab = str(r.get('label') or ''); pl = parse_label(lab) if '__' in lab else {}
        fam = r.get('family'); st = r.get('setting'); key = (fam, st)
        if key not in pcache:
            kw = kws.get(key); pcache[key] = splits.make_equation(fam, dict(kw)).params if kw is not None else {}
        name = r.get('arm') or r.get('scheme')
        try: M = int(float(r.get('M')))
        except (TypeError, ValueError): continue
        out.append(dict(physics=pl.get('physics', st), M=M, scheme=str(name), family=fam, params=pcache[key], label=lab,
                        dt=_num(r, 'dt'), err=_num(r, 'err'), stable=_b(r.get('stable')), rejected_regime=_b(r.get('rejected_regime')),
                        Nt=r.get('Nt'), T=pl.get('t', np.nan), sigma=_num(r, 'sigma'), dt_cap=_num(r, 'dt_cap'), ref_floor=_num(r, 'ref_floor'),
                        adaptive=False, source_row=lab, row_commit=str(r.get('git_hash') or '')))
    return out

def order_dt_max_plots(pr, tables, kws, stem, png_dir=None, pdf_dir=None, group=None, ylabel=None):
    """perf_plots.fig_order + fig_D (the comparator figures) of one fullT figure set, v3 arms added through `view`; returns
    the png / pdf files. tables = plot_cost_v1's (order / stability: the legend p and the arms' dt_max). group = the test
    group whose bisection files hold the comparators' dt_max (None: val, no comparator)"""
    T = perf_rows(pr, kws)
    if not T: return []
    root = od_root(stem, png_dir, pdf_dir)
    p = {(str(r['setting']), int(r['M']), str(r['method'])): PP._f(r.get('order')) for r in tables.get('order', [])}
    dm = {(str(r['setting']), int(r['M']), str(r['method'])): PP._f(r.get('dt_max_stable')) for r in tables.get('stability', [])}
    phys_set = {}
    for r in T: phys_set.setdefault((r['physics'], r['M']), PP._setting_of({'label': r['label']}))
    arms = set(ARM_LABELS.values())
    def label(phys, M, nm):
        if M is None: return nm + (r' ($\Delta t_{\max}$: largest stable rung)' if nm in arms else '')
        v = p.get((phys_set.get((phys, M)), int(M), nm), np.nan)
        return f'{nm} ($p={v:.2f}$)' if np.isfinite(v) else nm
    def dt_max(g, rows, nm):
        if nm in arms or not group:
            st = [r for r in rows if r['scheme'] == nm]
            if not st: return None, False, ''
            v = dm.get((PP._setting_of({'label': st[0]['label']}), int(st[0]['M']), nm), np.nan)
            return (float(v), False, DTMAX_RUNG_NOTE) if np.isfinite(v) and v > 0 else (None, False, 'no stable rung')
        name = {v: k for k, v in COMPARATOR_LABELS.items()}.get(nm, nm)   # the bisection file is named by the comparator id
        dtm, cap = PP.COST.dt_max(group, [dict(r, scheme=name) for r in rows], name, missing='none')
        return dtm, cap, '' if dtm else 'no bisection file'
    view = dict(out=lambda s_, e: os.path.join(root, e, f'{s_}.{e}'), run=f'{PKG}/{stem}', hue=HUE, label=label, dt_max=dt_max,
                ylabel=ylabel)
    files = []
    o, _, _ = PP.fig_order(stem, T, view=view); files += o
    if any(np.isfinite(r['sigma']) and r['sigma'] > 0 for r in T): o, _ = PP.fig_D(stem, T, view=view); files += o
    else: print(f'fullT_plots: {stem}: no sigma on any row (sigma comes from the comparator rows): no F-D (largest stable step vs sigma) figure', flush=True)
    files = [f for f in files] + [f[:-4] + '.pdf' for f in files if f.endswith('.png')]
    print(f'fullT_plots: {stem}: {sum(1 for f in files if f.endswith(".png"))} order / F-D png -> {root}', flush=True)
    return files

def compare_plots(cells, stem, png_dir=None, pdf_dir=None, group=None):
    """evaluate.compare's cells (v3 arms + comparators of one (group, M)) -> per-cell figures, error vs the reference (err),
    and the order / largest-stable-step figures (group = the test group: the comparators' bisection files)"""
    return render(cells, out_root(stem, png_dir, pdf_dir), od=dict(stem=stem, png_dir=png_dir, pdf_dir=pdf_dir, group=group))

def figure_plots(rows, stem, arms=None, png_dir=None, pdf_dir=None):
    """the arms' rows alone -> per-cell figures. A no-reference campaign (val: no row with a finite positive err, err_vs_base
    present) is drawn against the base arm (err_vs_base, its own x label)"""
    rows = [r for r in rows if not arms or r.get('arm') in arms]
    has_err = any(np.isfinite(_num(r, 'err')) and _num(r, 'err') > 0 for r in rows)
    vs_base = not has_err and any(np.isfinite(_num(r, 'err_vs_base')) for r in rows)
    root = out_root(stem, png_dir, pdf_dir); od = dict(stem=stem, png_dir=png_dir, pdf_dir=pdf_dir, group=None)
    if vs_base: return render(rows, root, 'err_vs_base', XLABEL_VS_BASE, od=od)
    return render(rows, root, od=od)
