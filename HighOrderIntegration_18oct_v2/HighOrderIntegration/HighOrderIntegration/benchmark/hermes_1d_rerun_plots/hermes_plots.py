"""hermes_plots.py -- PLOTS ONLY for the 1-D HERMES rerun (HERMES = the plain fixed-point iteration u_{k+1} = Phi(u_k), no net),
Sanaa 3 Nov 2026. Reproduces the plot set of mseas group_meeting_plots/ (27 Oct 2026; generators benchmark/arm_plots.py,
high_q_curves.py, high_q_throughout_curves.py, high_q_vs_q.py, high_q_plots.py; cost-vs-error ladder of
ml/nn2_1d_iteration_convergence_plots) for ONE scheme, HERMES, against the comparators. Changes against the originals:
  * cost_vs_M_at_equal_error_vs_comparators draws CURVES: C_meas at a fixed error level eps against the grid size M, one curve per
    scheme (HERMES + the panel's comparator pair), instead of the ratio arm / comparator;
  * every label reads HERMES (never plain Picard / Picard / plain / SANAA ...); HERMES has ONE colour on every canvas (HERMES_HUE);
  * no ML arm: the '*_vs_base' kinds collapse onto the '*_base_only' kinds (HERMES alone) and are written once, under the
    '_base_only' names; cost_at_equal_error_vs_q compares HERMES with each comparator (C_HERMES / C_comparator(e_HERMES)).
NOT reproduced (they need data a per-rung table does not hold): net_calls_per_step (no net), Newton_vs_Piccard_plus_NN2 (NN2 +
Newton runs), iteration_convergence_one_step / convergence_order_one_step / iteration_work_per_step (per-pass replay traces), and
the right-hand net / base ratio panel of cost_vs_error_ladder_with_fallback_rungs.

Input: the rerun's raw per-case JSON files (schema hermes_1d_rerun_v1:
Stable_implicit_ML_augmented_time_integration_scheme/experiments/spec/HERMES_1D_JSON_SCHEMA.md). Nothing is re-simulated or
re-priced; the only derived numbers are: passes per step (from counts), the observed order (least squares slope, as
evaluate.order_table), dt_max_stable (as evaluate.stability_limits), cost at a given error (log-log interpolation along a ladder, as
evaluate._cost_at: never extrapolated), and the vs-q trend fits (as high_q_vs_q.fit_curve).

  python hermes_plots.py --json DIR_OR_FILE [...] --out NEW_FOLDER [--norm l2|linf] [--eps 1e-3,1e-6,1e-8]
Output: NEW_FOLDER/<kind>/hermes/<file>.png + one captions.txt per kind folder + NEW_FOLDER/manifest_hermes_plots.csv.
The output folder must not exist (never overwritten). Exit 0 ok; 2 input error; 3 a kind with plottable data wrote 0 PNG, a cost
breakdown failed its sum check, or a forbidden name reached a canvas or caption."""
import os, re, sys, csv, json, math, glob, argparse, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.text
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter, NullLocator, MaxNLocator

SCHEMA = 'hermes_1d_rerun_v1'
HERMES = 'HERMES'
HERMES_HUE = '#002db3'           # the colour plain Picard had on every 27 Oct canvas (fullT_plots.ARM_HUE['SANAA exact'])
# comparators: names, pairs and colours of benchmark/main_plots_v3 (PAIRS, COMP_HUE), never HERMES's blue
PAIRS = [('ARK3', 'ARK3-NI'), ('SDIRK3', 'SSPRK3'), ('ETDRK4', 'EXPRB43'), ('ROS3P', 'BDF4')]
COMP_HUE = {'ARK3': '#000000', 'ARK3-NI': '#8c8c8c', 'SDIRK3': '#8c564b', 'SSPRK3': '#bcbd22',
            'ETDRK4': '#9467bd', 'EXPRB43': '#ff7f0e', 'ROS3P': '#e377c2', 'BDF4': '#17becf'}
COMPARATORS = [c for p in PAIRS for c in p]
STYLE = {'mathtext.fontset': 'cm', 'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 8, 'axes.linewidth': 0.8}
DPI = 120
YCOST = r'$C_{\mathrm{meas}}=\sum_k n_k\pi_k/\pi_f$'
XERR = {'l2': r'$\|u_N(T)-u(T)\|_2\,/\,\|u(T)\|_2$', 'linf': r'$\|u_N(T)-u(T)\|_\infty\,/\,\|u(T)\|_\infty$'}
ERRCOL = {'l2': 'err_T_rel_l2', 'linf': 'err_T_rel_linf'}
ENORM = {'l2': r'\|e(T)\|_2', 'linf': r'\|e(T)\|_\infty'}
QLAB = r'measured $q$ of the rung (HERMES)'
# cost components (arm_tree.COST_COMPONENT_WORDS, 'Picard passes' renamed): the ONE table of plain-English names
COMPONENT_WORDS = {
    'main': 'other step work', 'pass': 'HERMES passes', 'newton': 'iteration vector algebra',
    'einv': r'$E^{-1}$ setups and solves', 'est': 'error estimate', 'pred': 'predictor', 'start': 'start-up',
    'gmres': 'Krylov iterations', 'jacbuild': 'Jacobian builds', 'precond_build': 'preconditioner builds',
    'phi': r'$\varphi$-function evaluations'}
BK_WORDS = r'bookkeeping (not in $C_{\mathrm{meas}}$)'
COMP_COLORS = ('#4c78a8', '#f58518', '#54a24b', '#e45756', '#72b7b2', '#b279a2', '#ff9da6', '#9d755d', '#bab0ac', '#eeca3b', '#2f4b7c')
BK_COLOR = '#d9d9d9'
FORBIDDEN = re.compile(r'picard|piccard|plain|sanaa|\bbase\b|rhem|hoi\b|nn\d', re.I)   # never on a canvas or in a caption
SUB = 'hermes'                   # the sub-folder of every kind (the originals: nn_g6 / base)
STATUSES = ('ok', 'rejected_regime', 'unstable', 'failed', 'not_run')
KINDS = ('cost_vs_error_base_only', 'order_of_accuracy_base_only', 'largest_stable_step_base_only', 'passes_per_step_base_only',
         'fallbacks_base_only', 'cost_breakdown', 'cost_vs_error_ladder_with_fallback_rungs',
         'cost_vs_error_vs_comparators', 'order_of_accuracy_vs_comparators', 'largest_stable_step_vs_comparators',
         'cost_vs_M_at_equal_error_vs_comparators', 'passes_per_step_vs_q', 'cost_at_equal_error_vs_q', 'fallbacks_vs_q')


class InputError(ValueError):
    pass


def f(v):
    try: x = float(v)
    except (TypeError, ValueError): return math.nan
    return x if math.isfinite(x) else math.nan


def lp(path):
    """a path for a file operation: on Windows an absolute path of >= 240 characters gets the extended-length prefix
    (arm_plots.lp); elsewhere, and in every printed / manifest path, the plain path"""
    a = os.path.abspath(path)
    if os.name == 'nt' and len(a) >= 240 and not a.startswith('\\\\?\\'): return '\\\\?\\' + a
    return path


def fin_pos(v): return math.isfinite(f(v)) and f(v) > 0


# ------------------------------------------------------------------------------------------------ inputs
def json_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p): out += sorted(glob.glob(os.path.join(p, '*.json')))
        elif os.path.isfile(p): out.append(p)
        else: raise InputError(f'--json {p}: no such file or folder')
    if not out: raise InputError(f'--json {paths}: no .json file')
    return out


CASE_REQ = ('case_stem', 'M_grid', 'test_group', 'family', 'setting', 'title_tex', 'title_tex_all_M', 'T', 'h_rk3', 'scheme_rules',
            'cost_convention', 'job_id')
ROW_REQ = ('scheme', 'Nt', 'dt', 'dt_over_h_rk3', 'err_T_rel_l2', 'err_T_rel_linf', 'cost_feq', 'cost_components_feq',
           'bookkeeping_excluded_feq', 'counts', 'wall_s', 'status', 'stable', 'rejected_regime')
COUNT_REQ = ('steps_main', 'passes_total', 'passes_start', 'substep_fallbacks', 'pass_cap_rejects')


def load(paths):
    """[case dict with 'rows'] from the per-case JSON files; refuses anything outside the schema"""
    cases, seen, conv, rules = [], set(), set(), set()
    for p in json_files(paths):
        with open(p, encoding='utf-8') as fh: d = json.load(fh)
        if d.get('schema') != SCHEMA: raise InputError(f'{p}: schema {d.get("schema")!r}, expected {SCHEMA!r}')
        c = d.get('case') or {}
        miss = [k for k in CASE_REQ if k not in c]
        if miss: raise InputError(f'{p}: case block lacks {miss}')
        if not re.match(r'^[A-Za-z0-9_.-]+$', str(c['case_stem'])): raise InputError(f'{p}: case_stem {c["case_stem"]!r} is not file-safe')
        key = (c['case_stem'], int(c['M_grid']))
        if key in seen: raise InputError(f'{p}: case {key} appears twice')
        seen.add(key); conv.add(c['cost_convention']); rules.add(c['scheme_rules'])
        rows = d.get('rows')
        if not isinstance(rows, list) or not rows: raise InputError(f'{p}: no rows')
        for i, r in enumerate(rows):
            miss = [k for k in ROW_REQ if k not in r]
            if miss: raise InputError(f'{p}: row {i} lacks {miss}')
            if r['scheme'] != HERMES and r['scheme'] not in COMP_HUE:
                raise InputError(f'{p}: row {i}: scheme {r["scheme"]!r} is neither {HERMES} nor a known comparator {COMPARATORS}')
            if r['status'] not in STATUSES: raise InputError(f'{p}: row {i}: status {r["status"]!r} not in {STATUSES}')
            if r['scheme'] == HERMES:
                miss = [k for k in COUNT_REQ if k not in (r['counts'] or {})]
                if miss: raise InputError(f'{p}: HERMES row {i} counts lack {miss}')
            bad = [k for k in (r['cost_components_feq'] or {}) if k not in COMPONENT_WORDS]
            if bad: raise InputError(f'{p}: row {i}: cost component(s) {bad} have no plain-English name (COMPONENT_WORDS)')
        c = dict(c, rows=rows, path=os.path.abspath(p), M=int(c['M_grid']))
        cases.append(c)
    if len(conv) > 1: raise InputError(f'mixed cost conventions {sorted(conv)}: never on one canvas')
    if len(rules) > 1: raise InputError(f'mixed scheme rules {sorted(rules)}')
    return sorted(cases, key=lambda c: (c['test_group'], c['case_stem'], c['M']))


def ok(r): return bool(r.get('stable')) and not bool(r.get('rejected_regime'))


def err(r, norm): return f(r.get(ERRCOL[norm]))


def pps(r):
    """passes per step, start phase excluded = (passes_total - passes_start) / steps_main (= evaluate.PPS_DEF)"""
    c = r.get('counts') or {}
    n = f(c.get('steps_main'))
    return (f(c.get('passes_total')) - f(c.get('passes_start'))) / n if n > 0 else math.nan


def fallbacks(r): return f((r.get('counts') or {}).get('substep_fallbacks'))


def of(case, scheme): return [r for r in case['rows'] if r['scheme'] == scheme]


def pts(rs, xfn, yfn, positive=True):
    P = []
    for r in rs:
        if not ok(r): continue
        x, y = xfn(r), yfn(r)
        if not (x > 0) or not math.isfinite(y) or (positive and not y > 0): continue
        P.append((x, y))
    P.sort()
    return [p[0] for p in P], [p[1] for p in P]


def order_p(rs, norm):
    """least-squares slope of log err_T vs log dt over the stable, non-rejected rungs (evaluate.order_table)"""
    xs, ys = pts(rs, lambda r: f(r['dt']), lambda r: err(r, norm))
    if len(xs) < 2 or max(xs) == min(xs): return math.nan
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def dt_max(rs):
    """(largest dt over the stable rungs, no unstable rung) (evaluate.stability_limits dt_max_stable)"""
    st = [f(r['dt']) for r in rs if r.get('stable') and math.isfinite(f(r['dt']))]
    return (max(st) if st else math.nan), not any(not r.get('stable') for r in rs)


def cost_at(rs, e_target, norm):
    """C_meas at error e_target along a ladder: log-log linear interpolation over the stable, non-rejected rungs sorted by error;
    nan outside the ladder's error range (never extrapolated) -- evaluate._cost_at"""
    s = sorted([(err(r, norm), f(r['cost_feq'])) for r in rs if ok(r) and err(r, norm) > 0 and f(r['cost_feq']) > 0])
    if len(s) < 2 or not e_target > 0: return math.nan
    e = np.log([x[0] for x in s]); c = np.log([x[1] for x in s])
    if not (e.min() <= math.log(e_target) <= e.max()): return math.nan
    return float(np.exp(np.interp(math.log(e_target), e, c)))


def fit_curve(qs, ys):
    """log y = a + b log(1/(1-q)) least squares (high_q_vs_q.fit_curve); None when n < 3, < 2 distinct q, y <= 0, q outside [0,1)"""
    if len(qs) < 3 or len(set(qs)) < 2: return None
    if any(not (math.isfinite(y) and y > 0) for y in ys) or any(not (math.isfinite(q) and 0 <= q < 1) for q in qs): return None
    x = np.log(1.0 / (1.0 - np.asarray(qs))); ly = np.log(np.asarray(ys))
    b, a = np.polyfit(x, ly, 1)
    return dict(a=float(a), b=float(b), n=len(qs), q_min=min(qs), q_max=max(qs))


# ------------------------------------------------------------------------------------------------ canvas helpers
def color_of(n): return HERMES_HUE if n == HERMES else COMP_HUE[n]


def style(n):
    if n == HERMES: return dict(lw=1.8, ls='-', marker='o', ms=3.4, zorder=4)
    return dict(lw=1.2, ls='--', marker='s', ms=3.0, zorder=2)


def line(ax, xs, ys, n, **kw):
    st = dict(style(n)); st.update(kw); ax.plot(xs, ys, color=color_of(n), label=n, **st)


def proxy(n, text=None):
    st = dict(style(n)); st.pop('zorder')
    return Line2D([0], [0], color=color_of(n), label=text or n, **st)


def canvas_texts(fig):
    out = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
    for ax in fig.axes: out += [l.get_label() for l in ax.get_lines() if not l.get_label().startswith('_')]
    return out


class Out:
    """the output tree: one folder per kind, sub-folder 'hermes', captions.txt per folder, a manifest of every PNG"""
    def __init__(self, root):
        self.root, self.png, self.cap, self.bad = root, collections.Counter(), collections.defaultdict(list), []
        self.files = []

    def path(self, kind, stem): return os.path.join(self.root, kind, SUB, stem + '.png')

    def save(self, fig, kind, stem, title, handles, caption, ncol=1, bottom=0.16):
        plt.rcParams.update(STYLE)
        fig.suptitle(title, fontsize=8.5)
        fig.legend(handles=handles, loc='lower center', ncol=ncol, frameon=False, fontsize=7.5)
        top = 0.975 - 0.024 * (title.count(chr(10)) + 1) * (5.8 / fig.get_figheight())
        fig.tight_layout(rect=(0, bottom, 1, top), h_pad=2.0)
        p = self.path(kind, stem)
        hits = [t for t in canvas_texts(fig) + [caption] if FORBIDDEN.search(t or '')]
        if hits: self.bad.append((p, hits)); plt.close(fig); return None
        os.makedirs(lp(os.path.dirname(p)), exist_ok=True); fig.savefig(lp(p), dpi=DPI); plt.close(fig)
        self.png[kind] += 1; self.cap[kind].append((os.path.basename(p), caption)); self.files.append((kind, p))
        return p

    def finish(self):
        for kind, entries in self.cap.items():
            with open(lp(os.path.join(self.root, kind, SUB, 'captions.txt')), 'w', encoding='utf-8', newline='\n') as fh:
                for name, text in entries: fh.write(f'{name}\n{text}\n\n')
        with open(lp(os.path.join(self.root, 'manifest_hermes_plots.csv')), 'w', encoding='utf-8', newline='') as fh:
            w = csv.writer(fh); w.writerow(['kind', 'png'])
            for k, p in self.files: w.writerow([k, os.path.abspath(p)])


def single(w=6.4, h=5.8):
    plt.rcParams.update(STYLE); fig, ax = plt.subplots(figsize=(w, h)); return fig, ax


def frame():
    plt.rcParams.update(STYLE); fig, axes = plt.subplots(2, 2, figsize=(8.6, 9.0)); return fig, list(axes.ravel())


def round_log_ticks(ax, vals, axis='y', pad=1.15):
    """arm_plots.round_log_ticks: a log axis holding < 3 powers of ten gets >= 3 round labelled ticks; minor labels off"""
    v = [x for x in vals if x > 0 and math.isfinite(x)]
    if not v: return
    A = ax.xaxis if axis == 'x' else ax.yaxis
    A.set_minor_formatter(NullFormatter())
    lo, hi = min(v) / pad, max(v) * pad
    if sum(1 for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1) if lo <= 10.0 ** k <= hi) >= 3: return
    t = []
    for _ in range(8):
        for mant in ((1, 2, 5), (1, 2, 3, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 7.5, 8, 9)):
            t = sorted({m * 10.0 ** k for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1) for m in mant})
            t = [x for x in t if lo <= x <= hi]
            if len(t) >= 3: break
        if len(t) >= 3: break
        lo, hi = lo / 1.3, hi * 1.3
    inv = ax.xaxis_inverted() if axis == 'x' else ax.yaxis_inverted()
    (ax.set_xlim if axis == 'x' else ax.set_ylim)(*((hi, lo) if inv else (lo, hi)))
    A.set_minor_locator(NullLocator())
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(t)
    (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)([f'{x:g}' for x in t])


def log_ticks(ax, vals):
    v = [x for x in vals if x > 0 and math.isfinite(x)]
    if not v: return
    lo, hi = min(v), max(v)
    if hi / lo >= 1000: return
    if hi / lo < 1.2: lo, hi = lo / 1.1, hi * 1.1
    round_log_ticks(ax, [lo, hi], 'y')


def square_log(ax):
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5)


def nt_span(case):
    nts = sorted({int(r['Nt']) for r in case['rows'] if r['scheme'] == HERMES})
    return f'Nt{nts[0]}-{nts[-1]}' if nts else 'Nt'


def stem(case): return f'{case["case_stem"]}__M{case["M"]}__{nt_span(case)}'


def ttl(case, all_M=False): return HERMES + '\n' + (case['title_tex_all_M'] if all_M else case['title_tex'])


def where(case):
    return (f'Case {case["case_stem"]}, M = {case["M"]} grid points, T = {f(case["T"]):g}, scheme rules {case["scheme_rules"]}, '
            f'cost convention {case["cost_convention"]}, job {case["job_id"]}. Data: {os.path.basename(case["path"])}.')


POP = 'Population: the stable, non-rejected-regime rungs (finite error at T, not every step redone by the fallback).'


# ------------------------------------------------------------------------------------------------ per-case kinds (HERMES only)
def kind_cost_vs_error(o, case, norm, kind='cost_vs_error_base_only'):
    xs, ys = pts(of(case, HERMES), lambda r: err(r, norm), lambda r: f(r['cost_feq']))
    if not xs: return
    fig, ax = single(); line(ax, xs, ys, HERMES); square_log(ax)
    ax.set_xlabel(XERR[norm]); ax.set_ylabel(YCOST); ax.invert_xaxis()
    round_log_ticks(ax, xs, 'x'); round_log_ticks(ax, ys, 'y')
    o.save(fig, kind, stem(case), ttl(case), [proxy(HERMES)],
           f'Cost against error at T of HERMES over the time-step ladder. x = relative {norm} error at T over all M grid points '
           f'(axis reversed: more accurate to the right); y = C_meas in f-equivalents (counts x unit prices, feature builds and '
           f'bookkeeping excluded). {POP} {where(case)}')


def kind_order(o, case, norm):
    rs = of(case, HERMES); xs, ys = pts(rs, lambda r: f(r['dt']), lambda r: err(r, norm))
    if not xs: return
    p = order_p(rs, norm)
    fig, ax = single(); line(ax, xs, ys, HERMES); square_log(ax); ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(XERR[norm])
    round_log_ticks(ax, xs, 'x'); round_log_ticks(ax, ys, 'y')
    lab = f'{HERMES} ($p={p:.2f}$)' if math.isfinite(p) else HERMES
    o.save(fig, 'order_of_accuracy_base_only', stem(case), ttl(case), [proxy(HERMES, lab)],
           f'Relative {norm} error at T against the step size. p = least-squares slope of log error against log dt over the drawn '
           f'rungs. {POP} {where(case)}')


def kind_stable_step(o, case):
    v, lb = dt_max(of(case, HERMES))
    if not v > 0: return
    fig, ax = single(4.8, 5.4)
    ax.plot([0], [v], ls='none', marker='o', ms=9, mew=2.0, color=HERMES_HUE, mfc='white' if lb else HERMES_HUE, zorder=3, label=HERMES)
    ax.set_yscale('log'); ax.set_xlim(-0.6, 0.6); ax.set_xticks([]); ax.set_box_aspect(1); ax.set_ylim(v / 3, v * 3); log_ticks(ax, [v])
    ax.set_ylabel(r'$\Delta t_{\max}$ (largest stable rung)'); ax.grid(True, axis='y', lw=0.3, alpha=0.5)
    hs = [Line2D([0], [0], ls='none', marker='o', ms=7, color=HERMES_HUE, label=HERMES)]
    if lb: hs.append(Line2D([0], [0], ls='none', marker='o', ms=7, mew=1.5, color='0.3', mfc='white', label=r'open: no unstable rung (lower bound of $\Delta t_{\max}$)'))
    o.save(fig, 'largest_stable_step_base_only', stem(case), ttl(case), hs,
           f'Largest stable step of HERMES: the largest dt of the ladder with a finite error at T (every rung counted, rejected '
           f'regime included). Open dot = no rung of the ladder was unstable, so the true limit is at least this. {where(case)}')


def kind_row(o, case, kind, yfn, ylab, integer, caption):
    xs, ys = pts(of(case, HERMES), lambda r: f(r['dt']), yfn, positive=False)
    if not xs: return
    fig, ax = single(); line(ax, xs, ys, HERMES); ax.set_xscale('log'); round_log_ticks(ax, xs, 'x')
    if integer:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=3)); ax.set_ylim(-0.5, max(2.5, max(ys) + 0.5))
    ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5); ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(ylab)
    o.save(fig, kind, stem(case), ttl(case), [proxy(HERMES)], f'{caption} {POP} {where(case)}')


def kind_breakdown(o, case, rtol=1e-9):
    sel = [r for r in of(case, HERMES) if ok(r) and f(r['cost_feq']) > 0 and f(r['dt']) > 0]
    if not sel: return
    broken = [r['Nt'] for r in sel if abs(sum(f(v) for v in r['cost_components_feq'].values()) - f(r['cost_feq'])) > rtol * f(r['cost_feq'])]
    if broken: o.bad.append((stem(case), f'cost components do not sum to cost_feq at Nt {broken[:5]}')); return
    comps = [c for c in COMPONENT_WORDS if any(f(r['cost_components_feq'].get(c)) > 0 for r in sel)]
    sel.sort(key=lambda r: -f(r['dt'])); dts = [f(r['dt']) for r in sel]
    fig, ax = single(max(8.0, 0.5 * len(dts) + 2.0), 6.4); w = 0.6; bottom = [0.0] * len(sel)
    for c in comps + ['_bk']:
        v = [(f(r['bookkeeping_excluded_feq']) if c == '_bk' else f(r['cost_components_feq'].get(c))) / f(r['cost_feq']) for r in sel]
        v = [x if math.isfinite(x) else 0.0 for x in v]
        col = BK_COLOR if c == '_bk' else COMP_COLORS[list(COMPONENT_WORDS).index(c) % len(COMP_COLORS)]
        ax.bar(range(len(sel)), v, width=w, bottom=bottom, color=col, edgecolor=HERMES_HUE, linewidth=1.0, label='_' + c)
        bottom = [b + x for b, x in zip(bottom, v)]
    ax.axhline(1.0, color='0.2', lw=0.6, label='_cmeas')
    ax.set_xticks(range(len(dts))); ax.set_xticklabels([f'{d:.2g}' for d in dts], rotation=60, fontsize=7)
    ax.set_ylim(0, max(bottom + [1.0]) * 1.05); ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(r'$C_{c}/C_{\mathrm{meas}}$')
    hs = [Patch(facecolor='white', edgecolor=HERMES_HUE, label=HERMES)]
    hs += [Patch(facecolor=COMP_COLORS[list(COMPONENT_WORDS).index(c) % len(COMP_COLORS)], label=COMPONENT_WORDS[c]) for c in comps]
    hs.append(Patch(facecolor=BK_COLOR, label=BK_WORDS))
    o.save(fig, 'cost_breakdown', stem(case), ttl(case), hs,
           f'Cost breakdown of HERMES per rung: each cost component over C_meas, stacked (sum = 1, the black line); the bookkeeping '
           f'charge, which the cost convention leaves out of C_meas, is stacked above 1 in grey. The components are checked to sum '
           f'to C_meas (relative 1e-9) on every bar. {POP} {where(case)}', ncol=2, bottom=0.08 + 0.042 * math.ceil(len(hs) / 2))


def kind_ladder(o, case, norm):
    """every rung of HERMES that has an error at T: line through the clean rungs, markers on fallback / rejected / pass-cap rungs"""
    rs = [r for r in of(case, HERMES) if r.get('stable') and err(r, norm) > 0 and f(r['cost_feq']) > 0]
    if not rs: return
    rs.sort(key=lambda r: f(r['dt']))
    fig, ax = single(); hs = [proxy(HERMES)]
    clean = [r for r in rs if ok(r)]
    if clean: line(ax, [err(r, norm) for r in clean], [f(r['cost_feq']) for r in clean], HERMES)
    marks = (('x', 'sub-step fallback rung', lambda r: fallbacks(r) > 0, dict(mfc=HERMES_HUE)),
             ('s', 'rejected-regime rung', lambda r: bool(r.get('rejected_regime')), dict(mfc='white')),
             ('^', 'rung with a pass-cap reject', lambda r: f(r['counts'].get('pass_cap_rejects')) > 0, dict(mfc='white')))
    for m, text, pred, kw in marks:
        sel = [r for r in rs if pred(r)]
        if not sel: continue
        ax.plot([err(r, norm) for r in sel], [f(r['cost_feq']) for r in sel], ls='none', marker=m, ms=8, mew=1.5,
                color=HERMES_HUE, zorder=5, label='_' + text, **kw)
        hs.append(Line2D([0], [0], ls='none', marker=m, ms=7, mew=1.5, color=HERMES_HUE, label=text, **kw))
    square_log(ax); ax.set_xlabel(XERR[norm]); ax.set_ylabel(YCOST); ax.invert_xaxis()
    round_log_ticks(ax, [err(r, norm) for r in rs], 'x'); round_log_ticks(ax, [f(r['cost_feq']) for r in rs], 'y')
    nts = sorted({int(r['Nt']) for r in of(case, HERMES)})
    o.save(fig, 'cost_vs_error_ladder_with_fallback_rungs', stem(case), ttl(case), hs,
           f'Cost against error over the N_t ladder {nts} of HERMES. x = relative {norm} error at T; y = C_meas (feature builds '
           f'and bookkeeping excluded). Every rung with a finite error at T is drawn; the line joins the clean rungs; crosses = '
           f'rungs with sub-step fallback steps, squares = rejected-regime rungs, triangles = rungs with a pass-cap reject. '
           f'{where(case)}')


# ------------------------------------------------------------------------------------------------ vs comparators
def kind_ladder_vs_comp(o, case, norm, what):
    kind = 'cost_vs_error_vs_comparators' if what == 'cost' else 'order_of_accuracy_vs_comparators'
    XY = {'cost': lambda rs: pts(rs, lambda r: err(r, norm), lambda r: f(r['cost_feq'])),
          'order': lambda rs: pts(rs, lambda r: f(r['dt']), lambda r: err(r, norm))}[what]
    if not XY(of(case, HERMES))[0]: return
    fig, axes = frame(); drawn = []
    for ax, pair in zip(axes, PAIRS):
        allx, ally = [], []
        for n in (HERMES,) + pair:
            xs, ys = XY(of(case, n))
            if xs: line(ax, xs, ys, n); allx += xs; ally += ys; drawn += [n] if n not in drawn else []
        square_log(ax)
        if what == 'cost': ax.set_xlabel(XERR[norm]); ax.set_ylabel(YCOST); ax.invert_xaxis()
        else: ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(XERR[norm])
        round_log_ticks(ax, allx, 'x'); round_log_ticks(ax, ally, 'y')
    if not any(n in COMP_HUE for n in drawn): plt.close(fig); return
    def text(n):
        if what != 'order': return n
        p = order_p(of(case, n), norm)
        return f'{n} ($p={p:.2f}$)' if math.isfinite(p) else n
    names = [HERMES] + [c for c in COMPARATORS if c in drawn]
    body = (f'Cost against relative {norm} error at T (axis reversed), HERMES and the comparators; C_meas in f-equivalents, '
            f'comparator costs as stored.' if what == 'cost' else
            f'Relative {norm} error at T against dt, HERMES and the comparators; p = least-squares slope over the drawn rungs.')
    o.save(fig, kind, stem(case), ttl(case), [proxy(n, text(n)) for n in names],
           f'{body} One panel per comparator pair (HERMES on every panel). A comparator with no stable rung is absent. {POP} {where(case)}',
           ncol=2, bottom=0.13)


def kind_stable_vs_comp(o, case):
    v0, _ = dt_max(of(case, HERMES))
    if not v0 > 0: return
    fig, axes = frame(); drawn, lower = [], False
    for ax, pair in zip(axes, PAIRS):
        names = (HERMES,) + pair; got = []
        for i, n in enumerate(names):
            rs = of(case, n)
            if not rs: continue
            v, lb = dt_max(rs)
            if not v > 0: continue
            ax.plot([i], [v], ls='none', marker='o', ms=9, mew=2.0, color=color_of(n), mfc='white' if lb else color_of(n), label=n, zorder=3)
            got.append(v); lower = lower or lb; drawn += [n] if n not in drawn else []
        ax.set_yscale('log'); ax.set_xlim(-0.6, len(names) - 0.4); ax.set_box_aspect(1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=6.5)
        if got: ax.set_ylim(min(got) / 3, max(got) * 3); log_ticks(ax, got)
        ax.set_ylabel(r'$\Delta t_{\max}$ (largest stable rung)'); ax.grid(True, axis='y', lw=0.3, alpha=0.5)
    if not any(n in COMP_HUE for n in drawn): plt.close(fig); return
    hs = [Line2D([0], [0], ls='none', marker='o', ms=7, color=color_of(n), label=n) for n in [HERMES] + [c for c in COMPARATORS if c in drawn]]
    if lower: hs.append(Line2D([0], [0], ls='none', marker='o', ms=7, mew=1.5, color='0.3', mfc='white', label=r'open: no unstable rung (lower bound of $\Delta t_{\max}$)'))
    o.save(fig, 'largest_stable_step_vs_comparators', stem(case), ttl(case), hs,
           f'Largest stable step (largest dt of the ladder with a finite error at T), HERMES and the comparators, one panel per '
           f'comparator pair. Open dot = no unstable rung in that ladder (a lower bound). {where(case)}', ncol=2, bottom=0.13)


def kind_cost_vs_M(o, cases, norm, eps_levels):
    """CURVES: C_meas at the fixed error eps (interpolated along each scheme's ladder, never extrapolated) against the grid M,
    one curve per scheme; one canvas per (test group, case stem, eps), panels = comparator pairs"""
    by = collections.defaultdict(list)
    for c in cases: by[(c['test_group'], c['case_stem'])].append(c)
    for (g, cs_), cs in sorted(by.items()):
        cs = sorted(cs, key=lambda c: c['M']); Ms = [c['M'] for c in cs]
        for eps in eps_levels:
            curve = {n: [(c['M'], cost_at(of(c, n), eps, norm)) for c in cs] for n in [HERMES] + COMPARATORS}
            curve = {n: [(m, y) for m, y in v if math.isfinite(y) and y > 0] for n, v in curve.items()}
            if not curve[HERMES] or not any(curve[c] for c in COMPARATORS): continue
            fig, axes = frame(); drawn = []
            for ax, pair in zip(axes, PAIRS):
                ys_panel = []
                for n in (HERMES,) + pair:
                    v = curve[n]
                    if not v: continue
                    line(ax, [m for m, _ in v], [y for _, y in v], n); ys_panel += [y for _, y in v]
                    drawn += [n] if n not in drawn else []
                ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms])
                ax.minorticks_off(); ax.set_xlim(min(Ms) / 1.3, max(Ms) * 1.3); ax.set_box_aspect(1); ax.grid(True, lw=0.3, alpha=0.5)
                ax.set_xlabel(r'$M$'); ax.set_ylabel(r'$C_{\mathrm{meas}}$ at $%s=\varepsilon$' % ENORM[norm], fontsize=8)
                log_ticks(ax, ys_panel)
            names = [HERMES] + [c for c in COMPARATORS if c in drawn]
            e_tex = f'{eps:.0e}'.replace('e-0', 'e-').replace('e+0', 'e+')
            mant, ex = e_tex.split('e')
            title = ttl(cs[0], all_M=True) + '\n' + r'cost at equal error $\varepsilon=%s\times10^{%d}$' % (mant, int(ex))
            o.save(fig, 'cost_vs_M_at_equal_error_vs_comparators', f'{cs_}__Mall__eps{e_tex}', title, [proxy(n) for n in names],
                   f'Cost at equal error against the grid size M, one curve per scheme (HERMES on every panel, the panel\'s comparator '
                   f'pair beside it). y = C_meas of the scheme at relative {norm} error eps = {eps:g} at T, by log-log interpolation '
                   f'of C_meas against error along that scheme\'s ladder at that M (stable, non-rejected rungs only); a scheme whose '
                   f'ladder does not reach eps at some M has no point there (never extrapolated). Comparator costs as stored. '
                   f'M = {Ms}; test group {g}; scheme rules {cs[0]["scheme_rules"]}; cost convention {cs[0]["cost_convention"]}. '
                   f'Data: {", ".join(os.path.basename(c["path"]) for c in cs)}.', ncol=2, bottom=0.12)


# ------------------------------------------------------------------------------------------------ cross-case vs q
def q_rungs(cases, norm):
    """every HERMES rung with a finite q in [0, 1) and stable, non-rejected: (q, row, case)"""
    out = []
    for c in cases:
        for r in of(c, HERMES):
            q = f(r.get('q_map'))
            if ok(r) and math.isfinite(q): out.append((q, r, c))
    return out


def q_axes(ax, qs):
    lo = max(0.0, math.floor(min(qs) * 10) / 10 - 0.02)
    ax.set_xlim(lo, 1.0); ax.set_xticks([t for t in np.round(np.arange(0.0, 1.01, 0.1), 1) if lo <= t <= 1.0]); ax.set_xlabel(QLAB)
    ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5)


def mk(n): return dict(ls='none', marker='o' if n == HERMES else 's', ms=5.0 if n == HERMES else 4.2, mew=0.6, mfc=color_of(n),
                       mec='white', zorder=4 if n == HERMES else 3)


def clouds_canvas(o, kind, clouds, ylab, what, pop, one=False, extra=''):
    """clouds = [(scheme, legend text, qs, ys)]: points + the fitted power law in 1/(1-q) (high_q_vs_q._canvas)"""
    clouds = [c for c in clouds if c[2]]
    if not clouds: return
    fig, ax = single(); hs, ally, allq, fits = [], [], [], []
    for n, text, xs, ys in clouds:
        ax.plot(xs, ys, color=color_of(n), label=n, **mk(n)); ally += ys; allq += xs
        hs.append(Line2D([0], [0], color=color_of(n), label=text, **{k: v for k, v in mk(n).items() if k != 'zorder'}))
        fit = fit_curve(xs, ys); fits.append((n, fit))
        if fit:
            fq = np.linspace(fit['q_min'], fit['q_max'], 200); fy = np.exp(fit['a']) * (1.0 - fq) ** (-fit['b'])
            ax.plot(fq, fy, color=color_of(n), ls='-', lw=1.6, marker='none', zorder=2, label=n + ' | fit'); ally += [fy.min(), fy.max()]
            hs.append(Line2D([0], [0], color=color_of(n), ls='-', lw=1.6, label=r'fit $\propto(1-q)^{-b}$, $b=%.2f$' % fit['b']))
    q_axes(ax, allq); ax.set_yscale('log'); log_ticks(ax, ally + ([1.0] if one else []))
    if one: ax.axhline(1.0, color='0.35', lw=0.7, ls=':', zorder=1, label='_one')
    ax.set_ylabel(ylab)
    ft = '; '.join(f'{n}: ' + (f'b = {x["b"]:.3f}, a = {x["a"]:.3f}, n = {x["n"]}' if x else 'no fit (fewer than 3 points or 2 distinct q)') for n, x in fits)
    ncol = 1 if len(hs) <= 4 else 2; rows = math.ceil(len(hs) / ncol); h = 5.8 + 0.2 * max(0, rows - 4)
    fig.set_size_inches(6.4 if ncol == 1 else 8.0, h)
    o.save(fig, kind, '00_all_cases_all_rungs', HERMES + '\n' + what + ',\n' + pop, hs,
           f'{what}. x = the measured q of the HERMES rung (its contraction rate); fit = least squares of log y on log(1/(1-q)) over '
           f'the drawn points, drawn over the data range only ({ft}). {extra}{POP}', ncol=ncol, bottom=(0.45 + 0.2 * rows) / h)


def kind_vs_q(o, cases, norm):
    R = q_rungs(cases, norm)
    if not R: return
    pop = r'every rung of every case'
    P = [(q, pps(r)) for q, r, c in R if fin_pos(pps(r))]
    clouds_canvas(o, 'passes_per_step_vs_q', [(HERMES, HERMES, [p[0] for p in P], [p[1] for p in P])],
                  'passes per step, start phase excluded', r'Passes per step against $q$', pop,
                  extra='y = (passes_total - passes_start) / steps_main. ')
    # cost at equal error: C_HERMES / C_comparator(e_HERMES), one cloud per comparator
    cl = []
    for n in COMPARATORS:
        P = []
        for q, r, c in R:
            cc = cost_at(of(c, n), err(r, norm), norm)
            if fin_pos(cc) and fin_pos(r['cost_feq']): P.append((q, f(r['cost_feq']) / cc))
        cl.append((n, n, [p[0] for p in P], [p[1] for p in P]))
    clouds_canvas(o, 'cost_at_equal_error_vs_q', cl,
                  r'$C_{\mathrm{HERMES}}\,/\,C_{\mathrm{comparator}}$ at equal $%s$' % ENORM[norm], r'Cost at equal error against $q$', pop, one=True,
                  extra='y = C_meas of the HERMES rung over the comparator cost at the same error (log-log interpolation along the '
                        'comparator ladder of the same case and M; a rung outside the comparator error range has no point). '
                        'Below the dotted line at 1 HERMES is cheaper. ')
    # fallbacks: integer axis, points only
    P = [(q, fallbacks(r)) for q, r, c in R if math.isfinite(fallbacks(r))]
    if P:
        fig, ax = single(); ax.plot([p[0] for p in P], [p[1] for p in P], color=HERMES_HUE, label=HERMES, **mk(HERMES))
        q_axes(ax, [p[0] for p in P]); ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=3))
        ax.set_ylim(-0.5, max(2.5, max(p[1] for p in P) + 0.5)); ax.set_ylabel('steps redone as sub-steps over the run')
        hs = [Line2D([0], [0], color=HERMES_HUE, label=HERMES, **{k: v for k, v in mk(HERMES).items() if k != 'zorder'})]
        o.save(fig, 'fallbacks_vs_q', '00_all_cases_all_rungs', HERMES + '\n' + r'Fallbacks against $q$,' + '\n' + pop, hs,
               f'Number of steps redone as sub-steps (dt/2 + dt/2, halved again on failure) over the run, against the measured q of '
               f'the rung. {POP}', bottom=(0.45 + 0.2 * len(hs)) / 5.8)


# ------------------------------------------------------------------------------------------------ driver
def run(json_paths, out, norm='l2', eps_levels=(1e-3, 1e-6, 1e-8), echo=print):
    if os.path.exists(lp(out)): raise InputError(f'--out {out} exists already: never overwritten (choose a new folder)')
    cases = load(json_paths)
    echo(f'hermes_plots: {len(cases)} cases from {len(json_files(json_paths))} JSON files; norm {norm}; eps {list(eps_levels)}')
    o = Out(out)
    expect = set()
    for c in cases:
        h = of(c, HERMES)
        if not h: echo(f'  note: {c["case_stem"]} M{c["M"]}: no HERMES row (only comparator canvases are impossible: skipped)'); continue
        if pts(h, lambda r: err(r, norm), lambda r: f(r['cost_feq']))[0]:
            expect |= {'cost_vs_error_base_only', 'order_of_accuracy_base_only', 'cost_vs_error_ladder_with_fallback_rungs', 'cost_breakdown'}
            if any(pts(of(c, n), lambda r: err(r, norm), lambda r: f(r['cost_feq']))[0] for n in COMPARATORS):
                expect |= {'cost_vs_error_vs_comparators', 'order_of_accuracy_vs_comparators'}
        kind_cost_vs_error(o, c, norm); kind_order(o, c, norm); kind_stable_step(o, c)
        kind_row(o, c, 'passes_per_step_base_only', pps, 'passes per step, start phase excluded', False,
                 'Passes per step of HERMES, start phase excluded: (passes_total - passes_start) / steps_main, from the run counters.')
        kind_row(o, c, 'fallbacks_base_only', fallbacks, 'steps redone as sub-steps over the run', True,
                 'Steps of HERMES redone as sub-steps over the run (dt/2 + dt/2, a failed piece halved again, depth at most 4).')
        kind_breakdown(o, c); kind_ladder(o, c, norm)
        kind_ladder_vs_comp(o, c, norm, 'cost'); kind_ladder_vs_comp(o, c, norm, 'order'); kind_stable_vs_comp(o, c)
    kind_cost_vs_M(o, cases, norm, eps_levels); kind_vs_q(o, cases, norm)
    rc = 0
    if o.files: o.finish()
    for k in sorted(expect):
        if o.png[k] == 0: echo(f'hermes_plots: ERROR: {k} has plottable data but wrote 0 PNG'); rc = 3
    for p, why in o.bad: echo(f'hermes_plots: ERROR: {p}: {why}'); rc = 3
    echo('OUTPUTS (PNG per kind):')
    for k in KINDS: echo(f'  {k:42s} {o.png[k]:4d}   {os.path.abspath(os.path.join(out, k, SUB))}')
    echo(f'  TOTAL PNG: {sum(o.png.values())}; manifest {os.path.abspath(os.path.join(out, "manifest_hermes_plots.csv"))}')
    echo('ALL HERMES PLOTS OK' if rc == 0 else f'FAILED (exit {rc})')
    return rc, o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--json', nargs='+', required=True, help='per-case JSON files or folders holding them')
    ap.add_argument('--out', required=True, help='a NEW output folder')
    ap.add_argument('--norm', choices=('l2', 'linf'), default='l2', help='error norm on every canvas (default l2, as the originals)')
    ap.add_argument('--eps', default='1e-3,1e-6,1e-8', help='error levels of the cost-vs-M curves (main_plots_v3.ERROR_LEVELS)')
    a = ap.parse_args(argv)
    try:
        eps = [float(x) for x in a.eps.split(',') if x.strip()]
        rc, _ = run(a.json, a.out, a.norm, eps)
    except (InputError, ValueError, KeyError) as e:
        print(f'hermes_plots: ERROR: {e}', file=sys.stderr, flush=True); return 2
    return rc


if __name__ == '__main__':
    sys.exit(main())
