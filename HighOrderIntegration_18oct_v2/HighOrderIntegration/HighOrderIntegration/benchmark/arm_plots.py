"""benchmark/arm_plots.py -- the PER-ARM plot set of a HOI 1-D full-T campaign (Sanaa, OUTPUT_TREE_SPEC 23 Oct 2026, version 2).
Folders: benchmark/arm_tree.py (the one arm -> folder table, the kind / group folder names in words). Every canvas holds ONE ML
arm at most: '..._vs_comparators' = this arm + base + comparators, '..._vs_base' / cost_breakdown = this arm + base,
net_calls_per_step = this arm; the base arm's folder holds the comparator plots only. NOTHING is recomputed (L009): every plotted
number is a column of a table the full-T job wrote, except net calls per step = n_NN / n_steps (two stored counters, the
formula on the axis). Comparator costs are plotted as they are in the tables (not re-priced).

  inputs (--tables: one folder with, per (group, M), the full-T job's tables):
    rows_<g>_M<M>.csv, compare_<g>_M<M>_{cells,order,stability_limits,equal_error}.csv
  python -m HighOrderIntegration.benchmark.arm_plots --tables DIR --root R --job-id J --run-date YYYY-MM-DD [--run-time HHMM]
         [--scheme-rules TAG] [--campaign C] [--arms k1,k2] [--workers N] [--dry-run]
Population on every canvas: stable, non-rejected rungs. Arms in the rows that are not in the arm table are listed and NOT
plotted. Exit 0 ok; 2 inputs (no table, mixed cost conventions / scheme rules, an --arms key not in the table); 3 an arm with rows
got 0 PNG, a kind with plottable data wrote 0 PNG, or a cost breakdown failed its sum check (never a silent success)."""
import os, re, sys, csv, json, math, hashlib, argparse, collections, datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from . import arm_tree as AT
from . import main_plots_v3 as MP
from . import ledger as LG
from . import gm_style as GM
from ..io.naming import physics_label
from ..ml.training import splits
from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import fullT_plots as FP

DPI = 150
YCOST = GM.WORK
XERR = GM.ERR_T
PPS_DEF = 'passes_per_step = (nnewton - nnewton_start) / nsteps: start phase EXCLUDED'   # = evaluate.PPS_DEF (tests check)
COMPARATORS = [c for p in MP.PAIRS for c in p]
COMP_HUE = MP.COMP_HUE
_DRAWN = []              # per arm (reset in do_arm): (canvas path, comparator, points drawn) of the cost canvases -> manifest
_SAVE_HOOKS = []          # callables (fig, path) run on each finished figure before it is saved (the tests inspect the canvas)
STEM_RE = re.compile(r'^compare_(?P<group>[A-Za-z0-9]+)_M(?P<M>\d+)_cells\.csv$')
ROWS_RE = re.compile(r'^rows_(?P<group>[A-Za-z0-9]+)_M(?P<M>\d+)\.csv$')
f, tb, read_csv = MP.f, MP.tb, MP.read_csv


class InputError(ValueError):
    pass


def lp(path):
    """the path for a file operation: on Windows an absolute path of >= 240 characters gets the extended-length prefix (the
    laptop demo tree under the long scratchpad path); elsewhere, and in every printed / manifest path, the plain path"""
    a = os.path.abspath(path)
    if os.name == 'nt' and len(a) >= 240 and not a.startswith('\\\\?\\'): return '\\\\?\\' + a
    return path


# ------------------------------------------------------------------------------------------------ names / colours (one source)
def label(key):
    if key in GM.ARM_NAME: return GM.ARM_NAME[key]          # HERM / HERMES (group-meeting naming, gm_style)
    if key in FP.ARM_LABELS: return FP.ARM_LABELS[key]
    lab = AT.ARMS.get(key, {}).get('label')
    if not lab: raise InputError(f'arm {key!r}: no legend name in fullT_plots.ARM_LABELS nor in arm_tree.ARMS')
    return lab


def hue(key):
    if key in GM.ARM_NAME: return GM.color(GM.ARM_NAME[key])
    h = FP.ARM_HUE.get(label(key)) or AT.ARMS.get(key, {}).get('hue')
    if not h: raise InputError(f'arm {key!r}: no fixed colour in fullT_plots.ARM_HUE nor in arm_tree.ARMS')
    return h


def color_of(n):
    if n in COMP_HUE or n in GM.ARM_NAME: return GM.color(GM.name_of(n))
    return hue(n)
def shown(n): return n if n in COMP_HUE else label(n)


# ------------------------------------------------------------------------------------------------ inputs
_EQ = {}
def setting_info(family, setting):
    """(file stem in words, equation params) of a (family, setting kwargs json) -- splits.make_equation, the one definition"""
    k = (family, setting)
    if k not in _EQ:
        kw = json.loads(setting); eq = splits.make_equation(family, kw)
        _EQ[k] = (AT.setting_words(physics_label(eq).split('_')[1], kw), dict(eq.params, T=getattr(eq, 'T', None)))
    return _EQ[k]


def discover(tables):
    if not os.path.isdir(tables): raise InputError(f'--tables {tables}: no such folder')
    out = {}
    for fn in sorted(os.listdir(tables)):
        m = STEM_RE.match(fn) or ROWS_RE.match(fn)
        if not m: continue
        d = out.setdefault((m['group'], int(m['M'])), {})
        if fn.startswith('rows_'): d['rows'] = os.path.join(tables, fn)
        else:
            stem = os.path.join(tables, f'compare_{m["group"]}_M{m["M"]}')
            d.update(cells=stem + '_cells.csv', order=stem + '_order.csv', stability=stem + '_stability_limits.csv',
                     equal_error=stem + '_equal_error.csv')
    if not out: raise InputError(f'--tables {tables}: no rows_<group>_M<M>.csv nor compare_<group>_M<M>_cells.csv')
    return out


def load(tables):
    found = discover(tables); data = {}; arms = []; conv = set(); rules = set(); src = {}
    for (g, M), d in sorted(found.items()):
        AT.group_words(g, M)          # every group has words (else TreeError before anything is written)
        e = {}
        for k in ('rows', 'cells', 'order', 'stability', 'equal_error'):
            p = d.get(k); e[k] = read_csv(p) if p else []
            if p and os.path.isfile(p):
                with open(p, 'rb') as fh: src[os.path.abspath(p)] = hashlib.sha256(fh.read()).hexdigest()
        for r in e['rows']:
            if r.get('arm') and r['arm'] not in arms: arms.append(r['arm'])
            if r.get('cost_convention'): conv.add(r['cost_convention'])
            if r.get('scheme_rules'): rules.add(r['scheme_rules'])
        for r in e['cells']:
            if r.get('kind') == 'v3_arm' and r.get('method') not in arms: arms.append(r['method'])
        data[(g, M)] = e
    return dict(stems=data, arms=arms, conv=conv, rules=rules, sources=src)


# ------------------------------------------------------------------------------------------------ canvas helpers
def canvas_labels(fig):
    """the methods actually drawn: the part before ' | ' of every line / bar-container label of every axes"""
    out = set()
    for ax in fig.axes:
        labs = [l.get_label() for l in ax.get_lines()] + [c.get_label() for c in ax.containers]
        out |= {s.split(' | ')[0] for s in labs if s and not s.startswith('_')}
    return out


_ARM = [None]            # the arm whose folder is being drawn (set in do_arm); its implementation settings go to the CAPTION


def arm_caption(key=None):
    """the implementation settings of the HERMES arm (network, stop rule, gate) in words: caption only, never on the canvas"""
    key = key or _ARM[0]
    if key is None or key == AT.BASE: return ''
    a = AT.ARMS.get(key, {})
    return (f'HERMES = HERM with the NN2 increment correction inside the fixed-point iteration ({a.get("formula", "")}) '
            f'HERM = the plain fixed-point iteration of the same scheme, no network.')


def _save(fig, path, ttl, handles, ncol=1, bottom=None, cap=None):
    """header (3 lines: diagnostic title / case: equation / parameters), ONE shared legend below the axes, layout from the measured
    legend and header heights (no overlap), the old-name check (gm_style.check_canvas), PNG, caption appended to captions.txt"""
    GM.finalize(fig, ttl, handles, ncol)
    for h in _SAVE_HOOKS: h(fig, path)
    GM.check_canvas(fig, path)
    os.makedirs(lp(os.path.dirname(path)), exist_ok=True); fig.savefig(lp(path), dpi=DPI, **GM.SAVE_KW); plt.close(fig)
    if cap: GM.caption(lp(path), cap)
    return path


def _single(w=5.2, h=6.4):
    GM.apply_rc()
    fig, ax = plt.subplots(figsize=(w, h)); return fig, ax


def _style(n):
    s = GM.style(shown(n)) if (n in COMP_HUE or n in GM.ARM_NAME) else None
    if s is None:
        if n == AT.BASE: return dict(lw=1.3, ls='-', marker='o', ms=3.0, zorder=3)
        return dict(lw=1.8, ls='-', marker='D', ms=3.6, zorder=4)
    s.pop('color', None); s['zorder'] = 2 if n in COMP_HUE else (3 if n == AT.BASE else 4)
    return s


def _line(ax, xs, ys, n, lab=None, **kw):
    st = dict(_style(n)); st.update(kw)
    ax.plot(xs, ys, color=color_of(n), label=lab or n, **st)


def _proxy(n, text=None, **kw):
    st = dict(_style(n)); st.pop('zorder'); st.update(kw)
    return Line2D([0], [0], color=color_of(n), label=text or shown(n), **st)


def _ok(r): return tb(r.get('stable')) and not tb(r.get('rejected_regime'))


def _pts(rs, xkey, yfn, positive=True):
    """(xs, ys) of the stable, non-rejected rows sorted by x; positive: drop y <= 0 (log axes)"""
    P = []
    for r in rs:
        if not _ok(r): continue
        x, y = f(r.get(xkey)), yfn(r)
        if not (x > 0) or not math.isfinite(y) or (positive and not y > 0): continue
        P.append((x, y))
    P.sort()
    return [p[0] for p in P], [p[1] for p in P]


def _rejected_pts(rs, xkey, yfn):
    """(xs, ys) of the stable rows in the rejected regime (drawn as crosses, kept off the curves)"""
    P = sorted((f(r.get(xkey)), yfn(r)) for r in rs if tb(r.get('stable')) and tb(r.get('rejected_regime')))
    P = [p for p in P if p[0] > 0 and math.isfinite(p[1]) and p[1] > 0]
    return [p[0] for p in P], [p[1] for p in P]


def _by_setting(rows, col):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows: by[(r.get('family'), r.get('setting'))][r.get(col)].append(r)
    return by


def _who(key): return (AT.BASE,) if key == AT.BASE else (key, AT.BASE)
def _whoc(key, comparator_base=True): return _who(key) if comparator_base else (key,)    # the ML methods on a vs-comparators canvas


def _png(root, campaign, key, kind, run, group, stem):
    return os.path.join(AT.kind_dir(root, campaign, key, kind, run), group, stem + '.png')


def cost_of(r):
    """the plotted cost of a cell: C_meas; a comparator cell whose C_meas is empty (rows on the old cost definition, the M = 256
    comparator rows) is plotted AS STORED, its Cmeas_olddef (Sanaa, 23 Oct: comparators not re-priced for now; said in the caption)"""
    v = f(r.get('Cmeas'))
    if not math.isfinite(v) and r.get('kind') == 'comparator': v = f(r.get('Cmeas_olddef'))
    return v


def _why(rs, what):
    """why a comparator has no point on a canvas (for skipped_comparators.json)"""
    if not rs: return 'no row for this setting'
    return 'no stable, non-rejected rung with a finite value'


def fallback_index(rows):
    """{(family, setting, arm, Nt): nsubfb} of the rows table: the run-status of every HERM / HERMES rung"""
    out = {}
    for r in rows or []:
        try: out[(r.get('family'), r.get('setting'), r.get('arm'), int(round(f(r.get('Nt')))))] = f(r.get('nsubfb'))
        except (TypeError, ValueError): pass
    return out


def _status(r, n, fbi):
    if tb(r.get('rejected_regime')): return GM.STATUS_REJECTED
    if n in COMP_HUE: return GM.STATUS_PRIMARY
    try: nf = fbi.get((r.get('family'), r.get('setting'), n, int(round(f(r.get('Nt'))))), math.nan)
    except (TypeError, ValueError): nf = math.nan
    if not math.isfinite(nf): nf = f(r.get('nsubfb'))
    return GM.STATUS_FALLBACK if (math.isfinite(nf) and nf > 0) else GM.STATUS_PRIMARY


def _status_points(ax, rs, n, xkey, yfn, fbi, statuses):
    """the run-status markers of every stable rung of method n (fallback half-filled, rejected crossed), over the curve"""
    for r in rs:
        if not tb(r.get('stable')): continue
        x, y = f(r.get(xkey)), yfn(r)
        if not (x > 0 and math.isfinite(y) and y > 0): continue
        s = _status(r, n, fbi)
        if s == GM.STATUS_PRIMARY: continue
        ax.plot([x], [y], zorder=6, label=f'{n} | {s}', **GM.status_marker(shown(n), s)); statuses.add(s)


def _common_limits(axes, pad=1.25):
    """the same x and y limits on every panel of one case (log axes; an inverted axis stays inverted)"""
    xs = [v for ax in axes for l in ax.get_lines() for v in l.get_xdata() if isinstance(v, (int, float)) and v > 0 and math.isfinite(v)]
    ys = [v for ax in axes for l in ax.get_lines() for v in l.get_ydata() if isinstance(v, (int, float)) and v > 0 and math.isfinite(v)]
    for ax in axes:
        if xs:
            lo, hi = min(xs) / pad, max(xs) * pad
            ax.set_xlim((hi, lo) if ax.xaxis_inverted() else (lo, hi))
        if ys: ax.set_ylim(min(ys) / pad, max(ys) * pad)


def _dt5_guide(ax, xs, ys, handles):
    """a short Delta t^5 guide (half a decade in Delta t) below the finest HERMES / HERM point of a temporal-convergence panel"""
    P = sorted((x, y) for x, y in zip(xs, ys) if x > 0 and y > 0)
    if len(P) < 2: return
    x0, y0 = P[0]; x1 = x0 * 10 ** 0.5
    ax.plot([x0, x1], [y0 / 4, y0 / 4 * (x1 / x0) ** 5], color='0.45', lw=0.9, ls=':', zorder=1, label='_dt5')
    if not any(getattr(h, 'get_label', lambda: '')() == r'$\propto\Delta t^{5}$ guide' for h in handles):
        handles.append(Line2D([0], [0], color='0.45', lw=0.9, ls=':', label=r'$\propto\Delta t^{5}$ guide'))


# ------------------------------------------------------------------------------------------------ captions (implementation settings)
CAP_WP = ('x: {err}; y: {work}. Log axes, error decreasing to the right on every work-precision plot. {stat} Population: every '
          'stable rung of the step ladder of this case (dt = T / N_t). Comparator work is plotted as stored in the campaign tables '
          '(not re-priced); where a comparator row carries no work on the current definition (the M = 256 comparator rows) its '
          'stored work on the previous definition is plotted. A comparator with no stable run is named in its panel title '
          '("no stable run"). The same axis limits are used on every panel of the case.')
CAP_STATUS = ('Run status: filled = completed by the primary solver; half-filled = completed with the fallback on some steps (a step '
              'whose fixed-point iteration is rejected is redone as five sub-steps dt/16, dt/16, dt/8, dt/4, dt/2); cross = rungs in '
              'the rejected (fallback-dominated) regime, drawn but kept off the curves and fits.')
CAP_ORDER = ('x: dt = T / N_t; y: {err}. Log-log axes. p-hat in the legend = the stored least-squares slope of log eps_T on log dt '
             'over the fit window of the order table; the points entering p-hat sit on the pale band of their curve (the fit window '
             'dt_min..dt_max). {stat} Fallback-assisted rungs are kept visible (half-filled) and enter the fit when they lie in the '
             'window; rejected-regime rungs never do. The dotted segment is a short dt^5 guide.')


def _caps(kind, M=None):
    stat = CAP_STATUS
    if kind.startswith('cost_vs_error'): s = CAP_WP.format(err=GM.ERR_T_WORDS, work=GM.WORK_WORDS, stat=stat)
    elif kind.startswith('order_of_accuracy'): s = CAP_ORDER.format(err=GM.ERR_T_WORDS, stat=stat)
    else: s = ''
    return (s + ' ' + arm_caption()).strip()


# ------------------------------------------------------------------------------------------------ ladder kinds (cells)
TITLE = {'cost_vs_error_vs_comparators': 'Work' + GM.DASH + 'precision comparison', 'cost_vs_error_vs_base': 'Work' + GM.DASH + 'precision comparison',
         'cost_vs_error_base_only': 'Work' + GM.DASH + 'precision', 'order_of_accuracy_vs_comparators': 'Temporal convergence',
         'order_of_accuracy_vs_base': 'Temporal convergence', 'order_of_accuracy_base_only': 'Temporal convergence',
         'passes_per_step_vs_base': 'Iteration work per time step', 'passes_per_step_base_only': 'Iteration work per time step',
         'fallbacks_vs_base': 'Time steps requiring fallback', 'net_calls_per_step': 'Network evaluations per time step',
         'cost_breakdown': 'Work by operation', 'largest_stable_step_vs_comparators': 'Largest tested time step completed',
         'largest_stable_step_vs_base': 'Largest tested time step completed', 'largest_stable_step_base_only': 'Largest tested time step completed',
         'cost_vs_M_at_equal_error_vs_comparators': 'Cost ratio at common error against resolution'}


def ladder_canvas(ax, meth, names, what, fbi, fitwin=None, handles=None):
    """one work-precision ('cost') or temporal-convergence ('order') panel: curves of `names` over their stable, non-rejected
    rungs, run-status markers, fit-window bands (order); returns (drawn names, statuses)"""
    XY = {'cost': lambda rs: _pts(rs, 'err', cost_of), 'order': lambda rs: _pts(rs, 'dt', lambda r: f(r.get('err')))}
    yfn = cost_of if what == 'cost' else (lambda r: f(r.get('err')))
    xkey = 'err' if what == 'cost' else 'dt'
    drawn, statuses = [], set()
    for n in names:
        rs = meth.get(n, []); xs, ys = XY[what](rs)
        if xs:
            _line(ax, xs, ys, n); drawn.append(n)
            if what == 'order' and fitwin and (n in fitwin):
                lo, hi = fitwin[n]
                w = [(x, y) for x, y in zip(xs, ys) if lo * (1 - 1e-9) <= x <= hi * (1 + 1e-9)]
                if len(w) >= 2: ax.plot(*zip(*w), color=color_of(n), lw=6.0, alpha=0.18, solid_capstyle='round', zorder=1, label='_fitband')
        _status_points(ax, rs, n, xkey, yfn, fbi, statuses)
        rx, ry = _rejected_pts(rs, xkey, yfn)
        if rx: statuses.add(GM.STATUS_REJECTED)
    MP.square_log(ax)
    if what == 'cost': ax.set_xlabel(GM.ERR_T); ax.set_ylabel(GM.WORK_SHORT); ax.invert_xaxis()
    else: ax.set_xlabel(GM.DT); ax.set_ylabel(GM.ERR_T)
    return drawn, statuses


def _fitwin(order_rows, st):
    out = {}
    for r in order_rows:
        if r.get('setting') != st: continue
        lo, hi = f(r.get('dt_min')), f(r.get('dt_max'))
        if lo > 0 and hi > 0: out[r.get('method')] = (lo, hi)
    return out


def ladder_kinds(key, g, M, cells, order, root, campaign, run, kinds, skips, comparator_base=True, rows=None):
    """cost_vs_error_vs_comparators / order_of_accuracy_vs_comparators (2 x 2 panels: HERMES (+ HERM) + one comparator pair per
    panel, common limits) and, for an ML arm, cost_vs_error_vs_base (one panel: HERMES + HERM); rows: the rows table (run status)"""
    wc = _whoc(key, comparator_base); fbi = fallback_index(rows)
    by = _by_setting(cells, 'method')
    p = {(r.get('setting'), r.get('method')): f(r.get('order')) for r in order}
    XY = {'cost': lambda rs: _pts(rs, 'err', cost_of), 'order': lambda rs: _pts(rs, 'dt', lambda r: f(r.get('err')))}
    out, exp = collections.defaultdict(list), set()
    gw = AT.group_words(g, M)
    for (fam, st), meth in sorted(by.items()):
        jobs = [(k, w) for k, w in (('cost_vs_error_vs_comparators', 'cost'), ('order_of_accuracy_vs_comparators', 'order'),
                                     ('cost_vs_error_vs_base', 'cost')) if k in kinds]
        if not XY['cost'](meth.get(key, []))[0] and not XY['order'](meth.get(key, []))[0]: continue
        stem, params = setting_info(fam, st); fw = _fitwin(order, st)
        def text(n, what):
            if what != 'order': return shown(n)
            v = p.get((st, n), math.nan)
            return rf'{shown(n)} ($\hat p={v:.2f}$)' if math.isfinite(v) else shown(n)
        for kind, what in jobs:
            if not XY[what](meth.get(key, []))[0]: continue
            ttl = GM.header(TITLE[kind], fam, params, M)
            if kind.endswith('_vs_base'):
                exp.add(kind)
                fig, ax = _single(); drawn, sts = ladder_canvas(ax, meth, _who(key), what, fbi)
                round_log_ticks(ax, [x for l in ax.get_lines() for x in l.get_xdata()], 'x')
                round_log_ticks(ax, [x for l in ax.get_lines() for x in l.get_ydata()], 'y')
                hs = [_proxy(n, text(n, what)) for n in drawn] + GM.status_proxies(sts)
                out[kind].append(_save(fig, _png(root, campaign, key, kind, run, gw, stem), ttl, hs, cap=_caps(kind)))
                continue
            GM.apply_rc(); fig, axes = plt.subplots(2, 2, figsize=(8.6, 9.0)); axes = list(axes.ravel()); drawn = []; sts = set(); guide = []
            for ax, pair in zip(axes, MP.PAIRS):
                d, s = ladder_canvas(ax, meth, wc + tuple(pair), what, fbi, fw if what == 'order' else None)
                sts |= s
                for n in d:
                    if n not in drawn: drawn.append(n)
                    if n in COMP_HUE and what == 'cost': _DRAWN.append((AT.group_words(g, M), stem, n, len(XY[what](meth.get(n, []))[0])))
                miss = [c for c in pair if c not in d]
                for c in miss: skips.append(dict(kind=kind, comparator=c, group=g, M=M, setting=stem, reason=_why(meth.get(c, []), what)))
                ax.set_title(' / '.join(pair) + (' (' + ', '.join(miss) + ': no stable run)' if miss else ''), fontsize=8)
                if what == 'order':
                    xs, ys = XY['order'](meth.get(key, []))
                    _dt5_guide(ax, xs, ys, guide)
            if not any(n in COMP_HUE for n in drawn):      # no comparator at all on this canvas: not written (listed as skipped)
                plt.close(fig); continue
            _common_limits(axes)
            exp.add(kind)
            names = [n for n in wc if n in drawn] + [c for c in COMPARATORS if c in drawn]
            hs = [_proxy(n, text(n, what)) for n in names] + GM.status_proxies(sts) + guide
            out[kind].append(_save(fig, _png(root, campaign, key, kind, run, gw, stem), ttl, hs, ncol=3, cap=_caps(kind)))
    return out, exp


def tick_name(n):
    """a method's tick label: the scheme name for a comparator; HERM / HERMES for our arms"""
    return shown(n)


def round_log_ticks(ax, vals, axis='y', pad=1.15):
    """a log axis holding fewer than 3 powers of ten gets ROUND labelled ticks (m x 10^k, m from the coarsest mantissa set giving
    >= 3 inside the data range +- pad) and no minor labels (the default minor labels of a 1-2 decade axis overlap); >= 3 powers of
    ten: the default decade labels with the minor labels switched off. The axis orientation (inverted or not) is kept."""
    from matplotlib.ticker import NullFormatter, NullLocator
    v = [x for x in vals if isinstance(x, (int, float)) and x > 0 and math.isfinite(x)]
    if not v: return
    A = ax.xaxis if axis == 'x' else ax.yaxis
    A.set_minor_formatter(NullFormatter())
    lo, hi = min(v) / pad, max(v) * pad
    if sum(1 for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1) if lo <= 10.0 ** k <= hi) >= 3: return
    t = []
    for _ in range(8):                      # a narrow span (one point, one rung) is widened until >= 3 round ticks fit
        for mant in ((1, 2, 5), (1, 2, 3, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 7.5, 8, 9)):
            t = sorted({m * 10.0 ** k for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1) for m in mant})
            t = [x for x in t if lo <= x <= hi]
            if len(t) >= 3: break
        if len(t) >= 3: break
        lo, hi = lo / 1.3, hi * 1.3
    inv = ax.xaxis_inverted() if axis == 'x' else ax.yaxis_inverted()
    lim = (hi, lo) if inv else (lo, hi)
    (ax.set_xlim if axis == 'x' else ax.set_ylim)(*lim)
    A.set_minor_locator(NullLocator())
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(t); (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)([f'{x:g}' for x in t])


def log_ticks(ax, vals, n=4, axis='y'):
    """a log axis whose data span less than 3 decades gets explicit round ticks (>= 3 labelled values, round_log_ticks)"""
    v = [x for x in vals if x > 0 and math.isfinite(x)]
    if not v: return
    lo, hi = min(v), max(v)
    if hi / lo >= 1000: return
    if hi / lo < 1.2: lo, hi = lo / 1.1, hi * 1.1
    round_log_ticks(ax, [lo, hi], axis)


CAP_STABLE = ('Horizontal dot plot, one row per method: x = the largest time step dt = T / N_t of the tested ladder that the method '
              'completed (stable rung, the stability table of the campaign); every method has the same ladder. Hollow = the run '
              'completed at the largest step tested (no unstable rung: a lower bound). Half-filled = that largest completed run of '
              'HERM / HERMES needed the fallback on some steps (rows table, n_subfb > 0); filled = completed by the primary solver. '
              'A method with no stable rung is listed in skipped_comparators.json and not drawn.')


def stable_dot_canvas(ax, names, val, fb):
    """horizontal dot plot: y = method rows, x = Delta t_max (log); val(n) -> (dt, lower bound?); fb(n) -> fallback at dt_max?"""
    got, sts, rows_ = [], set(), []
    for n in names:
        v, lb = val(n)
        if not v > 0: continue
        rows_.append(n)
    for i, n in enumerate(rows_):
        v, lb = val(n); y = len(rows_) - 1 - i
        s = GM.STATUS_BOUND if lb else (GM.STATUS_FALLBACK if fb(n) else GM.STATUS_PRIMARY)
        kw = GM.status_marker(shown(n), s, ms=8.0)
        if lb and fb(n): kw.update(fillstyle='bottom', mfc='white', mfcalt='white')
        ax.plot([v], [y], zorder=3, label=n, **kw); got.append(v); sts.add(s)
        ax.axhline(y, color='0.85', lw=0.6, zorder=0)
    ax.set_xscale('log'); ax.set_yticks(range(len(rows_))); ax.set_yticklabels([tick_name(n) for n in reversed(rows_)])
    ax.set_ylim(-0.7, len(rows_) - 0.3)
    if got: ax.set_xlim(min(got) / 2.5, max(got) * 2.5); log_ticks(ax, got, axis='x')
    ax.set_xlabel(r'largest completed time step $\Delta t_{\max}$'); ax.grid(True, axis='x', lw=0.3, alpha=0.5)
    return rows_, sts


def stable_step_kind(key, g, M, stab, root, campaign, run, skips, rows=None):
    """largest_stable_step_vs_comparators: per setting ONE horizontal dot plot, one row per method (HERMES, HERM, every
    comparator): dt_max_stable of the stability table; hollow = no unstable rung (completed at the largest step tested)"""
    by = _by_setting(stab, 'method'); out, exp = [], False; gw = AT.group_words(g, M)
    rb = _by_setting(rows or [], 'arm')
    for (fam, st), meth in sorted(by.items()):
        def val(n):
            rs = meth.get(n, [])
            return (f(rs[0].get('dt_max_stable')), f(rs[0].get('unstable')) == 0) if rs else (math.nan, False)
        def fb(n):
            v = val(n)[0]
            return any(abs(f(r.get('dt')) - v) <= 1e-9 * v and f(r.get('nsubfb')) > 0 for r in rb.get((fam, st), {}).get(n, []))
        if not val(key)[0] > 0: continue
        exp = True; stem, params = setting_info(fam, st)
        names = list(_who(key)) + [c for c in COMPARATORS]
        for c in COMPARATORS:
            if not val(c)[0] > 0: skips.append(dict(kind='largest_stable_step_vs_comparators', comparator=c, group=g, M=M, setting=stem,
                                                    reason='no row for this setting' if not meth.get(c) else 'no stable rung'))
        fig, ax = _single(5.6, 5.6)
        drawn, sts = stable_dot_canvas(ax, names, val, fb)
        hs = GM.status_proxies(sts)
        out.append(_save(fig, _png(root, campaign, key, 'largest_stable_step_vs_comparators', run, gw, stem),
                         GM.header(TITLE['largest_stable_step_vs_comparators'], fam, params, M), hs, ncol=1, cap=(CAP_STABLE + ' ' + arm_caption()).strip()))
    return out, exp


def equal_error_ratio(cells, fam, st, arm, comp, col='Cmeas_olddef'):
    """the equal-error cost ratio of evaluate.compare (median over the comparator's stable non-rejected rungs of the arm's C_meas
    at the comparator's error, by evaluate._cost_at: the production interpolation), with the comparator's cost read from col.
    col='Cmeas_olddef': a comparator whose C_meas is empty (old cost definition), its cost as stored -- used only where the
    table's ratio is NaN for that reason. col='Cmeas' reproduces the table (checked in the tests)."""
    import numpy as np
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    num = lambda r, k: f(r.get(k))
    sel = [r for r in cells if r.get('family') == fam and r.get('setting') == st and _ok(r) and num(r, 'err') > 0]
    A = [dict(err=num(r, 'err'), Cmeas=num(r, 'Cmeas')) for r in sel if r.get('method') == arm]
    B = [r for r in sel if r.get('method') == comp]
    if not B or (col != 'Cmeas' and any(math.isfinite(num(b, 'Cmeas')) for b in B)): return math.nan
    rat = [E._cost_at(A, num(b, 'err'), 'Cmeas') / num(b, col) for b in B if num(b, col) > 0]
    rat = [x for x in rat if math.isfinite(x)]
    return float(np.median(rat)) if rat else math.nan


def ee_cases(D):
    """per (test group words over every M, family, setting stem): {(method, comparator): {M: ratio}} + the equation params.
    Ratio = the equal_error table's Cmeas_ratio_arm_over_comp; where it is NaN because the comparator's cost is on the old
    definition only, the same ratio on its stored cost (equal_error_ratio)"""
    by = collections.defaultdict(dict)
    for (g, M), e in D['stems'].items():
        for r in e['equal_error']:
            v = f(r.get('Cmeas_ratio_arm_over_comp'))
            if not (math.isfinite(v) and v > 0) and r.get('comparator') in COMP_HUE:
                v = equal_error_ratio(e['cells'], r.get('family'), r.get('setting'), r.get('arm'), r.get('comparator'))
            if not (math.isfinite(v) and v > 0) or r.get('comparator') not in COMP_HUE: continue
            stem, params = setting_info(r.get('family'), r.get('setting'))
            k = (AT.group_words(g), r.get('family'), stem); by[k]['_params'] = params; by[k]['_family'] = r.get('family')
            by[k].setdefault((r.get('arm'), r.get('comparator')), {})[int(r.get('M') or M)] = v
    return by


CAP_COST_M = ('y = C_HERMES(eps_T) / C_j(eps_T), the work of HERMES over the work of comparator j at a common final-time error: for '
              'every stable, non-rejected rung of j, the work of HERMES at the error eps_T of that rung is interpolated log-log '
              'between the two HERMES rungs that bracket it (never extrapolated) and divided by the work of the j rung; the plotted '
              'value is the median over the rungs of j (the campaign equal-error table). Below the dashed unity line HERMES is '
              'cheaper. x = the grid resolution M (one case, every M of the campaign). Solid line: the first comparator of the '
              'panel, dashed: the second. A gap = no common error range at that M (comparison unavailable). Work in RHS evaluation '
              'equivalents; comparator work as stored (not re-priced; the M = 256 comparator rows on the previous definition).')


def cost_vs_M_kind(key, ee, root, campaign, run, skips, comparator_base=True):
    """cost_vs_M_at_equal_error_vs_comparators: C_HERMES(eps_T) / C_j(eps_T) vs M, panels = comparator pairs, solid = first
    comparator, dashed = second; gaps where a comparison is unavailable; unity guide"""
    out, exp = [], False; wc = (key,) if key != AT.BASE else (AT.BASE,)
    for (gw, fam, stem), d in sorted(ee.items()):
        if not any(a == key for k in d if k not in ('_params', '_family') for a in (k[0],)): continue
        exp = True; GM.apply_rc(); fig, axes = plt.subplots(2, 2, figsize=(8.6, 9.2)); axes = list(axes.ravel()); drawn = []
        Ms = sorted({M for k, pts in d.items() if k not in ('_params', '_family') and k[0] in wc for M in pts})
        ys_all = []
        for ax, pair in zip(axes, MP.PAIRS):
            miss = []
            for n in wc:
                for c, ls in zip(pair, ('-', '--')):
                    pts = d.get((n, c))
                    if not pts:
                        miss.append(c)
                        skips.append(dict(kind='cost_vs_M_at_equal_error_vs_comparators', comparator=c, group=gw, M='all', setting=stem,
                                          reason='no finite equal-error ratio in the table'))
                        continue
                    ys = [pts.get(m, math.nan) for m in Ms]
                    st_ = GM.style(c); ax.plot(Ms, ys, color=st_['color'], ls=ls, lw=1.4, marker=st_['marker'], ms=4.5, label=f'{n} | {c}')
                    drawn.append((n, c)); ys_all += [y for y in ys if math.isfinite(y)]
            ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.minorticks_off()
            ax.set_xlim(min(Ms) / 1.3, max(Ms) * 1.3); ax.set_box_aspect(1); ax.grid(True, lw=0.3, alpha=0.5); ax.set_xlabel(r'$M$')
            GM.unity(ax)
            ax.set_title(f'$j$ = {pair[0]} (solid), {pair[1]} (dashed)' + (f' ({", ".join(miss)}: unavailable)' if miss else ''), fontsize=7.6)
            ax.set_ylabel(GM.ratio_label(GM.HERMES if key != AT.BASE else GM.HERM, 'j'))
        if not drawn: plt.close(fig); continue
        for ax in axes:
            if ys_all: ax.set_ylim(min(ys_all + [1.0]) / 1.6, max(ys_all + [1.0]) * 1.6); log_ticks(ax, ys_all + [1.0])
        hs = [Line2D([0], [0], color=GM.style(c)['color'], marker=GM.style(c)['marker'], lw=1.4, label=c) for c in COMPARATORS if any(x[1] == c for x in drawn)]
        hs.append(Line2D([0], [0], color='0.25', lw=0.8, ls='--', label='unity (equal work)'))
        out.append(_save(fig, _png(root, campaign, key, 'cost_vs_M_at_equal_error_vs_comparators', run, gw, stem),
                         GM.header(TITLE['cost_vs_M_at_equal_error_vs_comparators'], d.get('_family'), d['_params']), hs, ncol=5,
                         cap=(CAP_COST_M + ' ' + arm_caption()).strip()))
    return out, exp


# ------------------------------------------------------------------------------------------------ row kinds (ML arms only)
def _fb_frac(r):
    n = f(r.get('nsteps')); return f(r.get('nsubfb')) / n if n > 0 else math.nan


ROW_KINDS = {
    'passes_per_step_vs_base': (lambda r: f(r.get('passes_per_step')), GM.ITERS, 'linear', False, True),
    'fallbacks_vs_base': (_fb_frac, GM.FALLBACK_FRAC, 'fraction', False, True),
    'net_calls_per_step': (lambda r: f(r.get('nNN')) / f(r.get('nsteps')) if f(r.get('nsteps')) > 0 else math.nan, GM.NETS, 'linear', False, False),
}
CAP_ROWS = {
    'passes_per_step_vs_base': ('y = mean fixed-point iterations per time step = (all iterations of the run - those of the start phase) '
                                '/ N_t, N_t the number of main time steps of size dt = T / N_t (start phase excluded from numerator and '
                                'denominator); iterations of rejected attempts and of fallback sub-steps are included in the numerator, '
                                'a step is counted once in the denominator whatever its attempts.'),
    'fallbacks_vs_base': ('y = n_fb / N_t, the fraction of attempted main time steps that needed the fallback (the step redone as five '
                          'sub-steps dt/16, dt/16, dt/8, dt/4, dt/2); denominator N_t = main time steps of size dt = T / N_t, each '
                          'counted once (start phase excluded); a redone step is counted once in n_fb, its sub-steps and rejected '
                          'attempts are not counted as extra steps. A fraction, so runs with different N_t compare directly.'),
    'net_calls_per_step': ('y = n_NN / N_t, all network forward evaluations of the run (rejected attempts and fallback sub-steps '
                           'included) over the N_t main time steps; HERM evaluates no network.'),
}


def row_kind(key, kind, g, M, rows, root, campaign, run):
    yfn, ylab, yscale, positive, with_base = ROW_KINDS[kind]
    by = _by_setting(rows, 'arm'); out, exp = [], False; gw = AT.group_words(g, M)
    who = (key, AT.BASE) if with_base else (key,)
    for (fam, st), arms in sorted(by.items()):
        if not _pts(arms.get(key, []), 'dt', yfn, positive)[0]: continue
        exp = True; stem, params = setting_info(fam, st)
        fig, ax = _single(); drawn = []; sts = set()
        for n in who:
            xs, ys = _pts(arms.get(n, []), 'dt', yfn, positive)
            if xs: _line(ax, xs, ys, n); drawn.append(n)
            for r in arms.get(n, []):
                if not tb(r.get('stable')): continue
                x, y = f(r.get('dt')), yfn(r)
                if not (x > 0 and math.isfinite(y)): continue
                s = GM.STATUS_REJECTED if tb(r.get('rejected_regime')) else (GM.STATUS_FALLBACK if f(r.get('nsubfb')) > 0 else GM.STATUS_PRIMARY)
                if s != GM.STATUS_PRIMARY: ax.plot([x], [y], zorder=6, label=f'{n} | {s}', **GM.status_marker(shown(n), s)); sts.add(s)
        ax.set_xscale('log'); round_log_ticks(ax, [x for l in ax.get_lines() for x in l.get_xdata()], 'x')
        if yscale == 'fraction':
            top = max([y for l in ax.get_lines() for y in l.get_ydata() if math.isfinite(y)] + [0.0])
            ax.set_ylim(-0.02, max(0.1, min(1.02, top * 1.15 + 0.02)))
        ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5); ax.set_xlabel(GM.DT); ax.set_ylabel(ylab)
        hs = [_proxy(n) for n in drawn] + GM.status_proxies(sts)
        cap = (CAP_ROWS[kind] + ' ' + CAP_STATUS + ' ' + arm_caption()).strip()
        out.append(_save(fig, _png(root, campaign, key, kind, run, gw, stem), GM.header(TITLE[kind], fam, params, M), hs, cap=cap))
    return out, exp


COMP_COLORS = ('#4c78a8', '#f58518', '#54a24b', '#e45756', '#72b7b2', '#b279a2', '#ff9da6', '#9d755d', '#bab0ac', '#eeca3b', '#2f4b7c')
BK_COLOR = '#d9d9d9'
COMPONENT_WORDS = dict(AT.COST_COMPONENT_WORDS, **{'pass': 'fixed-point iterations (incl. network forward)', 'bookkeeping': 'bookkeeping (excluded from the work)'})


def components(cols):
    """the kept cost components: C_<c> with a T_<c> partner, minus ledger.BK_COMPONENT / FEAT_COMPONENT (never in Cmeas under the
    cost convention) and the old-definition _ledgerv1 copies"""
    cs = set(cols)
    return [c for c in cols if c.startswith('C_') and not c.endswith('_ledgerv1') and f'T_{c[2:]}' in cs
            and c[2:] not in (LG.BK_COMPONENT, LG.FEAT_COMPONENT)]


def comp_color(col):
    """a fixed colour per cost component (its place in arm_tree.COST_COMPONENT_WORDS), the same on every canvas"""
    return COMP_COLORS[list(AT.COST_COMPONENT_WORDS).index(col[2:]) % len(COMP_COLORS)]


def component_words(col):
    """C_<component> -> its plain-English name (arm_tree.COST_COMPONENT_WORDS, the one table); an unknown one is refused"""
    c = col[2:] if col.startswith('C_') else col
    if c not in AT.COST_COMPONENT_WORDS: raise InputError(f'cost component {c!r} has no plain-English name in arm_tree.COST_COMPONENT_WORDS')
    return COMPONENT_WORDS[c]


CAP_BREAKDOWN = ('Paired stacks at each dt = T / N_t: left bar HERM (solid outline), right bar HERMES (hatched); fill colour = the work '
                 'component. Each stack is C_c / C_total with C_total = the work of the work-precision plots (the components sum to it, '
                 'checked to 1e-9), so the coloured part reaches 1 (the line). The bookkeeping that the work excludes (norms, stop '
                 'tests) is drawn in grey ABOVE the 100 % line, outside the stack. The network forward pass is not a separate '
                 'component in the run ledger: it is inside the fixed-point iteration component (arithmetic price). Feature builds '
                 'are not counted.')


def breakdown_kind(key, g, M, rows, root, campaign, run, rtol=1e-9):
    """cost_breakdown: per rung, paired stacks C_<c>/C_meas of HERM (outline) and HERMES (hatched), the excluded bookkeeping in grey
    above 1. L003: the kept components must sum to C_meas (rel 1e-9) on every drawn row, else the canvas is refused and reported"""
    if not rows: return [], False, []
    comps = components(list(rows[0].keys())); by = _by_setting(rows, 'arm'); out, exp, bad = [], False, []
    who = (AT.BASE, key); gw = AT.group_words(g, M)
    for (fam, st), arms in sorted(by.items()):
        sel = {n: [r for r in arms.get(n, []) if _ok(r) and f(r.get('Cmeas')) > 0 and f(r.get('dt')) > 0] for n in who}
        if not sel[key]: continue
        exp = True; stem, params = setting_info(fam, st)
        broken = [(n, r.get('label')) for n in who for r in sel[n] if abs(sum(f(r.get(c)) for c in comps) - f(r['Cmeas'])) > rtol * f(r['Cmeas'])]
        if broken: bad.append((g, M, stem, broken[:3])); continue
        dts = sorted({f(r['dt']) for n in who for r in sel[n]}, reverse=True)
        used = [c for c in comps if any(f(r.get(c)) > 0 for n in who for r in sel[n])]     # zero on every bar: dropped
        names_ = [component_words(c) for c in used]
        fig, ax = _single(max(6.0, 0.62 * len(dts) + 2.4), 6.4); w = 0.4; top = 1.0
        for j, n in enumerate(who):
            at = {f(r['dt']): r for r in sel[n]}; xs = [i for i, d in enumerate(dts) if d in at]
            if not xs: continue
            xb = [x + (j - 0.5) * w for x in xs]; bottom = [0.0] * len(xs); hatch = None if n == AT.BASE else '////'
            for ci, c in enumerate(used + ['C_bookkeeping_excluded']):
                v = [f(at[dts[i]].get(c)) / f(at[dts[i]]['Cmeas']) for i in xs]
                v = [x if math.isfinite(x) else 0.0 for x in v]
                col = BK_COLOR if c == 'C_bookkeeping_excluded' else comp_color(c)
                ax.bar(xb, v, width=w * 0.92, bottom=bottom, color=col, edgecolor=color_of(n), linewidth=1.1, hatch=hatch, label=f'{n} | {c}')
                bottom = [b + x for b, x in zip(bottom, v)]
            top = max(top, max(bottom))
        ax.axhline(1.0, color='0.2', lw=0.8, label='_cmeas')
        ax.set_xticks(range(len(dts))); ax.set_xticklabels([f'{d:.2g}' for d in dts], rotation=45, ha='right', fontsize=7)
        ax.set_ylim(0, top * 1.05); ax.set_xlabel(GM.DT); ax.set_ylabel(r'share of the work, $C_c/C_{\mathrm{total}}$')
        hs = [Patch(facecolor='white', edgecolor=color_of(n), hatch=None if n == AT.BASE else '////', label=shown(n)) for n in who]
        hs += [Patch(facecolor=comp_color(c), label=nm) for c, nm in zip(used, names_)]
        hs.append(Patch(facecolor=BK_COLOR, label=COMPONENT_WORDS['bookkeeping']))
        out.append(_save(fig, _png(root, campaign, key, 'cost_breakdown', run, gw, stem), GM.header(TITLE['cost_breakdown'], fam, params, M), hs,
                         ncol=2, cap=(CAP_BREAKDOWN + ' ' + arm_caption()).strip()))
    return out, exp, bad


# ------------------------------------------------------------------------------------------------ files
def _write_csv(path, rows):
    if not rows: return None
    os.makedirs(lp(os.path.dirname(path)), exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys: keys.append(k)
    with open(lp(path), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=''); w.writeheader(); w.writerows(rows)
    return path


def _write_text(path, txt):
    os.makedirs(lp(os.path.dirname(path)), exist_ok=True)
    with open(lp(path), 'w', encoding='utf-8', newline='\n') as fh: fh.write(txt)
    return path


def readme_text(key, conv, campaign):
    a = AT.ARMS[key]; ref = a['reference']
    rf = AT.ARMS[ref]['title'] if ref else 'none (this is the reference)'
    return (f'{a["title"]}. {a["formula"]} Reference arm: {rf}. Each run of this arm has its own folder, named by the date, '
            f'time and scheme rules of the job. Cost: bookkeeping and feature builds are left out of C_meas; the bookkeeping is '
            f'shown separately in the cost breakdown. Comparator costs are plotted as stored (not re-priced).\n'
            f'Provenance: full-T arm key {key}; arm spec {a["spec"] or "(placeholder: no spec yet)"}; cost convention {conv}; '
            f'folder {a["folder"]}; per-run identity json/{campaign}/{a["folder"]}/<run>/run_identity.json.\n')


def stage_tables(D, key, root, campaign, run):
    cd = AT.arm_dir(root, 'csv', campaign, key, run); out = []
    for (g, M), e in sorted(D['stems'].items()):
        gw = AT.group_words(g, M)
        for name, rows, col in (('rows', e['rows'], 'arm'), ('cells', e['cells'], 'method'), ('order', e['order'], 'method'),
                                ('stability_limits', e['stability'], 'method'), ('equal_error', e['equal_error'], 'arm')):
            p = _write_csv(os.path.join(cd, f'{AT.TABLE_WORDS[name]}_{gw}.csv'), [r for r in rows if r.get(col) == key])
            if p: out.append(p)
    return out


def expected_kinds(key, D, kinds, ee_D=None):
    """the kinds that MUST give >= 1 PNG for this arm, decided from the tables BEFORE anything is drawn (so a plotting bug that
    writes nothing is caught): the arm has a plottable point there (and, for a vs-comparators ladder kind, some comparator too);
    ee_D (a load() dict): the cost-vs-M kind is decided from ee_cases(ee_D) instead of ee_cases(D)"""
    cost = lambda rs: _pts(rs, 'err', cost_of)[0]; order = lambda rs: _pts(rs, 'dt', lambda r: f(r.get('err')))[0]
    exp = set()
    for (g, M), e in D['stems'].items():
        for (fam, st), meth in _by_setting(e['cells'], 'method').items():
            mine = meth.get(key, []); comp = [meth.get(c, []) for c in COMPARATORS]
            if cost(mine): exp.add('cost_vs_error_vs_base')
            if cost(mine) and any(cost(c) for c in comp): exp.add('cost_vs_error_vs_comparators')
            if order(mine) and any(order(c) for c in comp): exp.add('order_of_accuracy_vs_comparators')
        if any(r.get('method') == key and f(r.get('dt_max_stable')) > 0 for r in e['stability']): exp.add('largest_stable_step_vs_comparators')
        mine = [r for r in e['rows'] if r.get('arm') == key]
        for k, (yfn, _, _, pos, _) in ROW_KINDS.items():
            if _pts(mine, 'dt', yfn, pos)[0]: exp.add(k)
        if any(_ok(r) and f(r.get('Cmeas')) > 0 and f(r.get('dt')) > 0 for r in mine): exp.add('cost_breakdown')
    if any(k[0] == key for d in ee_cases(D if ee_D is None else ee_D).values() for k in d if k != '_params'): exp.add('cost_vs_M_at_equal_error_vs_comparators')
    return {k for k in exp if k in kinds}


def do_arm(key, D, root, campaign, run, job_id, rules, conv, kinds=None, comparator_base=True, ee_D=None):
    """every plot / table / README / json of one arm; returns dict(key, files, png={kind: n}, expected={kind}, bad, has_rows);
    comparator_base=False: no base on the vs-comparators cost / order / cost-vs-M canvases; ee_D: cost-vs-M from ee_cases(ee_D)"""
    kinds = [k for k in (kinds or AT.PLOT_KINDS) if k in AT.kinds_for(key)]
    png, exp, bad, skips = collections.Counter(), set(), [], []; files = []; del _DRAWN[:]; _ARM[0] = key
    exp = expected_kinds(key, D, kinds, ee_D)     # from the data, before drawing (the plotters' own flags are not used)
    def add(kind, fs, ex):
        png[kind] += len(fs); files.extend(fs)
    for (g, M), e in sorted(D['stems'].items()):
        o, ex = ladder_kinds(key, g, M, e['cells'], e['order'], root, campaign, run, kinds, skips, comparator_base, rows=e['rows'])
        for k in kinds:
            if k in ('cost_vs_error_vs_comparators', 'order_of_accuracy_vs_comparators', 'cost_vs_error_vs_base'): add(k, o.get(k, []), k in ex)
        if 'largest_stable_step_vs_comparators' in kinds: add('largest_stable_step_vs_comparators', *stable_step_kind(key, g, M, e['stability'], root, campaign, run, skips, rows=e['rows']))
        for k in ROW_KINDS:
            if k in kinds: add(k, *row_kind(key, k, g, M, e['rows'], root, campaign, run))
        if 'cost_breakdown' in kinds:
            a, b, c = breakdown_kind(key, g, M, e['rows'], root, campaign, run); add('cost_breakdown', a, b); bad += c
    if 'cost_vs_M_at_equal_error_vs_comparators' in kinds: add('cost_vs_M_at_equal_error_vs_comparators', *cost_vs_M_kind(key, ee_cases(D if ee_D is None else ee_D), root, campaign, run, skips, comparator_base))
    files.append(_write_text(os.path.join(AT.arm_dir(root, 'png', campaign, key), 'README.txt'), readme_text(key, conv, campaign)))
    files += stage_tables(D, key, root, campaign, run)
    jd = AT.arm_dir(root, 'json', campaign, key, run)
    ident = dict(arm=key, folder=AT.folder(key), spec=AT.ARMS[key]['spec'], campaign=campaign, run=run, scheme_rules=rules,
                 cost_convention=conv, job_id=str(job_id), sources=D['sources'])
    files.append(_write_text(os.path.join(jd, 'run_identity.json'), json.dumps(ident, indent=1)))
    # a comparator with no point on a vs-comparators canvas is skipped on that canvas (never a failure) and listed here
    skips = [dict(t) for t in sorted({tuple(sorted((k, str(v)) for k, v in x.items())) for x in skips})]
    files.append(_write_text(os.path.join(jd, 'skipped_comparators.json'),
                             json.dumps(dict(note='comparator absent (no stable point / no row) on that canvas: skipped there, the '
                                                  'others plotted', n=len(skips), skipped=skips), indent=1)))
    mp = AT.manifest_path(root, campaign, key, job_id, run); files.append(mp)
    cpts = collections.defaultdict(dict)
    for gw_, stem_, c_, n_ in _DRAWN: cpts[f'{gw_}/{stem_}'][c_] = n_
    doc = dict(ident, png_by_kind=dict(png), png_total=sum(png.values()), files=sorted(os.path.abspath(x) for x in files),
               comparator_points_on_cost_vs_error_vs_comparators=dict(cpts))
    _write_text(mp, json.dumps(doc, indent=1))
    has_rows = any(r.get('arm') == key for e in D['stems'].values() for r in e['rows']) or \
               any(r.get('method') == key for e in D['stems'].values() for r in e['cells'])
    return dict(key=key, files=doc['files'], png=dict(png), expected=sorted(exp), bad=bad, has_rows=has_rows, skips=skips)


def all_arms_tables(D, root, campaign, run):
    cd = AT.arm_dir(root, 'csv', campaign, AT.ALL_ARMS, run); out = []
    for (g, M), e in sorted(D['stems'].items()):
        gw = AT.group_words(g, M)
        for name, rows in (('rows', e['rows']), ('cells', e['cells']), ('order', e['order']), ('stability_limits', e['stability']),
                           ('equal_error', e['equal_error'])):
            p = _write_csv(os.path.join(cd, f'{AT.TABLE_WORDS[name]}_{gw}.csv'), rows)
            if p: out.append(p)
    return out


def _arm_worker(args):
    key, tables, root, campaign, run, job_id, rules, conv, kinds = args
    return do_arm(key, load(tables), root, campaign, run, job_id, rules, conv, kinds)


# ------------------------------------------------------------------------------------------------ driver
def run(tables, root, job_id, run_date=None, campaign=AT.CAMPAIGN_NN2ONLY, arms=None, scheme_rules=None, workers=1, dry_run=False,
        kinds=None, echo=print, run_time=None):
    log = []
    def say(s): log.append(s); echo(s)
    AT.check_table()
    D = load(tables)
    if arms:
        unknown = [k for k in arms if k not in AT.ARMS]
        if unknown: raise InputError(f'--arms {unknown}: not in benchmark/arm_tree.py ARMS')
        keys = list(arms)
    else:
        keys = [k for k in AT.ARMS if k in D['arms']]
    skipped = [a for a in D['arms'] if a not in keys]
    for k in keys: label(k); hue(k)
    if len(D['conv']) > 1: raise InputError(f'mixed cost conventions in the rows: {sorted(D["conv"])} (never mixed on one canvas)')
    conv = next(iter(D['conv']), 'unknown (rows carry no cost_convention)')
    if len(D['rules']) > 1: raise InputError(f'mixed scheme-rules tags in the rows: {sorted(D["rules"])}')
    rules = next(iter(D['rules']), None) or scheme_rules
    if not rules: raise InputError('the rows carry no scheme_rules column: pass --scheme-rules (e.g. legacy_1903709)')
    if D['rules'] and scheme_rules and scheme_rules != rules: raise InputError(f'--scheme-rules {scheme_rules} contradicts the rows ({rules})')
    now = datetime.datetime.now(datetime.timezone.utc)
    rn = AT.run_folder(run_date or now.strftime('%Y-%m-%d'), rules, run_time or now.strftime('%H%M'))
    say(f'arm_plots: tables {os.path.abspath(tables)}: (group, M) = {sorted(D["stems"])}; {len(D["arms"])} arms in the rows')
    say(f'arm_plots: cost convention {conv}; scheme rules {rules}; run folder {rn}; job {job_id}')
    for k in keys: say(f'  arm {k:22s} -> {AT.folder(k)}')
    if skipped: say(f'arm_plots: NOT PLOTTED (in the rows, not in the arm table): {", ".join(skipped)}')
    AT.print_plan(root, campaign, keys, job_id, rn, echo=say)
    taken = [d for k in keys for t in ('png', 'csv', 'json') for d in [AT.arm_dir(root, t, campaign, k, rn)] if os.path.exists(lp(d))]
    taken += [d for d in [AT.arm_dir(root, 'csv', campaign, AT.ALL_ARMS, rn)] if os.path.exists(lp(d))]
    if taken: raise InputError(f'run folder {rn} exists already ({taken[0]}): never overwritten (a new --run-time or rules tag)')
    if dry_run: say('arm_plots: DRY RUN: nothing written'); return 0, []
    if workers > 1 and len(keys) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_arm_worker, [(k, tables, root, campaign, rn, job_id, rules, conv, kinds) for k in keys]))
    else:
        res = [do_arm(k, D, root, campaign, rn, job_id, rules, conv, kinds) for k in keys]
    xfiles = all_arms_tables(D, root, campaign, rn)
    rc = 0
    for r in res:
        tot = sum(r['png'].values())
        say(f'arm_plots: {r["key"]:22s} {tot:5d} PNG  ' + ' '.join(f'{k} {n}' for k, n in sorted(r['png'].items())))
        if r['has_rows'] and tot == 0: say(f'arm_plots: ERROR: arm {r["key"]} has rows but 0 PNG were written'); rc = 3
        for k in r['expected']:
            if r['png'].get(k, 0) == 0: say(f'arm_plots: ERROR: arm {r["key"]}: {k} has plottable data but 0 PNG'); rc = 3
        if r['skips']:
            say(f'arm_plots: {r["key"]}: {len(r["skips"])} comparator skip(s) on vs-comparators canvases (listed in skipped_comparators.json):')
            for x in r['skips']: say(f'    skipped {x["comparator"]:8s} {x["kind"]} {x["group"]} M{x["M"]} {x["setting"]}')
        for b in r['bad']: say(f'arm_plots: ERROR (L003): arm {r["key"]} {b[0]}_M{b[1]} {b[2]}: cost components do not sum to Cmeas: {b[3]}'); rc = 3
    ld = AT.log_dir(root, campaign, job_id); logp = os.path.join(ld, 'arm_plots.log')
    out = ['OUTPUTS:']
    for r in res:
        out.append(f'  {AT.folder(r["key"])}: {sum(1 for p in r["files"] if p.endswith(".png"))} PNG, {len(r["files"])} files')
        for t in ('png', 'csv', 'json'): out.append(f'    {AT.arm_dir(root, t, campaign, r["key"], rn)}')
    out.append(f'  {AT.ALL_ARMS}: {len(xfiles)} csv'); out.append(f'    {AT.arm_dir(root, "csv", campaign, AT.ALL_ARMS, rn)}')
    out.append(f'  log: {ld}')
    for s in out: say(s)
    _write_text(logp, '\n'.join(log) + '\n')
    if rc: echo(f'arm_plots: FAILED (exit {rc}); log {logp}')
    return rc, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--tables', required=True); ap.add_argument('--root', required=True, help='the testing dir R')
    ap.add_argument('--job-id', required=True); ap.add_argument('--run-date', help='YYYY-MM-DD of the job (default today, UTC)')
    ap.add_argument('--run-time', help='HHMM of the job (default now, UTC): run folder run_<date>_<HHMM>_rules_<tag>')
    ap.add_argument('--campaign', default=AT.MODEL, help='the MODEL folder (default %(default)s)')
    ap.add_argument('--sub-campaign', default=AT.MAIN_CAMPAIGN, help='the campaign / zip folder inside the model folder (default %(default)s)')
    ap.add_argument('--equation', help='equation level (the generalisation lane: <model>/<campaign>/<equation>/<arm>/...)')
    ap.add_argument('--arms', help='k1,k2 or a full-T arm spec (default: every arm of the table present in the rows)')
    ap.add_argument('--scheme-rules', help='scheme-rules tag when the rows carry none (e.g. legacy_1903709)')
    ap.add_argument('--kinds', help=f'subset of {",".join(AT.PLOT_KINDS)}'); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    kinds = a.kinds.split(',') if a.kinds else None
    if kinds and any(k not in AT.PLOT_KINDS for k in kinds): ap.error(f'--kinds: not in {AT.PLOT_KINDS}')
    try:
        rc, _ = run(a.tables, a.root, a.job_id, a.run_date, AT.campaign_path(a.sub_campaign, a.equation, a.campaign), AT.arm_keys(a.arms) or None, a.scheme_rules, a.workers, a.dry_run, kinds, run_time=a.run_time)
    except (InputError, AT.TreeError) as e:
        print(f'arm_plots: ERROR: {e}', file=sys.stderr, flush=True); return 2
    return rc


if __name__ == '__main__':
    sys.exit(main())
