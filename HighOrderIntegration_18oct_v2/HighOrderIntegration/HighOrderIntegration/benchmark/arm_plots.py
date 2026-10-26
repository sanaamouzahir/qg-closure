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
from .figures import equation_title
from ..io.naming import physics_label
from ..ml.training import splits
from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import fullT_plots as FP

DPI = 120
YCOST = MP.YCOST
XERR = MP.XERR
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
    if key in FP.ARM_LABELS: return FP.ARM_LABELS[key]
    lab = AT.ARMS.get(key, {}).get('label')
    if not lab: raise InputError(f'arm {key!r}: no legend name in fullT_plots.ARM_LABELS nor in arm_tree.ARMS')
    return lab


def hue(key):
    h = FP.ARM_HUE.get(label(key)) or AT.ARMS.get(key, {}).get('hue')
    if not h: raise InputError(f'arm {key!r}: no fixed colour in fullT_plots.ARM_HUE nor in arm_tree.ARMS')
    return h


def color_of(n): return COMP_HUE[n] if n in COMP_HUE else hue(n)
def shown(n): return n if n in COMP_HUE else label(n)


# ------------------------------------------------------------------------------------------------ inputs
_EQ = {}
def setting_info(family, setting):
    """(file stem in words, equation params) of a (family, setting kwargs json) -- splits.make_equation, the one definition"""
    k = (family, setting)
    if k not in _EQ:
        kw = json.loads(setting); eq = splits.make_equation(family, kw)
        _EQ[k] = (AT.setting_words(physics_label(eq).split('_')[1], kw), eq.params)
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


_ARM = [None]            # the arm whose folder is being drawn (set in do_arm): its plain-English title opens every canvas title


def _save(fig, path, ttl, handles, ncol=1, bottom=0.16):
    head = AT.ARMS[_ARM[0]]['title'] if _ARM[0] else None
    ttl = chr(10).join(t for t in (head, ttl) if t)
    if ttl: fig.suptitle(ttl, fontsize=8.5)
    fig.legend(handles=handles, loc='lower center', ncol=ncol, frameon=False, fontsize=7.5)
    for h in _SAVE_HOOKS: h(fig, path)
    fig.tight_layout(rect=(0, bottom, 1, 0.95 if ttl else 1), h_pad=2.0)
    os.makedirs(lp(os.path.dirname(path)), exist_ok=True); fig.savefig(lp(path), dpi=DPI); plt.close(fig)
    return path


def _single(w=5.0, h=5.8):
    plt.rcParams.update(MP.STYLE)
    fig, ax = plt.subplots(figsize=(w, h)); return fig, ax


def _style(n):
    if n in COMP_HUE: return dict(lw=1.2, ls='--', marker='s', ms=3.0, zorder=2)
    if n == AT.BASE: return dict(lw=1.3, ls='-', marker='o', ms=3.0, zorder=3)
    return dict(lw=1.8, ls='-', marker='D', ms=3.6, zorder=4)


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
    comparator rows) is plotted AS STORED, its Cmeas_olddef (Sanaa, 23 Oct: comparators not re-priced for now, no label)"""
    v = f(r.get('Cmeas'))
    if not math.isfinite(v) and r.get('kind') == 'comparator': v = f(r.get('Cmeas_olddef'))
    return v


def _why(rs, what):
    """why a comparator has no point on a canvas (for skipped_comparators.json)"""
    if not rs: return 'no row for this setting'
    return 'no stable, non-rejected rung with a finite value'


# ------------------------------------------------------------------------------------------------ ladder kinds (cells)
def ladder_kinds(key, g, M, cells, order, root, campaign, run, kinds, skips, comparator_base=True):
    """cost_vs_error_vs_comparators / order_of_accuracy_vs_comparators (2 x 2 panels: this arm + base + the comparator pair) and,
    for an ML arm, cost_vs_error_vs_base (one panel: this arm + base); comparator_base=False: no base on the vs-comparators panels"""
    wc = _whoc(key, comparator_base)
    by = _by_setting(cells, 'method')
    p = {(r.get('setting'), r.get('method')): f(r.get('order')) for r in order}
    XY = {'cost': lambda rs: _pts(rs, 'err', cost_of), 'order': lambda rs: _pts(rs, 'dt', lambda r: f(r.get('err')))}
    def fmt(ax, what):
        MP.square_log(ax)
        if what == 'cost': ax.set_xlabel(XERR); ax.set_ylabel(YCOST); ax.invert_xaxis()
        else: ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(XERR)
        for a in ('x', 'y'):                # round labelled ticks (>= 3) on an axis spanning < 3 decades
            round_log_ticks(ax, [p for l in ax.get_lines() for p in (l.get_xdata() if a == 'x' else l.get_ydata())], a)
    out, exp = collections.defaultdict(list), set()
    gw = AT.group_words(g, M)
    for (fam, st), meth in sorted(by.items()):
        jobs = [(k, w) for k, w in (('cost_vs_error_vs_comparators', 'cost'), ('order_of_accuracy_vs_comparators', 'order'),
                                     ('cost_vs_error_vs_base', 'cost')) if k in kinds]
        if not XY['cost'](meth.get(key, []))[0] and not XY['order'](meth.get(key, []))[0]: continue
        stem, params = setting_info(fam, st); ttl = equation_title(fam, params, M)
        def text(n, what):
            if what != 'order': return shown(n)
            v = p.get((st, n), math.nan)
            return f'{shown(n)} ($p={v:.2f}$)' if math.isfinite(v) else shown(n)
        for kind, what in jobs:
            if not XY[what](meth.get(key, []))[0]: continue
            if kind.endswith('_vs_base'):
                exp.add(kind)
                fig, ax = _single(); drawn = []
                for n in _who(key):
                    xs, ys = XY[what](meth.get(n, []))
                    if xs: _line(ax, xs, ys, n); drawn.append(n)
                fmt(ax, what)
                out[kind].append(_save(fig, _png(root, campaign, key, kind, run, gw, stem), ttl, [_proxy(n, text(n, what)) for n in drawn]))
                continue
            fig, axes = MP.frame(); drawn = []
            for ax, pair in zip(axes, MP.PAIRS):
                for n in wc + tuple(pair):
                    xs, ys = XY[what](meth.get(n, []))
                    if xs:
                        _line(ax, xs, ys, n)
                        if n not in drawn: drawn.append(n)
                        if n in COMP_HUE and what == 'cost': _DRAWN.append((AT.group_words(g, M), stem, n, len(xs)))
                    elif n in COMP_HUE: skips.append(dict(kind=kind, comparator=n, group=g, M=M, setting=stem, reason=_why(meth.get(n, []), what)))
                fmt(ax, what)
            if not any(n in COMP_HUE for n in drawn):      # no comparator at all on this canvas: not written (listed as skipped)
                plt.close(fig); continue
            exp.add(kind)
            names = [n for n in wc if n in drawn] + [c for c in COMPARATORS if c in drawn]
            out[kind].append(_save(fig, _png(root, campaign, key, kind, run, gw, stem), ttl, [_proxy(n, text(n, what)) for n in names],
                                   ncol=2, bottom=0.13))
    return out, exp


def tick_name(n):
    """a method's tick label: the scheme name for a comparator; for our arms the legend name, broken into two lines"""
    if n in COMP_HUE: return n
    s = label(n); i = s.find(', ')
    return s if i < 0 else s[:i] + '\n' + s[i + 2:]


def round_log_ticks(ax, vals, axis='y', pad=1.15):
    """a log axis holding fewer than 3 powers of ten gets ROUND labelled ticks (m x 10^k, m from the coarsest mantissa set giving
    >= 3 inside the data range +- pad) and no minor labels (the default minor labels of a 1-2 decade axis overlap); >= 3 powers of
    ten: the default decade labels with the minor labels switched off. The axis orientation (inverted or not) is kept."""
    from matplotlib.ticker import NullFormatter, NullLocator
    v = [x for x in vals if x > 0 and math.isfinite(x)]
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
    inv = A.get_inverted() if hasattr(A, 'get_inverted') else (ax.xaxis_inverted() if axis == 'x' else ax.yaxis_inverted())
    lim = (hi, lo) if inv else (lo, hi)
    (ax.set_xlim if axis == 'x' else ax.set_ylim)(*lim)
    A.set_minor_locator(NullLocator())
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(t); (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)([f'{x:g}' for x in t])


def log_ticks(ax, vals, n=4):
    """a log y axis whose data span less than 3 decades gets explicit round ticks (>= 3 labelled values, round_log_ticks)
    instead of the bare decade ticks matplotlib would label (possibly none)"""
    v = [x for x in vals if x > 0 and math.isfinite(x)]
    if not v: return
    lo, hi = min(v), max(v)
    if hi / lo >= 1000: return              # >= 3 decades: the default decade ticks already give >= 3 labels
    if hi / lo < 1.2: lo, hi = lo / 1.1, hi * 1.1
    round_log_ticks(ax, [lo, hi], 'y')


def stable_step_kind(key, g, M, stab, root, campaign, run, skips):
    """largest_stable_step_vs_comparators: per setting, 2 x 2 panels (comparator pairs), one dot per method (this arm, base, the
    pair): dt_max_stable of the stability table (the largest stable rung of the ladder, every method alike); open dot = no
    unstable rung (a lower bound)"""
    by = _by_setting(stab, 'method'); out, exp = [], False; gw = AT.group_words(g, M)
    for (fam, st), meth in sorted(by.items()):
        def val(n):
            rs = meth.get(n, [])
            return (f(rs[0].get('dt_max_stable')), f(rs[0].get('unstable')) == 0) if rs else (math.nan, False)
        if not val(key)[0] > 0: continue
        exp = True; stem, params = setting_info(fam, st)
        fig, axes = MP.frame(); drawn = []; lower = False
        for ax, pair in zip(axes, MP.PAIRS):
            names = _who(key) + tuple(pair); got = []
            for i, n in enumerate(names):
                v, lb = val(n)
                if not v > 0:
                    if n in COMP_HUE: skips.append(dict(kind='largest_stable_step_vs_comparators', comparator=n, group=g, M=M, setting=stem,
                                                        reason='no row for this setting' if not meth.get(n) else 'no stable rung'))
                    continue
                ax.plot([i], [v], ls='none', marker='o', ms=9, mew=2.0, color=color_of(n), mfc='white' if lb else color_of(n), label=n, zorder=3)
                got.append(v); lower = lower or lb
                if n not in drawn: drawn.append(n)
            ax.set_yscale('log'); ax.set_xlim(-0.6, len(names) - 0.4); ax.set_box_aspect(1)
            ax.set_xticks(range(len(names))); ax.set_xticklabels([tick_name(n) for n in names], rotation=30, ha='right', fontsize=6.5)
            if got: ax.set_ylim(min(got) / 3, max(got) * 3); log_ticks(ax, got)
            ax.set_ylabel(r'$\Delta t_{\max}$ (largest stable rung)'); ax.grid(True, axis='y', lw=0.3, alpha=0.5)
        names = [n for n in _who(key) if n in drawn] + [c for c in COMPARATORS if c in drawn]
        hs = [Line2D([0], [0], ls='none', marker='o', ms=7, color=color_of(n), label=shown(n)) for n in names]
        if lower: hs.append(Line2D([0], [0], ls='none', marker='o', ms=7, mew=1.5, color='0.3', mfc='white', label=r'open: no unstable rung (lower bound of $\Delta t_{\max}$)'))
        out.append(_save(fig, _png(root, campaign, key, 'largest_stable_step_vs_comparators', run, gw, stem), equation_title(fam, params, M),
                         hs, ncol=2, bottom=0.13))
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
            k = (AT.group_words(g), r.get('family'), stem); by[k]['_params'] = params
            by[k].setdefault((r.get('arm'), r.get('comparator')), {})[int(r.get('M') or M)] = v
    return by


def cost_vs_M_kind(key, ee, root, campaign, run, skips, comparator_base=True):
    """cost_vs_M_at_equal_error_vs_comparators: C_meas(method) / C_meas(comparator) at equal error vs M, method = this arm (and
    base, thinner; not with comparator_base=False); panels = comparator pairs, solid = first comparator, dashed = second"""
    out, exp = [], False; wc = _whoc(key, comparator_base)
    for (gw, fam, stem), d in sorted(ee.items()):
        if not any(a == key for k in d if k != '_params' for a in (k[0],)): continue
        exp = True; fig, axes = MP.frame(); drawn = []
        Ms = sorted({M for k, pts in d.items() if k != '_params' and k[0] in wc for M in pts})
        for ax, pair in zip(axes, MP.PAIRS):
            ys_panel = []
            for n in wc:
                for c, ls in zip(pair, ('-', '--')):
                    pts = d.get((n, c))
                    if not pts:
                        if n == key: skips.append(dict(kind='cost_vs_M_at_equal_error_vs_comparators', comparator=c, group=gw, M='all', setting=stem,
                                                       reason='no finite equal-error ratio in the table'))
                        continue
                    xs = sorted(pts); _line(ax, xs, [pts[m] for m in xs], n, lab=f'{n} | {c}', ls=ls)
                    drawn.append((n, c)); ys_panel += [pts[m] for m in xs]
            ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.minorticks_off()
            ax.set_xlim(min(Ms) / 1.3, max(Ms) * 1.3); ax.set_box_aspect(1); ax.grid(True, lw=0.3, alpha=0.5); ax.set_xlabel(r'$M$')
            ax.set_title(f'solid: {pair[0]}, dashed: {pair[1]}', fontsize=8)
            ax.set_ylabel(r'$C_{\mathrm{meas}}\,/\,C_{\mathrm{meas}}^{\mathrm{comparator}}$ at equal $\|e(T)\|$', fontsize=8)
            log_ticks(ax, ys_panel)
        if not drawn: plt.close(fig); continue
        hs = [_proxy(n) for n in wc if any(x[0] == n for x in drawn)]
        out.append(_save(fig, _png(root, campaign, key, 'cost_vs_M_at_equal_error_vs_comparators', run, gw, stem),
                         equation_title(fam, d['_params']), hs, ncol=1, bottom=0.12))
    return out, exp


# ------------------------------------------------------------------------------------------------ row kinds (ML arms only)
ROW_KINDS = {
    'passes_per_step_vs_base': (lambda r: f(r.get('passes_per_step')), 'passes per step, start phase excluded', 'linear', False, True),
    'fallbacks_vs_base': (lambda r: f(r.get('nsubfb')), 'steps redone as sub-steps over the run', 'integer', False, True),
    'net_calls_per_step': (lambda r: f(r.get('nNN')) / f(r.get('nsteps')) if f(r.get('nsteps')) > 0 else math.nan,
                           r'net calls per step $=n_{\mathrm{NN}}/n_{\mathrm{steps}}$', 'linear', False, False),
}


def row_kind(key, kind, g, M, rows, root, campaign, run):
    yfn, ylab, yscale, positive, with_base = ROW_KINDS[kind]
    by = _by_setting(rows, 'arm'); out, exp = [], False; gw = AT.group_words(g, M)
    who = (key, AT.BASE) if with_base else (key,)
    for (fam, st), arms in sorted(by.items()):
        if not _pts(arms.get(key, []), 'dt', yfn, positive)[0]: continue
        exp = True; stem, params = setting_info(fam, st)
        fig, ax = _single(); drawn = []
        for n in who:
            xs, ys = _pts(arms.get(n, []), 'dt', yfn, positive)
            if xs: _line(ax, xs, ys, n); drawn.append(n)
        ax.set_xscale('log'); round_log_ticks(ax, [x for l in ax.get_lines() for x in l.get_xdata()], 'x')
        if yscale == 'integer':        # counts: integer ticks on a linear axis (0 visible)
            from matplotlib.ticker import MaxNLocator
            top = max([y for l in ax.get_lines() for y in l.get_ydata()] + [0.0])
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=3)); ax.set_ylim(-0.5, max(2.5, top + 0.5))   # all-zero: 0,1,2
        ax.set_box_aspect(1); ax.grid(True, which='major', lw=0.3, alpha=0.5); ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(ylab)
        out.append(_save(fig, _png(root, campaign, key, kind, run, gw, stem), equation_title(fam, params, M), [_proxy(n) for n in drawn]))
    return out, exp


COMP_COLORS = ('#4c78a8', '#f58518', '#54a24b', '#e45756', '#72b7b2', '#b279a2', '#ff9da6', '#9d755d', '#bab0ac', '#eeca3b', '#2f4b7c')
BK_COLOR = '#d9d9d9'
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
    return AT.COST_COMPONENT_WORDS[c]


def breakdown_kind(key, g, M, rows, root, campaign, run, rtol=1e-9):
    """cost_breakdown: per rung, stacked C_<c>/C_meas of base (plain) and this arm (hatched), the bookkeeping cost the convention
    leaves OUT of C_meas stacked above 1 in grey (C_bookkeeping_excluded/C_meas). L003: the kept components must sum to C_meas
    (rel 1e-9) on every drawn row, else the canvas is refused and reported"""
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
        fig, ax = _single(max(8.0, 0.5 * len(dts) * 2 + 2.0), 6.4); w = 0.4; top = 1.0
        for j, n in enumerate(who):
            at = {f(r['dt']): r for r in sel[n]}; xs = [i for i, d in enumerate(dts) if d in at]
            if not xs: continue
            xb = [x + (j - 0.5) * w for x in xs]; bottom = [0.0] * len(xs); hatch = None if n == AT.BASE else '//'
            for ci, c in enumerate(used + ['C_bookkeeping_excluded']):
                v = [f(at[dts[i]].get(c)) / f(at[dts[i]]['Cmeas']) for i in xs]
                v = [x if math.isfinite(x) else 0.0 for x in v]
                col = BK_COLOR if c == 'C_bookkeeping_excluded' else comp_color(c)
                ax.bar(xb, v, width=w * 0.95, bottom=bottom, color=col, edgecolor=color_of(n), linewidth=1.0, hatch=hatch, label=f'{n} | {c}')
                bottom = [b + x for b, x in zip(bottom, v)]
            top = max(top, max(bottom))
        ax.axhline(1.0, color='0.2', lw=0.6, label='_cmeas')
        ax.set_xticks(range(len(dts))); ax.set_xticklabels([f'{d:.2g}' for d in dts], rotation=60, fontsize=7)
        ax.set_ylim(0, top * 1.05); ax.set_xlabel(r'$\Delta t$'); ax.set_ylabel(r'$C_{c}/C_{\mathrm{meas}}$')
        hs = [Patch(facecolor='white', edgecolor=color_of(n), hatch=None if n == AT.BASE else '//', label=shown(n)) for n in who]
        hs += [Patch(facecolor=comp_color(c), label=nm) for c, nm in zip(used, names_)]
        hs.append(Patch(facecolor=BK_COLOR, label=AT.COST_COMPONENT_WORDS['bookkeeping']))
        out.append(_save(fig, _png(root, campaign, key, 'cost_breakdown', run, gw, stem), equation_title(fam, params, M), hs, ncol=2, bottom=0.08 + 0.042 * math.ceil(len(hs) / 2)))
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
        o, ex = ladder_kinds(key, g, M, e['cells'], e['order'], root, campaign, run, kinds, skips, comparator_base)
        for k in kinds:
            if k in ('cost_vs_error_vs_comparators', 'order_of_accuracy_vs_comparators', 'cost_vs_error_vs_base'): add(k, o.get(k, []), k in ex)
        if 'largest_stable_step_vs_comparators' in kinds: add('largest_stable_step_vs_comparators', *stable_step_kind(key, g, M, e['stability'], root, campaign, run, skips))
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
