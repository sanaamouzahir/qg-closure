"""ml3d/perf3d.py -- the performance plots of the 3-D lane: THE SAME plot set as the 1-D performance plots (HOI
benchmark/perf_plots.py: fig_E, fig_M, fig_order, fig_D, with the v3 legend names of
ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/fullT_plots.py), figure by figure:
  F-E     per case: the cost against the error at T, one line per scheme over its stable, non-rejected rungs
          (perf_plots.fig_E: x = |e(T)|, y = cost)
  F-M     per case: the cost to reach |e| = 1e-3, 1e-6, 1e-8 (one column per error level) against the grid
          (the 1-D 'M' is the grid size; here N of N^3), by perf_plots.how_at / cost.cost_at: log-log interpolation along the
          rung ladder; solid = set by accuracy, dashed = set by stability (the coarsest stable rung already beats the level)
  order   per case: the error at T against dt, the observed order p in the legend (perf_plots.observed_order: least squares
          over the stable rungs with 10 x reference floor <= err <= 1e-2, at least 3 points)
  F-D     per family and grid: the largest stable dt (left) and the dt reaching each error level, against the stiffness
          sigma (perf_plots.fig_D).  3-D: sigma = the row's 'sigma' when it carries one, else sigma_eff = C_RK3 / h_RK3 (the
          stiffness at which RK3's limit is the case's RK3 step); the grey line is then C_RK3 / sigma = h_RK3.  dt_max = the
          largest stable rung of the row ladder (rejected-regime rungs included: s5_run.stability_limits dt_max_stable, as
          the 1-D v3 arms); the probe's bisection is not read here
Schemes and colours (fixed; Sanaa 2026-10-22, the 1-D main plots): ONLY the three ML variants -- SANAA + NN3 red, SANAA +
  NN2 + NN3 (out-of-loop training) blue, SANAA + NN2 + NN3 (in-loop training) green -- against the comparators SSP-RK3 and
  ARK3 in their 1-D colours (perf_plots.HUE SSPRK3 #bcbd22, ARK3 #ff7f0e).  No exact-scheme series, no other arm
  (PLOT_SCHEMES; every other row is left out of the figures and the tables).
Currency (one): C_meas for the comparators, C_adj = Cmeas - C_start - C_refresh for the ML variants (Sanaa 2026-10-22); no
  wall figure.  An ML row without C_adj (and without C_refresh to form it) has no point and its note says so -- never a guessed
  number.
Plot rules: titles 'Step 5: ...' plus the case's equation in LaTeX; no code names on the canvas (schemes and cases in words);
  PNG only in <out>/<sub>/<case>/png (sub = performance_20261022), captions and the tables in <out>/<sub>/<case>/md.

  python -B -m ml3d.perf3d DIR [DIR ...] --out OUT [--sub performance_20261022] [--prices PRICE_ROOT] [--recost FILE ...]
DIR: S5 rows (<case>__<scheme>.json, flat) and the ML arm rows (results/inloop_20261022/<arm>/<case>/json/<case>__<arm>.json).
--prices: Cmeas (and the start / refresh components) of every unpriced row from its ledger and the (case, N, GPU model) price
  table under PRICE_ROOT (Agent A's integrators/tools/cost3d.py).  --recost: an S5 recost RECOST.json (rows with Cmeas,
  C_start, ...) merged into the rows by (case, scheme, M)."""
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(HERE)
if SI not in sys.path:
    sys.path.insert(0, SI)

TARGETS = (1e-3, 1e-6, 1e-8)
COMPARATORS = ('rk3', 'ark3')
NAMES = {'rk3': 'SSP-RK3', 'ark3': 'ARK3 (heat implicit)', 'rhem3': 'SANAA exact',
         'rhem3_N3': 'SANAA + NN3',
         'rhem3_N2N3': 'SANAA + NN2 + NN3 (out-of-loop training)',
         'rhem3_N2loopN3': 'SANAA + NN2 + NN3 (in-loop training)',
         'rhem3_N2': 'SANAA + NN2 (out-of-loop training)', 'rhem3_N2loop': 'SANAA + NN2 (in-loop training)',
         'rhem3_P1': 'SANAA + NN1', 'rhem3_all': 'SANAA + NN1 + NN2 + NN3'}
HUE = {'rhem3_N3': '#d62728', 'rhem3_N2N3': '#1f5fd6', 'rhem3_N2loopN3': '#2ca02c',       # red / blue / green (binding)
       'rk3': '#bcbd22', 'ark3': '#ff7f0e',                                                # 1-D SSPRK3 / ARK3 colours
       'rhem3': '#7f7f7f',                                                                 # 1-D rHEM3 (comparator plots)
       'rhem3_N2': '#9467bd', 'rhem3_N2loop': '#17becf', 'rhem3_P1': '#8c564b', 'rhem3_all': '#e377c2'}
LW = collections.defaultdict(lambda: 1.4)
for _k in ('rhem3_N3', 'rhem3_N2N3', 'rhem3_N2loopN3'):
    LW[_k] = 2.2
SCHEMES = ('rhem3_N3', 'rhem3_N2N3', 'rhem3_N2loopN3', 'rhem3', 'rk3', 'ark3', 'rhem3_N2', 'rhem3_N2loop', 'rhem3_P1',
           'rhem3_all')
CUR = ('cost',)                                     # Sanaa 2026-10-22: cost only (no wall figures), as the 1-D main plots
CUR_LABEL = {'cost': r'$C_{\mathrm{meas}}$ (ML variants: $C_{\mathrm{adj}}=C_{\mathrm{meas}}-C_{\mathrm{start}}-'
                     r'C_{\mathrm{refresh}}$)'}
# the plotted schemes (Sanaa 2026-10-22, the 1-D main plots): the three ML variants against the comparators; NO exact arm
PLOT_SCHEMES = ('rhem3_N3', 'rhem3_N2N3', 'rhem3_N2loopN3', 'rk3', 'ark3')
STYLE = {'mathtext.fontset': 'cm', 'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 8,
         'axes.linewidth': 0.8, 'savefig.dpi': 300}                                       # == HOI benchmark/figures.STYLE
C_RK3 = 2.51                                                                              # == HOI figures.C_RK3
ORDER_ERR_MAX, ORDER_FLOOR_FAC, ORDER_MIN_PTS = 1e-2, 10.0, 3                            # == HOI perf_plots

# the case equations (the PDE of each case, LaTeX; parameters where the case definition gives them)
EQ = {'S': r'\partial_t\mathbf{U}+\nabla\cdot\mathbf{F}(\mathbf{U})=(0,\,\mathbf{0},\,\nabla\cdot(\kappa(T)\nabla T))',
      'H': r'\partial_t\mathbf{U}+\nabla\cdot\mathbf{F}(\mathbf{U})=(0,\,\mathbf{0},\,\nabla\cdot(\kappa(T)\nabla T)+Q(\mathbf{x}))'}
FAMILY = {'TGVL': 'S', 'TGV16': 'S', 'TGV16k025': 'S', 'KHr': 'S', 'SLABprm': 'S', 'SLAB16': 'S', 'HOT': 'S',
          'H1': 'H', 'Q1a': 'H'}
KAPPA = {'H1': r'\kappa=0.216\,T^3', 'Q1a': r'\kappa=0.00216\,T^3'}
FAMILY_WORDS = {'S': 'flows and conduction without a source', 'H': 'steady heaters'}


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def base_case(case):
    """'TGVL_64' -> ('TGVL', 64); 'TGV16' -> ('TGV16', 16)"""
    c = str(case or '')
    if '_' in c and c.rsplit('_', 1)[1].isdigit():
        b, n = c.rsplit('_', 1)
        return b, int(n)
    return c, (16 if c.endswith('16') or '16k' in c else None)


def scheme_name(s):
    return NAMES.get(s, 'another scheme')


def _strip_grid(w):
    import re
    return re.sub(r'\s*\d+\^\d+', '', w or '')


def tex_words(w):
    """'Taylor-Green 64^3' -> 'Taylor-Green $64^3$' (mathtext)"""
    import re
    return re.sub(r'(\d+)\^(\d+)', lambda m: '$%s^{%s}$' % (m.group(1), m.group(2)), w or '')


def equation_title(case, step_words, words=None, grid=True):
    b, n = base_case(case)
    n = n if grid else None
    eq = EQ[FAMILY.get(b, 'S')]
    ps = [KAPPA[b]] if b in KAPPA else []
    if n:
        ps.append(r'N=%d^3' % n)
    eqs = '$' + eq + (r',\ ' + r',\ '.join(ps) if ps else '') + '$'
    return '%s%s\n%s' % (step_words, (', ' + tex_words(words)) if words else '', eqs)


# ------------------------------------------------------------------------------------------------ rows
def load_rows(dirs):
    out, names = [], {}
    files = []
    for d0 in dirs:                                      # flat (S5 rows) or the save tree <arm>/<case>/json/ (ML arms)
        for d, _, fns in sorted(os.walk(d0)):
            files += [(d, fn) for fn in sorted(fns) if fn.endswith('.json') and '__' in fn]
    for d, fn in files:
        res = json.load(open(os.path.join(d, fn)))
        if not isinstance(res, dict) or 'rows' not in res:
            continue
        names[res.get('case')] = res.get('name') or names.get(res.get('case'))
        for r in res.get('rows', []):
            r = dict(r)
            r.setdefault('case', res.get('case'))
            r.setdefault('scheme', res.get('scheme'))
            r.setdefault('_gpu', res.get('gpu'))
            r['_src'] = os.path.join(d, fn)
            out.append(r)
    return out, names


COST_FIELDS = ('Cmeas', 'C_start', 'T_start', 'f_start', 'C_refresh', 'T_refresh', 'f_refresh', 'C_adj', 'T_adj', 'T_model',
               'coverage', 'price_table')   # Agent A's cost3d.cost_row names (C_adj = Cmeas - C_start - C_refresh)


def merge_recost(rows, files):
    """cost fields of S5 recost tables (RECOST.json rows) into the rows, by (case, scheme, M)"""
    for fn in files or []:
        for c in json.load(open(fn)):
            for r in rows:
                if (r.get('case'), r.get('scheme')) == (c.get('case'), c.get('scheme')) and _f(r.get('M')) == _f(c.get('M')):
                    for k in COST_FIELDS:
                        if r.get(k) is None and c.get(k) is not None:
                            r[k] = c[k]
    return rows


def price_rows(rows, price_root):
    """Cmeas (and the start / refresh / adjusted components the cost lane returns) of every row from its ledger and the
    (case, N, GPU model) price table under price_root (Agent A's integrators/tools/cost3d.py); a row with no table / an
    unpriced key keeps Cmeas None and the reason in Cmeas_note"""
    from integrators.tools import cost3d as CO
    cache = {}
    for r in rows:
        if r.get('Cmeas') is not None or not r.get('ledger'):
            continue
        try:
            key = (r['case'], r.get('_gpu'))
            if key not in cache:
                path = CO.find_table(price_root, r['case'], CO.grid_of(r['case']), r.get('_gpu'))
                cache[key] = (path, CO.load_prices(path), CO.solve_its_of(path) if hasattr(CO, 'solve_its_of') else None)
            path, pr, its = cache[key]
            c = CO.cost_row(r, pr, its)
            r['price_table'] = os.path.basename(path)
            for k in COST_FIELDS:
                if r.get(k) is None and c.get(k) is not None:
                    r[k] = c.get(k)
        except Exception as ex:                              # noqa: BLE001  recorded, never silent
            r['Cmeas_note'] = '%s: %s' % (type(ex).__name__, str(ex)[:160])
    return rows


def cost_of(r):
    """(C, note): Cmeas for a comparator; C_adj = Cmeas - C_start - C_refresh for the three-step scheme and its ML arms"""
    cm = _f(r.get('Cmeas'))
    if r.get('scheme') in COMPARATORS:
        return (cm if _fin(cm) else None), ('' if _fin(cm) else 'not priced')
    if _fin(_f(r.get('C_adj'))):
        return _f(r['C_adj']), ''
    cs, cr = _f(r.get('C_start')), _f(r.get('C_refresh'))
    if _fin(cm) and _fin(cs) and _fin(cr):
        return cm - cs - cr, ''
    return None, ('not priced' if not _fin(cm) else 'C_adj needs C_start and C_refresh (cost lane)')


def _s5():
    """Agent A's s5_run (the single source of the 1-D stability rules); None if it cannot be imported here"""
    try:
        p = os.path.join(SI, 'experiments', 'S5_3d', 'code')
        if p not in sys.path:
            sys.path.insert(0, p)
        import s5_run
        return s5_run
    except Exception:                                    # noqa: BLE001  (s5_run refuses an import after jax)
        return None


def _is_stable(r):
    S = _s5()
    if S is not None:
        return S.is_stable(r)
    e = r.get('err_T')
    return str(r.get('status', '')).startswith('ok') and (e is None or (_fin(e) and e <= 10.0))


def perf_table(rows):
    """one line per (case, scheme, M): the single source of every plotted point"""
    T = []
    for r in rows:
        ok = str(r.get('status', '')).startswith('ok')
        c, note = cost_of(r)
        T.append(dict(case=r.get('case'), scheme=r.get('scheme'), M=r.get('M'), dt=_f(r.get('dt')), Nt=r.get('Nt'),
                      err=_f(r.get('err_T')) if ok else float('nan'), f=r.get('f_count') if ok else None,
                      wall=_f(r.get('wall_s')) if ok else float('nan'), cost=c if ok else None, cost_note=note,
                      Cmeas=r.get('Cmeas'), C_start=r.get('C_start'), C_refresh=r.get('C_refresh'), f_start=r.get('f_start'),
                      T_start=r.get('T_start'), coverage=r.get('coverage'), compile_s=r.get('compile_s'),
                      nsteps=r.get('nsteps'), nsubfb=r.get('nsubfb'), rejected_regime=bool(r.get('rejected_regime')),
                      stable=bool(r['stable']) if 'stable' in r else _is_stable(r), status=r.get('status'),
                      fail_reason=r.get('fail_reason'), h_rk3=_f(r.get('h_rk3')), sigma=_f(r.get('sigma')),
                      ref_floor=_f(r.get('ref_floor', r.get('e_ref_T'))), halvings=r.get('halvings'),
                      Cmeas_note=r.get('Cmeas_note'), src=os.path.basename(str(r.get('_src', '')))))
    return T


def stability_limits(T):
    """per (case, scheme): dt_max_stable (rejected-regime rungs included) and dt_max_formula (excluded) -- s5_run's
    stability_limits (the 1-D evaluate.stability_limits)"""
    S = _s5()
    if S is not None:
        return S.stability_limits(T)
    out = []
    for k in sorted({(t['case'], t['scheme']) for t in T if _fin(t.get('dt'))}, key=str):
        g = [t for t in T if (t['case'], t['scheme']) == k and _fin(t.get('dt'))]
        st = [t for t in g if t.get('stable')]
        fo = [t for t in st if not t.get('rejected_regime')]
        out.append(dict(case=k[0], scheme=k[1], rungs=len(g), stable=len(st), unstable=len(g) - len(st),
                        rejected_regime=sum(1 for t in g if t.get('rejected_regime')),
                        dt_max_stable=max((float(t['dt']) for t in st), default=float('nan')),
                        dt_max_formula=max((float(t['dt']) for t in fo), default=float('nan'))))
    return out


# ------------------------------------------------------------------------------------------------ 1-D helpers (verbatim rules)
def _stable(rs):
    return [r for r in rs if r['stable'] and not r.get('rejected_regime') and _fin(r['err']) and r['err'] > 0]


def cost_at(rows, target, key):
    """HOI benchmark/cost.cost_at: the cheapest stable run meeting the target, capped by the log-log interpolation at the
    first crossing of the ladder; 'stability-limited' when the coarsest stable step already beats the target"""
    st = sorted([r for r in rows if r['stable'] and not r.get('rejected_regime') and _fin(r['err']) and r['err'] > 0],
                key=lambda r: r['dt'], reverse=True)
    if not st:
        return None, 'unstable'
    if not all(_fin(r.get(key)) and r[key] > 0 for r in st):
        return None, 'invalid'
    met = [r[key] for r in st if r['err'] <= target]
    if st[0]['err'] <= target:
        v = min(met)
        return v, ('stability-limited' if v == st[0][key] else 'interp')
    for a, b in zip(st[:-1], st[1:]):
        if a['err'] > target >= b['err']:
            la, lb = math.log(a['err']), math.log(b['err'])
            w = (la - math.log(target)) / (la - lb)
            v = math.exp((1 - w) * math.log(a[key]) + w * math.log(b[key]))
            return (min(v, min(met)) if met else v), 'interp'
    return None, 'not reached'


def dt_at(rs, target):
    """HOI figures._dt_at: the step reaching the target error (log-log interpolation of the ladder; None if never)"""
    st = sorted(_stable(rs), key=lambda r: r['dt'], reverse=True)
    if not st or st[-1]['err'] > target:
        return None
    if st[0]['err'] <= target:
        return st[0]['dt']
    for a, b in zip(st[:-1], st[1:]):
        if a['err'] > target >= b['err']:
            la, lb, lt = math.log(a['err']), math.log(b['err']), math.log(target)
            w = (la - lt) / (la - lb)
            return math.exp((1 - w) * math.log(a['dt']) + w * math.log(b['dt']))
    return None


def observed_order(rs):
    """HOI perf_plots.observed_order: (p, n_fit, dt_lo, dt_hi, local orders)"""
    st = sorted(_stable(rs), key=lambda r: r['dt'], reverse=True)
    loc = [math.log(a['err'] / b['err']) / math.log(a['dt'] / b['dt']) for a, b in zip(st[:-1], st[1:]) if a['dt'] != b['dt']]
    fl = max([r['ref_floor'] for r in st if _fin(r.get('ref_floor'))] or [0.0])
    w = [r for r in st if ORDER_FLOOR_FAC * fl <= r['err'] <= ORDER_ERR_MAX]
    if len(w) < ORDER_MIN_PTS:
        return float('nan'), len(w), float('nan'), float('nan'), loc
    p = float(np.polyfit(np.log([r['dt'] for r in w]), np.log([r['err'] for r in w]), 1)[0])
    return p, len(w), min(r['dt'] for r in w), max(r['dt'] for r in w), loc


def _present(names):
    return [s for s in SCHEMES if s in names] + sorted(n for n in names if n not in SCHEMES)


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update(STYLE)
    return plt


def _legend(ax, names, label=None, **kw):
    from matplotlib.lines import Line2D
    ns = _present(names)
    ax.legend([Line2D([0], [0], color=HUE.get(n, '0.3'), lw=LW[n]) for n in ns],
              [label(n) if label else scheme_name(n) for n in ns], frameon=False, **kw)


def _plot_series(ax, xs, ys, how, name):
    """HOI perf_plots._plot_series: dashed where the value is set by stability"""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    for k in range(len(xs)):
        if np.isnan(ys[k]):
            continue
        ls = '--' if how[k] == 'stability-limited' else '-'
        nxt = k + 1 < len(xs) and not np.isnan(ys[k + 1])
        prv = k > 0 and not np.isnan(ys[k - 1])
        if nxt:
            ax.plot(xs[k:k + 2], ys[k:k + 2], color=HUE.get(name, '0.3'), lw=LW[name], ls=ls, solid_capstyle='round')
        elif not prv:
            ax.plot([xs[k] / 1.12, xs[k] * 1.12], [ys[k], ys[k]], color=HUE.get(name, '0.3'), lw=LW[name], ls=ls)


class Out:
    """<out>/<sub>/<case>/png (PNG only) + md (captions.md and one md table per figure)"""

    def __init__(self, out, sub, case):
        self.png = os.path.join(out, sub, case, 'png')
        self.md = os.path.join(out, sub, case, 'md')
        os.makedirs(self.png, exist_ok=True)
        os.makedirs(self.md, exist_ok=True)
        self.caps = []

    def save(self, fig, stem, caption, header=None, rows=None):
        p = os.path.join(self.png, stem + '.png')
        fig.savefig(p, dpi=150, bbox_inches='tight')
        _plt().close(fig)
        self.caps.append('**%s.png**: %s' % (stem, caption))
        if header:
            L = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
            L += ['| ' + ' | '.join(_cell(x) for x in r) + ' |' for r in rows or []]
            with open(os.path.join(self.md, stem + '.md'), 'w', encoding='utf-8', newline='\n') as fh:
                fh.write('\n'.join(L) + '\n')
        return p

    def write(self, extra=None):
        with open(os.path.join(self.md, 'captions.md'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n\n'.join(self.caps) + '\n')
        if extra:
            with open(os.path.join(self.md, 'perf_rows.md'), 'w', encoding='utf-8', newline='\n') as fh:
                fh.write(extra)


def _cell(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return '-'
    if isinstance(x, float):
        return '%.3g' % x
    return str(x)


# ------------------------------------------------------------------------------------------------ the figures
def fig_E(o, T, case, words, currencies=CUR):
    """F-E: the currency against the error at T, one line per scheme over its stable rungs"""
    plt = _plt()
    files = []
    rs = [t for t in T if t['case'] == case]
    for cur in currencies:
        fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
        names, tab = set(), []
        for nm in _present({r['scheme'] for r in rs}):
            st = sorted([r for r in _stable([r for r in rs if r['scheme'] == nm]) if _fin(r[cur]) and r[cur] > 0],
                        key=lambda r: r['dt'], reverse=True)
            if not st:
                continue
            names.add(nm)
            if len(st) == 1:
                ax.plot([st[0]['err'] / 1.12, st[0]['err'] * 1.12], [st[0][cur]] * 2, color=HUE.get(nm, '0.3'), lw=LW[nm])
            else:
                ax.plot([r['err'] for r in st], [r[cur] for r in st], color=HUE.get(nm, '0.3'), lw=LW[nm])
            tab += [(scheme_name(nm), r['M'], r['dt'], r['err'], r[cur], r['src']) for r in st]
        if not names:
            plt.close(fig)
            continue
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\|e(T)\|$')
        ax.set_ylabel(CUR_LABEL[cur])
        ax.set_title(equation_title(case, 'Step 5: cost against the error at $T$', words))
        _legend(ax, names, loc='upper right')
        files.append(o.save(fig, 'F-E_%s' % cur,
                            'Cost (%s) against the error at T, %s; one line per scheme over its stable rungs outside the '
                            'rejected regime (1-D perf_plots F-E).' % ({'cost': 'C_adj for the three-step scheme and its '
                                                                       'nets, C_meas for the comparators',
                                                                       'wall': 'plain measured wall'}[cur], words),
                            ['scheme', 'M', 'dt', 'err', cur, 'source'], tab))
    return files


def fig_M(o, T, case, words, currencies=CUR, targets=TARGETS):
    """F-M: the cost to reach each error level against the grid (columns = error levels)"""
    plt = _plt()
    files = []
    b = base_case(case)[0]
    byN = collections.defaultdict(list)
    for t in T:
        bb, n = base_case(t['case'])
        if bb == b and n:
            byN[n].append(t)
    Ns = sorted(byN)
    if not Ns or base_case(case)[1] != Ns[0]:            # one F-M per case family, in the folder of its coarsest grid
        return files
    for cur in currencies:
        fig, axes = plt.subplots(1, len(targets), figsize=(3.5 * len(targets), 3.6), sharey=True, constrained_layout=True)
        names, tab = set(), []
        for ax, tgt in zip(axes, targets):
            for nm in _present({r['scheme'] for N in Ns for r in byN[N]}):
                xs, ys, hw = [], [], []
                for N in Ns:
                    rs = [r for r in byN[N] if r['scheme'] == nm]
                    if not rs:
                        continue
                    v, h = cost_at(rs, tgt, cur)
                    xs.append(N)
                    ys.append(v if _fin(v) else np.nan)
                    hw.append(h)
                    tab.append((scheme_name(nm), N, tgt, v, h))
                if xs and np.isfinite(ys).any():
                    names.add(nm)
                    _plot_series(ax, xs, ys, hw, nm)
            ax.set_xscale('log', base=2)
            ax.set_yscale('log')
            ax.set_xticks(Ns)
            ax.set_xticklabels([str(n) for n in Ns])
            ax.minorticks_off()
            ax.set_xlabel(r'grid $N$ ($N^3$ cells)')
            ax.set_title(r'$\|e\|=10^{%d}$' % int(round(math.log10(tgt))))
        if not names:
            plt.close(fig)
            continue
        axes[0].set_ylabel(CUR_LABEL[cur])
        _legend(axes[-1], names, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.suptitle(equation_title(case, 'Step 5: cost to reach a given error', _strip_grid(words), grid=False),
                     fontsize=10)
        files.append(o.save(fig, 'F-M_%s' % cur,
                            'Cost (%s) to reach |e| = 1e-3, 1e-6, 1e-8 (columns) against the grid, %s; log-log interpolation '
                            'along each scheme\'s rung ladder; solid = set by accuracy, dashed = set by stability (the '
                            'coarsest stable rung already beats the level). One grid gives one short mark per scheme '
                            '(1-D perf_plots F-M).' % (cur, words), ['scheme', 'N', 'target', cur, 'how'], tab))
    return files


def fig_order(o, T, case, words):
    """order: the error at T against dt, the observed order in the legend"""
    plt = _plt()
    rs = [t for t in T if t['case'] == case]
    fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
    names, tab, ps = set(), [], {}
    for nm in _present({r['scheme'] for r in rs}):
        mine = [r for r in rs if r['scheme'] == nm]
        st = sorted(_stable(mine), key=lambda r: r['dt'], reverse=True)
        if not st:
            continue
        names.add(nm)
        ax.plot([r['dt'] for r in st], [r['err'] for r in st], color=HUE.get(nm, '0.3'), lw=LW[nm], marker='o', ms=3)
        p, nfit, lo, hi, loc = observed_order(mine)
        ps[nm] = p
        tab.append((scheme_name(nm), p, nfit, lo, hi, len(st), ', '.join('%.2f' % x for x in loc)))
    if not names:
        plt.close(fig)
        return []
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\Delta t$')
    ax.set_ylabel(r'$\|e(T)\|$')
    ax.set_title(equation_title(case, 'Step 5: observed order', words))
    _legend(ax, names, label=lambda n: '%s ($p=%s$)' % (scheme_name(n), ('%.2f' % ps[n]) if _fin(ps.get(n)) else '-'),
            loc='lower right')
    return [o.save(fig, 'order', 'Error at T against dt, %s; the legend gives the observed order p: least-squares slope over the '
                                 'stable rungs outside the rejected regime with 10 x reference floor <= err <= 1e-2, at least 3 '
                                 'rungs (1-D perf_plots.observed_order); "-" = fewer than 3 such rungs.' % words,
                   ['scheme', 'p', 'n fit', 'dt fit min', 'dt fit max', 'stable rungs', 'local orders'], tab)]


def fig_D(o, T, fam, N, targets=TARGETS):
    """F-D: the largest stable dt and the dt reaching each error level against the stiffness sigma (one family, one grid)"""
    plt = _plt()
    cases = sorted({t['case'] for t in T if FAMILY.get(base_case(t['case'])[0], 'S') == fam and base_case(t['case'])[1] == N})
    if not cases:
        return []
    lim = {(x['case'], x['scheme']): x for x in stability_limits(T)}
    fig, axes = plt.subplots(1, 1 + len(targets), figsize=(3.3 * (1 + len(targets)), 3.7), sharex=True, sharey=True,
                             constrained_layout=True)
    names, tab, sig_all = set(), [], []
    for nm in _present({t['scheme'] for t in T if t['case'] in cases}):
        pts = []
        for c in cases:
            mine = [t for t in T if t['case'] == c and t['scheme'] == nm]
            if not mine:
                continue
            sg = next((t['sigma'] for t in T if t['case'] == c and _fin(t['sigma']) and t['sigma'] > 0), None)
            if sg is None:
                h = next((t['h_rk3'] for t in T if t['case'] == c and _fin(t['h_rk3']) and t['h_rk3'] > 0), None)
                sg = C_RK3 / h if h else None
            if sg is None:
                continue
            dtm = _f((lim.get((c, nm)) or {}).get('dt_max_stable'))
            dts = [dt_at(mine, tg) for tg in targets]
            tab.append((scheme_name(nm), c, sg, dtm, *dts))
            if not _fin(dtm):
                continue
            pts.append((sg, dtm, dts))
            sig_all.append(sg)
        if not pts:
            continue
        names.add(nm)
        pts.sort(key=lambda p: p[0])
        s = [p[0] for p in pts]
        _plot_series(axes[0], s, [p[1] for p in pts], ['interp'] * len(pts), nm)
        for k, ax in enumerate(axes[1:]):
            _plot_series(ax, s, [p[2][k] if p[2][k] else np.nan for p in pts], ['interp'] * len(pts), nm)
    if not names:
        plt.close(fig)
        return []
    lo, hi = min(sig_all) / 2, max(sig_all) * 2
    sg = np.logspace(math.log10(lo), math.log10(hi), 50)
    axes[0].plot(sg, C_RK3 / sg, color='0.6', lw=0.8)
    axes[0].set_title(r'$\Delta t_{\max}$')
    axes[0].set_ylabel(r'$\Delta t$')
    for ax, tgt in zip(axes[1:], targets):
        ax.set_title(r'$\Delta t\,(\|e\|=10^{%d})$' % int(round(math.log10(tgt))))
    import matplotlib
    for ax in axes:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\sigma$ (row $\sigma$, else $\sigma_{\mathrm{eff}}=C_{\mathrm{RK3}}/h_{\mathrm{RK3}}$)')
        ax.set_xlim(lo, hi)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    _legend(axes[0], names, loc='lower left', fontsize=7)
    fig.suptitle('Step 5: largest stable step and the step reaching each error, %s, $N=%d^3$\n$%s$'
                 % (FAMILY_WORDS[fam], N, EQ[fam]), fontsize=10)
    return [o.save(fig, 'F-D_%s_N%d' % (fam, N),
                   'Largest stable dt (left: the largest stable rung of each ladder, rejected-regime rungs included, as the '
                   '1-D v3 arms; not a bisection) and the dt reaching |e| = 1e-3, 1e-6, 1e-8, against the stiffness sigma '
                   '(the row\'s sigma, else sigma_eff = C_RK3 / h_RK3); grey = C_RK3 / sigma (1-D perf_plots F-D). Cases: %s.'
                   % (', '.join(cases)), ['scheme', 'case', 'sigma', 'dt_max_stable'] + ['dt at %g' % t for t in targets], tab)]


def md_table(T, case):
    cols = ['scheme', 'M', 'dt', 'Nt', 'err', 'f', 'f_start', 'wall', 'cost', 'Cmeas', 'C_start', 'C_refresh', 'T_start',
            'coverage', 'compile_s', 'nsteps', 'nsubfb', 'rejected_regime', 'stable', 'halvings', 'status', 'fail_reason',
            'cost_note', 'Cmeas_note']
    L = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for t in sorted([t for t in T if t['case'] == case], key=lambda t: (str(t['scheme']), -_f(t['M']))):
        L.append('| ' + ' | '.join(_cell(scheme_name(t['scheme']) if c == 'scheme' else t.get(c)) for c in cols) + ' |')
    return '\n'.join(L) + '\n'


def make(dirs, out, sub='performance_20261022', price_root=None, recost=None):
    rows, names = load_rows(dirs)
    merge_recost(rows, recost)
    if price_root:
        price_rows(rows, price_root)
    T = [t for t in perf_table(rows) if t['scheme'] in PLOT_SCHEMES]
    files = []
    lim = stability_limits(T)
    for case in sorted({t['case'] for t in T if t['case']}):
        words = names.get(case) or 'case'
        o = Out(out, sub, case)
        files += fig_E(o, T, case, words)
        files += fig_M(o, T, case, words)
        files += fig_order(o, T, case, words)
        L = [x for x in lim if x['case'] == case]
        extra = ['# Performance rows, %s (one line per scheme and rung; never pooled)\n' % words, md_table(T, case),
                 '\n## Stability limits (1-D rules: dt_max_stable includes rejected-regime rungs, dt_max_formula excludes '
                 'them)\n', '| scheme | rungs | stable | unstable | rejected regime | dt_max_stable | dt_max_formula |',
                 '|---|---|---|---|---|---|---|']
        extra += ['| %s | %s | %s | %s | %s | %s | %s |' % (scheme_name(x['scheme']), x['rungs'], x['stable'], x['unstable'],
                                                           x['rejected_regime'], _cell(_f(x['dt_max_stable'])),
                                                           _cell(_f(x['dt_max_formula']))) for x in L]
        o.write('\n'.join(extra) + '\n')
    for fam in ('S', 'H'):
        for N in sorted({base_case(t['case'])[1] for t in T if base_case(t['case'])[1]}):
            o = Out(out, sub, 'max_dt_%s_N%d' % ({'S': 'flows', 'H': 'heaters'}[fam], N))
            got = fig_D(o, T, fam, N)
            files += got
            if got:
                o.write()
    return files


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] in ('-h', '--help') or '--help' in a:
        print(__doc__)
        sys.exit(0)
    flags = ('--out', '--sub', '--prices', '--recost')

    def opt(k, d=None):
        return a[a.index(k) + 1] if k in a else d
    rc = [a[i + 1] for i, x in enumerate(a) if x == '--recost']
    dirs = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or a[i - 1] not in flags)]
    if not opt('--out') or not dirs:
        raise SystemExit(__doc__)
    print('\n'.join(make(dirs, opt('--out'), opt('--sub', 'performance_20261022'), opt('--prices'), rc)))
