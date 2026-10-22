"""ml3d/perf3d.py -- the comparator-style performance plots of the 3-D lane (3-D port of HOI benchmark/perf_plots.py): every
scheme with rows is drawn, the comparators (third-order Runge-Kutta, the additive Runge-Kutta with the heat term implicit),
the exact three-step scheme, and the ML arms of ml3d/v3/arms.py in distinct colours.

INPUT  rows: every <case>__<scheme>.json of the given directories (experiments/S5_3d/code/s5_run.py and ml3d/v3/arms.py
       write the same schema: rows with M, dt, Nt, err_T (error at T against the case's RK3 reference), f_count (ledger f),
       wall_s (median of the timed runs after one warm-up), compile_s, status; Cmeas when the cost lane has priced the row)
THE TABLE  perf_table(rows): one line per (case, scheme, M) with the three currencies f, wall, Cmeas -- the single source
       of every plotted point (written to md/<sub>/perf_rows.md, per case, never pooled)
PLOTS  per case: error at T vs f, vs plain wall, and vs Cmeas when any row of the case carries it; one line per scheme over
       its finished rungs; captions in md/<sub>/captions.md; PNG only in png/<sub>/
Plot rules: titles 'Step 5: ...' with LaTeX; schemes and cases named in words (no code names on the canvas); aspect not
applicable (line plots); the case's own words come from the row file's 'name'.

  python -B -m ml3d.perf3d DIR [DIR ...] --out OUT [--sub performance] [--prices PRICE_ROOT]
--prices: Cmeas of every row from its ledger and the (case, N, GPU model) price table found by cost3d.find_table under
PRICE_ROOT (= experiments/S5_3d/prices/step_profile_20261022: <case>/N<size>/csv/prices3d_<case>_N<size>_<gpu>.csv)"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(HERE)
if SI not in sys.path:
    sys.path.insert(0, SI)

SCHEME_WORDS = {'rk3': 'third-order Runge-Kutta', 'ark3': 'additive Runge-Kutta, heat implicit',
                'rhem3': 'three-step scheme (exact)', 'rhem3_N2': 'three-step scheme + pass correction',
                'rhem3_N3': 'three-step scheme + learned estimate', 'rhem3_P1': 'three-step scheme + learned predictor',
                'rhem3_all': 'three-step scheme + all three nets',
                'rhem3_N2loop': 'three-step scheme + pass correction retrained in the loop'}
SCHEME_STYLE = {'rk3': ('0.45', 's', '--'), 'ark3': ('tab:brown', 'D', '--'), 'rhem3': ('k', 'o', '-'),
                'rhem3_N2': ('C0', 'o', '-'), 'rhem3_N3': ('C2', 'o', '-'), 'rhem3_P1': ('C3', 'o', '-'),
                'rhem3_all': ('C1', 'o', '-'), 'rhem3_N2loop': ('C4', 'o', '-')}
ORDER = ('rk3', 'ark3', 'rhem3', 'rhem3_N2', 'rhem3_N2loop', 'rhem3_N3', 'rhem3_P1', 'rhem3_all')
CUR = {'f': (r'right-hand-side evaluations $n_f$', 'f'), 'wall': (r'wall time [s] (median of 3, after one warm-up)', 'wall'),
       'Cmeas': (r'measured cost $C_{\rm meas}$ [$f$-units]', 'Cmeas')}


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_rows(dirs):
    out, names = [], {}
    files = []
    for d0 in dirs:                                      # flat (S5 rows) or the save tree <arm>/<case>/json/ (ML arms)
        for d, _, fns in sorted(os.walk(d0)):
            files += [(d, fn) for fn in sorted(fns) if fn.endswith('.json') and '__' in fn]
    for d, fn in files:
        if True:
            res = json.load(open(os.path.join(d, fn)))
            names[res.get('case')] = res.get('name') or names.get(res.get('case'))
            for r in res.get('rows', []):
                r = dict(r)
                r.setdefault('case', res.get('case'))
                r.setdefault('scheme', res.get('scheme'))
                r.setdefault('_gpu', res.get('gpu'))
                r['_src'] = os.path.join(d, fn)
                out.append(r)
    return out, names


def price_rows(rows, price_root):
    """Cmeas of every row from its ledger and the (case, N, GPU model) price table under price_root (Agent A's
    integrators/tools/cost3d.py: coverage preflight, iteration-scaled solve prices when the table carries them); a row with
    no table / an unpriced key keeps Cmeas None and the reason in Cmeas_note"""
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
            r['Cmeas'], r['coverage'], r['price_table'] = c.get('Cmeas'), c.get('coverage'), os.path.basename(path)
            for k in ('f_start', 'C_start', 'T_start'):      # the start apart (1-D cost_start); totals still include it
                if r.get(k) is None and c.get(k) is not None:
                    r[k] = c.get(k)
        except Exception as ex:                              # noqa: BLE001  recorded, never silent
            r['Cmeas_note'] = '%s: %s' % (type(ex).__name__, str(ex)[:160])
    return rows


def perf_table(rows):
    """one line per (case, scheme, M): err, f, wall, Cmeas (the only source of plotted values)"""
    T = []
    for r in rows:
        ok = str(r.get('status', '')).startswith('ok')
        T.append(dict(case=r.get('case'), scheme=r.get('scheme'), M=r.get('M'), dt=r.get('dt'), Nt=r.get('Nt'),
                      err=r.get('err_T') if ok else None, f=r.get('f_count') if ok else None,
                      wall=r.get('wall_s') if ok else None, Cmeas=r.get('Cmeas') if ok else None, status=r.get('status'),
                      coverage=r.get('coverage'), Cmeas_note=r.get('Cmeas_note'),
                      compile_s=r.get('compile_s'), halvings=r.get('halvings'),
                      f_start=r.get('f_start'), C_start=r.get('C_start'), T_start=r.get('T_start'),
                      nsteps=r.get('nsteps'), nsubfb=r.get('nsubfb'), rejected_regime=r.get('rejected_regime'),
                      stable=r.get('stable') if 'stable' in r else _is_stable(r), fail_reason=r.get('fail_reason'),
                      h_rk3=r.get('h_rk3')))
    return T


def _s5():
    """Agent A's s5_run (the single source of the 1-D stability rules); None if it cannot be imported here"""
    try:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = os.path.join(here, 'experiments', 'S5_3d', 'code')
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


def stability_limits(T):
    """per (case, scheme): dt_max_stable (rejected-regime rungs included) and dt_max_formula (excluded) -- s5_run's
    stability_limits (the 1-D evaluate.stability_limits)"""
    S = _s5()
    if S is not None:
        return S.stability_limits(T)
    out = []
    for k in sorted({(t['case'], t['scheme']) for t in T if t.get('dt') is not None}, key=str):
        g = [t for t in T if (t['case'], t['scheme']) == k and t.get('dt') is not None]
        st = [t for t in g if t.get('stable')]
        fo = [t for t in st if not t.get('rejected_regime')]
        out.append(dict(case=k[0], scheme=k[1], rungs=len(g), stable=len(st), unstable=len(g) - len(st),
                        rejected_regime=sum(1 for t in g if t.get('rejected_regime')),
                        dt_max_stable=max((float(t['dt']) for t in st), default=float('nan')),
                        dt_max_formula=max((float(t['dt']) for t in fo), default=float('nan'))))
    return out


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def tex_words(w):
    """'Taylor-Green 64^3' -> 'Taylor-Green $64^3$' (mathtext)"""
    import re
    return re.sub(r'(\d+)\^(\d+)', lambda m: '$%s^{%s}$' % (m.group(1), m.group(2)), w or '')


def fig_err_vs(T, case, cur, case_words):
    plt = _plt()
    case_words = tex_words(case_words)
    pts = [t for t in T if t['case'] == case and _fin(t['err']) and t['err'] > 0 and _fin(t[cur]) and t[cur] > 0]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    present = sorted({t['scheme'] for t in pts}, key=lambda s: ORDER.index(s) if s in ORDER else 99)
    for sc in present:
        P = sorted([t for t in pts if t['scheme'] == sc], key=lambda t: t[cur])
        c, m, ls = SCHEME_STYLE.get(sc, ('C7', 'x', ':'))
        ax.loglog([t[cur] for t in P], [t['err'] for t in P], ls, marker=m, color=c, label=SCHEME_WORDS.get(sc, 'other scheme'))
    ax.set_xlabel(CUR[cur][0])
    ax.set_ylabel(r'error at $T$: $\|u(T)-u_{\rm ref}(T)\|$')
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(r'Step 5: error at $T$ against cost, %s' % case_words, fontsize=10)
    return fig


def md_table(T, case):
    cols = ['scheme', 'M', 'dt', 'Nt', 'err', 'f', 'f_start', 'wall', 'Cmeas', 'C_start', 'T_start', 'coverage', 'compile_s',
            'nsteps', 'nsubfb', 'rejected_regime', 'stable', 'halvings', 'status', 'fail_reason', 'Cmeas_note']
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for t in sorted([t for t in T if t['case'] == case], key=lambda t: (ORDER.index(t['scheme']) if t['scheme'] in ORDER
                                                                       else 99, -(t['M'] or 0))):
        lines.append('| ' + ' | '.join(('%.3g' % t[c]) if isinstance(t[c], float) else ('-' if t[c] is None else str(t[c]))
                                       for c in cols) + ' |')
    return '\n'.join(lines) + '\n'


def _g(v):
    return '%.3g' % v if _fin(v) else '-'


def make(dirs, out, sub='performance_20261022', price_root=None):
    rows, names = load_rows(dirs)
    if price_root:
        price_rows(rows, price_root)
    T = perf_table(rows)
    caps, files = {}, []
    tab = {}
    for case in sorted({t['case'] for t in T if t['case']}):
        # V:/PLAN_3D_SAVE_TREE.md: results/plots/performance_20261022/<case>/{png,md}
        png = os.path.join(out, sub, case, 'png')
        md = os.path.join(out, sub, case, 'md')
        os.makedirs(png, exist_ok=True)
        os.makedirs(md, exist_ok=True)
        words = names.get(case) or 'case'
        lim = [x for x in stability_limits(T) if x['case'] == case]
        tab[case] = ['# Performance rows, %s (one line per scheme and rung; never pooled)\n' % words, md_table(T, case),
                     '\n## Stability limits (1-D rules: dt_max_stable includes rejected-regime rungs, dt_max_formula '
                     'excludes them)\n',
                     '| scheme | rungs | stable | unstable | rejected regime | dt_max_stable | dt_max_formula |',
                     '|---|---|---|---|---|---|---|'] + [
            '| %s | %s | %s | %s | %s | %s | %s |' % (x['scheme'], x['rungs'], x['stable'], x['unstable'],
                                                     x['rejected_regime'], _g(x['dt_max_stable']), _g(x['dt_max_formula']))
            for x in lim]
        caps[case] = []
        for cur in ('f', 'wall', 'Cmeas'):
            fig = fig_err_vs(T, case, cur, words)
            if fig is None:
                continue
            stem = 'err_vs_%s__%d' % (cur, len(files))
            p = os.path.join(png, stem + '.png')
            fig.savefig(p, dpi=130, bbox_inches='tight')
            _plt().close(fig)
            files.append(p)
            caps[case].append('**%s.png**: %s. Error at the end time T against the RK3 reference of the case (scheme norm), '
                        'against %s; one line per scheme over its finished rungs (dt = M h_RK3). Comparators dashed, the '
                        'three-step scheme black, its ML arms in colour. Source rows: %s.'
                        % (stem, words, {'f': 'the count of right-hand-side evaluations',
                                         'wall': 'the plain measured wall (median of 3 timed runs after one warm-up, '
                                                 'compile time excluded)',
                                         'Cmeas': 'the measured cost (ledger counts x measured prices / price of f)'}[cur],
                           ', '.join(sorted({os.path.basename(r['_src']) for r in rows if r.get('case') == case}))))
    for case in caps:
        md = os.path.join(out, sub, case, 'md')
        with open(os.path.join(md, 'captions.md'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n\n'.join(caps[case]) + '\n')
        with open(os.path.join(md, 'perf_rows.md'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(tab[case]))
    return files


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] in ('-h', '--help') or '--help' in a:
        print(__doc__)
        sys.exit(0)
    out = a[a.index('--out') + 1] if '--out' in a else None
    sub = a[a.index('--sub') + 1] if '--sub' in a else 'performance_20261022'
    pr = a[a.index('--prices') + 1] if '--prices' in a else None
    dirs = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or a[i - 1] not in ('--out', '--sub', '--prices'))]
    if not out or not dirs:
        raise SystemExit(__doc__)
    print('\n'.join(make(dirs, out, sub, pr)))
