"""test_herm_plots_v3_rulings.py -- (10 Nov 2026, Sanaa's rulings as revised the same day) on SYNTHETIC ledgers and per-case JSONs in
a temporary folder that is deleted; no simulation.
  1. the cost is NEVER scaled: cost = cost_feq whatever the start; start_info only records the start (steps, time, share);
  2. the marker classes (stability-limited star, short-run hollow marker with a centre dot, non-monotone half fill);
  3. every ratio axis logarithmic; ONE x label and ONE y label on every multi-panel figure of one quantity, none per panel;
     the combined set is A ratio vs M per level, B error vs dt per M, C work vs error per M;
     panel titles carry the equation (as before 10 Nov); every axis log-log except an axis of M (linear M, log y); the
     non-numeric / percent canvases (fallback %, cost-breakdown bars, largest-step dot plot) keep their axes;
     a marked point (short run, stability-limited) stays ON its curve, and a fallback-dominated exclusion never breaks a curve;
  4. the --by-case folder layout: combined work vs dt one PNG per M AND per level, ratio vs M one PNG per level, no all-levels PNG;
     fallback-dominated HERM runs out of the ratio-vs-dt panels; cost_rows.csv records the start without any scaled cost.
python test_herm_plots_v3_rulings.py  (or pytest)"""
import os, sys, json, math, csv, shutil, tempfile, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import herm_plots_v2 as V
from test_herm_plots_v2_exact import with_searches
from test_hermes_plots import synth_case

SHARED_KINDS = ('order_of_accuracy_vs_comparators_full', 'cost_vs_error_vs_comparators_full', 'exact_ratio_at_equal_error_vs_dt_full',
                'exact_ratio_at_equal_error_vs_q', 'combined_ratio_at_equal_error_vs_M', 'combined_order_vs_dt',
                'combined_work_vs_error')
SHARED_COMPOSITES = ('exact_matched_error_ratio_vs_resolution_1x2', 'temporal_convergence_2x2', 'work_precision_2x2',
                     'largest_completed_step_1x2')


def row(scheme, N, span, cost, T=1.0, stable=True):
    return dict(scheme=scheme, method=scheme, Nt=N, dt=T / N, T=T, start_span_steps=span if stable else None, stable=stable,
                cost_feq=cost)


def test_cost_never_scaled():
    for N, s in ((4, 3), (8, 3), (12, 3), (13, 3), (4, 1), (5, 1), (471, 1), (9, 0)):
        r = row('X', N, s, 123.4, T=0.3)
        assert V.cost(r) == 123.4                                   # exactly the stored post-start cost, any start
        si = V.start_info(r)
        assert si['span'] == s and abs(si['t_start'] - s * 0.3 / N) <= 1e-15 and abs(si['share'] - s / N) <= 1e-15
        assert si['extrapolated'] == (s / N >= 0.25) and set(si) == {'span', 't_start', 'share', 'extrapolated'}
    assert V.extrapolated(row('H', 12, 3, 1.0)) and not V.extrapolated(row('H', 13, 3, 1.0))
    assert V.extrapolated(row('C', 4, 1, 1.0)) and not V.extrapolated(row('C', 5, 1, 1.0))
    si = V.start_info(row('X', 10, 1, 2.0, stable=False))
    assert si['span'] is None and not si['extrapolated']
    assert not hasattr(V, 'steady_cost') and not hasattr(V, 'COST_METRIC') and 'scaled' not in V.COSTDEF


def test_marker_classes():
    import matplotlib.pyplot as plt
    base = dict(kind='exact', nonmono=False, nm1_unstable=False, err_N=0.9e-6, herm_extrap=False, comp_extrap=False, stab_limited=False)
    assert V.stability_limited(dict(base, nm1_unstable=True, err_N=0.9e-8), 1e-6)
    assert not V.stability_limited(dict(base, nm1_unstable=True, err_N=0.5e-6), 1e-6)
    assert not V.stability_limited(dict(base, nm1_unstable=False, err_N=1e-9), 1e-6)
    cases = {
        'plain': (dict(base), [], 's', 'filled'),
        'stab': (dict(base, stab_limited=True), ['stability_limited'], '*', 'filled'),
        'herm_short': (dict(base, herm_extrap=True), ['start_extrapolated'], 's', 'hollow'),
        'comp_short': (dict(base, comp_extrap=True), ['start_extrapolated'], 's', 'hollow'),
        'nonmono': (dict(base, nonmono=True), ['non_monotone'], 's', 'left'),
        'stab_short': (dict(base, stab_limited=True, herm_extrap=True), ['stability_limited', 'start_extrapolated'], '*', 'hollow')}
    for name, (p, want, mk, fill) in cases.items():
        assert V.point_classes(p, 'ratio') == want, name
        fig, ax = plt.subplots()
        V.plot_exact_point(ax, 1.0, 1.0, 'ARK3', p, 'ratio')
        ls = ax.get_lines()
        assert ls[0].get_marker() == mk, (name, ls[0].get_marker())
        if fill == 'hollow':
            assert len(ls) == 2 and ls[0].get_markerfacecolor() == 'none' and ls[1].get_marker() == 'o', name
            assert ls[1].get_markersize() < ls[0].get_markersize()
        else:
            assert len(ls) == 1 and ls[0].get_markerfacecolor() not in ('none', 'white'), name
            assert ls[0].get_fillstyle() == ('left' if fill == 'left' else 'full'), name
        plt.close(fig)
    assert V.point_classes(dict(base, herm_extrap=True), 'comp') == []


def test_wins_rule_synthetic_pairs():
    """the wins-only rule on synthetic pairs: per comparator, with exact l2 pairs HERM wins it iff the share with ratio < 1 is above
    0.5 (non-fallback-dominated HERM runs only); with NO exact pair HERM wins it iff the comparator never reaches the HERM error
    (stability-limited / can't reach HERM error level), any other missing pair (not run, ladder floor) keeps the case out"""
    real = V.exact_pair
    table = {}                                       # (run id, comparator) -> ratio, or a non-exact kind

    def fake(case, r, m, norm):
        assert norm == 'l2'
        x = table.get((r['id'], m), 'not_run')
        return dict(kind=x) if isinstance(x, str) else dict(kind='exact', ratio=x)
    V.exact_pair = fake
    try:
        runs = [dict(id=i, rejected_regime=False) for i in range(5)]
        items = [(None, r) for r in runs]
        def setr(m, vals):
            for i, x in enumerate(vals): table[(i, m)] = x
        table.clear(); setr('A', [0.5, 0.5, 0.5, 2, 2]); setr('B', [0.1] * 5)              # A 3/5 = 0.6, B 5/5
        rec = V.win_record(items, ['A', 'B']); assert rec == {'A': (3, 5, ()), 'B': (5, 5, ())}
        assert V.herm_wins(rec) == (True, [], [])
        table.clear(); setr('A', [0.5, 0.5, 2, 2, 'not_reached']); setr('B', [0.1] * 5)    # A 2/4 = 0.5: not ABOVE 0.5
        rec = V.win_record(items, ['A', 'B']); assert rec['A'] == (2, 4, ('not_reached',)) and V.herm_wins(rec) == (False, ['A'], [])
        table.clear(); setr('A', ['not_reached'] * 5); setr('B', [0.1] * 5)                # A never reaches the error: a HERM win
        assert V.herm_wins(V.win_record(items, ['A', 'B'])) == (True, [], ['A'])
        table.clear(); setr('A', ['not_reached'] * 4 + ['floor']); setr('B', [0.1] * 5)     # A meets at its floor once: out
        assert V.herm_wins(V.win_record(items, ['A', 'B'])) == (False, ['A'], [])
        table.clear(); setr('B', [0.1] * 5)                                                  # A not run: out
        assert V.herm_wins(V.win_record(items, ['A', 'B'])) == (False, ['A'], [])
        runs[3]['rejected_regime'] = runs[4]['rejected_regime'] = True                    # fallback-dominated runs do not count
        table.clear(); setr('A', [0.5, 0.5, 2, 9, 9]); setr('B', [0.1] * 5)
        rec = V.win_record(items, ['A', 'B']); assert rec == {'A': (2, 3, ()), 'B': (3, 3, ())} and V.herm_wins(rec)[0]
        assert V.win_record([(None, None)], ['A']) == {'A': (0, 0, ())}                   # a level with no HERM run at this M
        assert V.herm_wins({'A': (0, 0, ())}) == (False, ['A'], [])
        assert V.NOPAIR == "stability-limited / can't reach HERM error level"
    finally:
        V.exact_pair = real


def campaign(tmp):
    C = os.path.join(tmp, 'plain_picard_halves_g7_vs_comparators', 'run_2026-11-03_2217_rules_g7_20261024_halves')
    os.makedirs(C)
    stems = ('burgers_steep_shock_synthetic', 'fisher_kpp__fisherkpp')
    for s in stems:
        for M in (256, 512):
            d = with_searches(synth_case(s, M))
            if s == stems[1]:                          # a stability-limited pair: N*-1 unstable, err(N*) far below eps*
                for r in d['rows']:
                    if r['scheme'] == V.JSON_HERM:
                        e = r['equal_error_exact'][V.COMPARATORS[3]]['l2']
                        N = e['N_star']; e['err_N_star'] = e['e_hermes'] / 50
                        for x in d['rows']:
                            if x['scheme'] == V.COMPARATORS[3] and x['Nt'] == N and x['err_T_rel_l2'] is not None \
                                    and abs(x['err_T_rel_l2'] - 0.99 * e['e_hermes']) <= 1e-12 * e['e_hermes']:
                                x['err_T_rel_l2'] = e['err_N_star']
            with open(os.path.join(C, f'{s}__M{M}.json'), 'w') as fh: json.dump(d, fh)
    return os.path.dirname(C), stems


NOT_LOGLOG = ('fallbacks_base_only', 'cost_breakdown', 'largest_stable_step_vs_comparators')   # percent / categorical canvases


def on_curve(ax):
    """every marked point (short run: '_extrap' / '_p' with an open face; star) lies on a drawn curve of the same colour"""
    import matplotlib.colors as mc
    curves = [l for l in ax.get_lines() if l.get_label() in ('_l', '_herm_line', '_sweep') or
              (l.get_label().startswith('_') and l.get_linestyle() not in ('None', 'none', '') and len(l.get_xdata()) > 1)]
    bad = []
    for l in ax.get_lines():
        marked = l.get_label() == '_extrap' or (l.get_label() == '_p' and (l.get_marker() == '*' or l.get_markerfacecolor() == 'none'))
        if not marked: continue
        x, y = l.get_xdata()[0], l.get_ydata()[0]
        if not any(any(abs(a - x) <= 1e-12 * abs(x) and abs(b - y) <= 1e-12 * abs(y) for a, b in zip(c.get_xdata(), c.get_ydata()))
                   for c in curves if mc.same_color(c.get_color(), l.get_markeredgecolor())):
            bad.append((x, y))
    return bad


def test_render_by_case(tmp=None):
    tmp = tmp or tempfile.mkdtemp(prefix='herm_v3_rulings_')
    figs = []
    real_save = V.Out.save

    def spy(self, fig, kind, stem, caption, sources, **kw):
        sup = lambda name: getattr(fig, name, None)
        figs.append(dict(kind=kind, stem=stem, cap=caption, n=len(fig.axes),
                         ratio=[ax.get_yscale() for ax in fig.axes if 'ratio' in V.ylabel_of(ax)],
                         own=[(ax.get_xlabel(), ax.get_ylabel()) for ax in fig.axes],
                         supx=sup('_supxlabel').get_text() if sup('_supxlabel') else '',
                         supy=sup('_supylabel').get_text() if sup('_supylabel') else '',
                         titles=[ax.get_title(loc='left') for ax in fig.axes],
                         scales=[(V.xlabel_of(ax), ax.get_xscale(), ax.get_yscale()) for ax in fig.axes],
                         on_curve=[on_curve(ax) for ax in fig.axes],
                         ratio_pts=[[x for l in ax.get_lines() if l.get_label() == '_p' for x in l.get_xdata()]
                                    for ax in fig.axes if 'ratio' in V.ylabel_of(ax)],
                         work_pts=[[x for l in ax.get_lines() if l.get_label() in ('_p', '_s', '_extrap') for x in l.get_xdata()]
                                   for ax in fig.axes if V.ylabel_of(ax).startswith('work (')]))
        return real_save(self, fig, kind, stem, caption, sources, **kw)
    V.Out.save = spy
    try:
        C, stems = campaign(tmp)
        out = os.path.join(tmp, 'plots_v3')
        assert V.main(['--json', C, '--out', out, '--exact', '--by-case', '--regimes', f'{stems[0]},{stems[1]}',
                       '--composite-M', '256,512', '--detail-M', '256', '--baselines', 'SDIRK3,ETDRK4,EXPRB43,ROS3P']) == 0
        assert any(d['stem'].startswith('temporal_convergence_2x2') for d in figs)
        # ---- layout
        top = sorted(os.listdir(out)); pngs = [n for n in top if n.endswith('.png')]
        vs_M = [n for n in pngs if n.startswith('work_ratio_at_exact_matched_error_vs_resolution__all_cases_eps')]  # A: per level
        order = [n for n in pngs if n.startswith('temporal_convergence_by_method__all_cases_M')]                     # B: per M
        wp = [n for n in pngs if n.startswith('work_precision_by_method__all_cases_M')]                             # C: per M
        assert sorted(vs_M + order + wp) == pngs and vs_M and order and wp, pngs
        assert sorted(order) == ['temporal_convergence_by_method__all_cases_M256.png', 'temporal_convergence_by_method__all_cases_M512.png']
        assert sorted(wp) == ['work_precision_by_method__all_cases_M256.png', 'work_precision_by_method__all_cases_M512.png']
        assert not any('all_levels' in n or n.startswith('work_at_exact_matched_error_vs_dt') for n in pngs)
        files = [n for n in top if os.path.isfile(os.path.join(out, n))]
        assert set(files) - set(pngs) == {'captions.txt', 'manifest_herm_plots_v2.csv', 'coverage_herm_plots_v2.csv', 'cost_rows.csv'}
        eqs = sorted({V.gslug(c) for c in V.load([C])})
        assert sorted(n for n in top if os.path.isdir(os.path.join(out, n))) == sorted(eqs + [V.CROSS, V.WINS_DIR])
        wo = sorted(os.listdir(os.path.join(out, V.WINS_DIR)))                 # wins-only versions: suffix, same kinds, subset
        assert 'captions.txt' in wo and all(n == 'captions.txt' or (n.endswith('__wins_only.png') and n.replace('__wins_only', '') in pngs)
                                            for n in wo), wo
        wcap = open(os.path.join(out, V.WINS_DIR, 'captions.txt'), encoding='utf-8').read()
        assert len(wo) > 1 and wcap.count('Wins only: the same figure restricted') >= len(wo) - 1 and 'Cases excluded' in wcap
        for d in eqs + [V.CROSS]:
            names = os.listdir(os.path.join(out, d))
            assert 'captions.txt' in names and all(n.endswith('.png') or n == 'captions.txt' for n in names), names
        cases = V.load([C])
        # ---- axes, labels, titles, captions
        for d in figs:
            assert all(sc == 'log' for sc in d['ratio']), (d['stem'], d['ratio'])
            if d['kind'] not in NOT_LOGLOG and not d['stem'].startswith(('iterations_and_fallback', 'herm_cost_diagnostics')):
                for xl, xs, ys in d['scales']:
                    want = ('linear', 'log') if '$M$' in xl else ('log', 'log')
                    assert (xs, ys) == want, (d['kind'], d['stem'], xl, xs, ys)
            if d['kind'] != 'exact_ratio_at_equal_error_vs_q': assert not any(d['on_curve']), (d['stem'], d['on_curve'])  # a scatter there
            shared = d['kind'] in SHARED_KINDS or (d['kind'] == 'composites' and d['stem'].startswith(SHARED_COMPOSITES))
            if shared:
                assert d['supx'] and d['supy'], (d['kind'], d['stem'])
                assert all(x == '' and y == '' for x, y in d['own']), (d['stem'], d['own'])
                if d['kind'] != 'exact_ratio_at_equal_error_vs_q':                                # pair names only there, as before
                    assert all('\n' in t for t in d['titles'] if t), (d['stem'], d['titles'])       # the equation line is back
            if d['supy'].startswith('work') or any(y.startswith('work (') for _, y in d['own']):
                assert all(not y or y.startswith(('work (RHS-evaluation equivalents)', 'work ratio', 'share of counted work')) for _, y in d['own'])
            assert '(RHS evaluations)' not in d['cap'] and 'startfree' not in d['cap'] and 'scaled' not in d['cap']
            assert not V.FORBIDDEN.search(d['cap'])
            if d['kind'] in V.EXACT_KINDS + ('combined_ratio_at_equal_error_vs_M',):   # exact-pair figures
                assert "comparator's cheapest stable run; its error is below the target" in d['cap'], d['stem']
        # ---- fallback-dominated HERM runs: on the work axis, never on the ratio axes
        case = next(c for c in cases if c['M'] == 512 and c['case_stem'] == stems[0])
        rej = [V.dt_(r) for r in V.herm_runs(case, 'l2') if r.get('rejected_regime')]
        assert rej
        for d in figs:
            if d['kind'] in ('exact_work_at_equal_error_vs_dt', 'exact_ratio_at_equal_error_vs_dt_full') and d['stem'] == V.stem(case):
                for xs in d['ratio_pts']: assert not any(abs(x - rej[0]) <= 1e-12 for x in xs), d['stem']
                if d['kind'] == 'exact_work_at_equal_error_vs_dt': assert any(abs(x - rej[0]) <= 1e-12 for x in d['work_pts'][0])
        # ---- the record: start steps, no scaled cost
        rows = list(csv.DictReader(open(os.path.join(out, 'cost_rows.csv'), encoding='utf-8')))
        assert rows and not any('scale' in k or 'startfree' in k for k in rows[0])
        for r in rows:
            if r['stable'] != 'True': assert r['start_steps'] == ''; continue
            N, s = int(r['Nt']), int(r['start_steps'])
            assert (r['short_run_start_ge_25pct'] == 'True') == (s / N >= 0.25)
        man = list(csv.DictReader(open(os.path.join(out, 'manifest_herm_plots_v2.csv'), encoding='utf-8')))
        assert set(man[0]) == {'kind', 'png', 'data_files'}
    finally:
        V.Out.save = real_save
        shutil.rmtree(tmp, ignore_errors=True)


def test_load_refuses_missing_span(tmp=None):
    tmp = tmp or tempfile.mkdtemp(prefix='herm_v3_rulings_')
    try:
        d = with_searches(synth_case('burgers_steep_shock_synthetic', 256))
        next(r for r in d['rows'] if r['stable'])['start_span_steps'] = None
        p = os.path.join(tmp, 'x__M256.json')
        with open(p, 'w') as fh: json.dump(d, fh)
        try: V.load([p]); raise AssertionError('a completed row without its start span was accepted')
        except V.InputError as e: assert 'start_span_steps' in str(e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    test_cost_never_scaled(); test_marker_classes(); test_wins_rule_synthetic_pairs(); test_load_refuses_missing_span(); test_render_by_case()
    print('test_herm_plots_v3_rulings: OK')
