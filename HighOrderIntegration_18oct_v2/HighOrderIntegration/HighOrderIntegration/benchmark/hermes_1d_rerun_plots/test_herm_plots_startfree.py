"""test_herm_plots_startfree.py -- (10 Nov 2026) checks of the start-free cost metric startfree_v1 and of Sanaa's 10 Nov plot rulings,
on SYNTHETIC ledgers and per-case JSONs in a temporary folder that is deleted; no simulation.
  1. the scaling function steady_cost on synthetic ledgers (factor N / (N - s), t_start = s dt, the 25 % boundary, missing span);
  2. both sides on the same window: equal per-step work on HERM (start 3 steps), a one-step comparator (1 step) and BDF4 (3 steps)
     gives equal start-free work and ratio 1, where the raw post-start ratio is not 1;
  3. the marker classes (stability-limited star, start-extrapolated hollow with a centre dot, non-monotone half fill);
  4. every ratio axis logarithmic, the work label in RHS-evaluation equivalents, the metric tag in every caption;
  5. the --by-case folder layout, the fallback-dominated HERM runs left out of the ratio-vs-dt panels, and the record csv files.
python test_herm_plots_startfree.py  (or pytest)"""
import os, sys, json, math, csv, shutil, tempfile, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import herm_plots_v2 as V
from test_herm_plots_v2_exact import with_searches, COMP_COST
from test_hermes_plots import synth_case


def row(scheme, N, span, per_step, T=1.0, stable=True):
    """a synthetic ledger row of a fixed-step method: its post-start work = per_step x (N - span), as the audit measured
    (SSPRK3 / ARK3: cost = a (N - 1) exactly)"""
    return dict(scheme=scheme, method=scheme, Nt=N, dt=T / N, T=T, start_span_steps=span if stable else None, stable=stable,
                cost_feq=per_step * (N - span))


def test_steady_cost_synthetic():
    for N, s in ((4, 3), (8, 3), (12, 3), (13, 3), (4, 1), (5, 1), (471, 1), (9, 0)):
        r = row('X', N, s, 7.0, T=0.3)
        sc = V.steady_cost(r)
        assert sc['metric'] == V.COST_METRIC == 'startfree_v1'
        assert sc['span'] == s and abs(sc['t_start'] - s * 0.3 / N) <= 1e-15
        assert abs(sc['window'] - (0.3 - s * 0.3 / N)) <= 1e-15
        assert abs(sc['scale'] - N / (N - s)) <= 1e-13 * N                    # T / (T - t_start) = N / (N - s)
        assert abs(sc['scaled'] - 7.0 * N) <= 1e-12 * 7.0 * N                  # per-step work x all N steps of [0, T]
        assert abs(sc['raw'] - 7.0 * (N - s)) <= 1e-12 * 7.0 * N
        assert sc['extrapolated'] == (s / N >= 0.25)
        assert V.cost(r) == sc['scaled'] and V.raw_cost(r) == r['cost_feq']
    # the 25 % boundary: HERM N <= 12 extrapolated, N = 13 not; a one-step method at N = 4 extrapolated, N = 5 not
    assert V.extrapolated(row('H', 12, 3, 1.0)) and not V.extrapolated(row('H', 13, 3, 1.0))
    assert V.extrapolated(row('C', 4, 1, 1.0)) and not V.extrapolated(row('C', 5, 1, 1.0))
    # T absent: T = N dt
    r = row('X', 10, 3, 2.0, T=0.5); del r['T']
    assert abs(V.steady_cost(r)['scale'] - 10 / 7) <= 1e-14
    # a run that did not complete (no span): nan, never a number
    sc = V.steady_cost(row('X', 10, 1, 2.0, stable=False))
    assert math.isnan(sc['scaled']) and math.isnan(sc['scale']) and not sc['extrapolated']


def test_same_window_both_sides():
    """the defect of the audit: HERM drops 3 of its steps, a one-step comparator 1, BDF4 3. With equal per-step work the raw ratio
    is (N - 3) / (N - 1) (HERM looks cheaper for nothing); the start-free ratio is exactly 1 at every N"""
    for N in (4, 5, 8, 16, 128):
        h, c, b = row('HERMES', N, 3, 11.0), row('ARK3', N, 1, 11.0), row('BDF4', N, 3, 11.0)
        assert abs(V.cost(h) / V.cost(c) - 1.0) <= 1e-13 and abs(V.cost(b) / V.cost(c) - 1.0) <= 1e-13
        assert abs(V.raw_cost(h) / V.raw_cost(c) - (N - 3) / (N - 1)) <= 1e-13
        for r in (h, c, b):                      # every side covers the same full horizon: window x factor = T
            sc = V.steady_cost(r); assert abs(sc['window'] * sc['scale'] - r['T']) <= 1e-14
    # at different N the comparison is per unit time over [0, T]: a per-step work a over N_H steps vs b over N_C steps
    h, c = row('HERMES', 4, 3, 100.0), row('SSPRK3', 471, 1, 3.0)
    assert abs(V.cost(h) / V.cost(c) - (100.0 * 4) / (3.0 * 471)) <= 1e-13
    # and through the exact pair (synthetic case file): the plotted ratio = scaled HERM work / scaled comparator work at N*
    tmp = tempfile.mkdtemp(prefix='herm_startfree_')
    try:
        jd = os.path.join(tmp, 'json'); os.makedirs(jd)
        with open(os.path.join(jd, 'burgers_steep_shock_synthetic__M256.json'), 'w') as fh:
            json.dump(with_searches(synth_case('burgers_steep_shock_synthetic', 256)), fh)
        case = V.load([jd])[0]
        for r in V.herm_runs(case, 'l2'):
            for m in V.COMPARATORS:
                p = V.exact_pair(case, r, m, 'l2')
                if p['kind'] != 'exact': continue
                cr = p['comp_row']
                hs, cs = V.steady_cost(r), V.steady_cost(cr)
                assert abs(p['ratio'] - hs['scaled'] / cs['scaled']) <= 1e-13 * p['ratio']
                assert abs(p['ratio_raw'] - r['cost_feq'] / cr['cost_feq']) <= 1e-13 * p['ratio_raw']
                assert abs(p['ratio'] / p['ratio_raw'] - hs['scale'] / cs['scale']) <= 1e-12
                assert abs(p['cost'] - COMP_COST * p['N']) <= 1e-9 * p['cost']
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_marker_classes():
    import matplotlib.pyplot as plt
    base = dict(kind='exact', nonmono=False, nm1_unstable=False, err_N=0.9e-6, herm_extrap=False, comp_extrap=False, stab_limited=False)
    # stability-limited = N*-1 did not complete AND err(N*) < eps*/10
    assert V.stability_limited(dict(base, nm1_unstable=True, err_N=0.9e-8), 1e-6)
    assert not V.stability_limited(dict(base, nm1_unstable=True, err_N=0.5e-6), 1e-6)      # unstable N*-1 but error near target
    assert not V.stability_limited(dict(base, nm1_unstable=False, err_N=1e-9), 1e-6)       # far below but N*-1 completed and missed
    cases = {
        'plain': (dict(base), [], 's', 'filled'),
        'stab': (dict(base, stab_limited=True), ['stability_limited'], '*', 'filled'),
        'herm_ex': (dict(base, herm_extrap=True), ['start_extrapolated'], 's', 'hollow'),
        'comp_ex': (dict(base, comp_extrap=True), ['start_extrapolated'], 's', 'hollow'),
        'nonmono': (dict(base, nonmono=True), ['non_monotone'], 's', 'left'),
        'stab_ex': (dict(base, stab_limited=True, herm_extrap=True), ['stability_limited', 'start_extrapolated'], '*', 'hollow')}
    for name, (p, want, mk, fill) in cases.items():
        assert V.point_classes(p, 'ratio') == want, name
        fig, ax = plt.subplots()
        V.plot_exact_point(ax, 1.0, 1.0, 'ARK3', p, 'ratio')
        ls = ax.get_lines()
        assert ls[0].get_marker() == mk, (name, ls[0].get_marker())
        if fill == 'hollow':
            assert len(ls) == 2 and ls[0].get_markerfacecolor() == 'white' and ls[1].get_marker() == 'o', name   # + centre dot
            assert ls[1].get_markersize() < ls[0].get_markersize()
        else:
            assert len(ls) == 1 and ls[0].get_markerfacecolor() != 'white', name
            assert ls[0].get_fillstyle() == ('left' if fill == 'left' else 'full'), name
        plt.close(fig)
    # on a work axis (side 'comp') only the comparator run's own start counts
    assert V.point_classes(dict(base, herm_extrap=True), 'comp') == []
    # HERM work markers: a start-extrapolated run is hollow with a dot, others keep their run-status marker
    fig, ax = plt.subplots()
    rs = [dict(row('HERMES', 4, 3, 1.0), err_T_rel_l2=1e-3, rejected_regime=False, counts={'substep_fallbacks': 0}),
          dict(row('HERMES', 64, 3, 1.0), err_T_rel_l2=1e-6, rejected_regime=False, counts={'substep_fallbacks': 0})]
    for r in rs: r['method'] = V.HERM
    V.herm_status_points(ax, rs, 'l2', V.dt_, V.cost, mark_extrap=True)
    labs = [l.get_label() for l in ax.get_lines()]
    assert labs == ['_extrap', '_extrap_dot', '_s'], labs
    plt.close(fig)


def campaign(tmp):
    """two equations at two resolutions (one with a fallback-dominated HERM run at M = 512) in one run folder"""
    C = os.path.join(tmp, 'plain_picard_halves_g7_vs_comparators', 'run_2026-11-03_2217_rules_g7_20261024_halves')
    os.makedirs(C)
    stems = ('burgers_steep_shock_synthetic', 'fisher_kpp__fisherkpp')
    for s in stems:
        for M in (256, 512):
            d = with_searches(synth_case(s, M))
            if s == stems[1]:                          # a stability-limited pair: the N*-1-unstable comparator far below eps*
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


def test_render_by_case_layout_axes_and_records(tmp=None):
    tmp = tmp or tempfile.mkdtemp(prefix='herm_startfree_')
    figs = []
    real_save = V.Out.save

    def spy(self, fig, kind, stem, caption, sources, **kw):
        figs.append(dict(kind=kind, stem=stem, cap=caption, texts=V.canvas_texts(fig),
                         ratio=[ax.get_yscale() for ax in fig.axes if 'ratio' in ax.get_ylabel()],
                         ylabels=[ax.get_ylabel() for ax in fig.axes],
                         ratio_pts=[(ax.get_xlabel(), [x for l in ax.get_lines() if l.get_label() == '_p' for x in l.get_xdata()])
                                    for ax in fig.axes if 'ratio' in ax.get_ylabel()],
                         work_pts=[[x for l in ax.get_lines() if l.get_label() in ('_p', '_s', '_extrap') for x in l.get_xdata()]
                                   for ax in fig.axes if ax.get_ylabel().startswith('work (')]))
        return real_save(self, fig, kind, stem, caption, sources, **kw)
    V.Out.save = spy
    try:
        C, stems = campaign(tmp)
        out = os.path.join(tmp, 'plots_v3_startfree')
        rc = V.main(['--json', C, '--out', out, '--exact-only', '--by-case', '--regimes', f'{stems[0]},{stems[1]}'])
        assert rc == 0
        # ---- 5. folder layout: the combined figures (and nothing else but records) in the output folder itself
        top = sorted(os.listdir(out))
        pngs = [n for n in top if n.endswith('.png')]
        assert pngs and all(n.startswith(('work_at_exact_matched_error_vs_dt__all_cases_M',
                                          'work_ratio_at_exact_matched_error_vs_resolution__all_cases_')) for n in pngs), pngs
        assert 'work_at_exact_matched_error_vs_dt__all_cases_M256.png' in pngs and \
               'work_at_exact_matched_error_vs_dt__all_cases_M512.png' in pngs
        assert 'work_ratio_at_exact_matched_error_vs_resolution__all_cases_all_levels.png' in pngs
        assert any(n.endswith('_eps1e-04.png') for n in pngs)
        files = [n for n in top if os.path.isfile(os.path.join(out, n))]
        assert set(files) - set(pngs) == {'captions.txt', 'manifest_herm_plots_v2.csv', 'coverage_herm_plots_v2.csv',
                                          'startfree_cost_rows.csv', 'startfree_pairs.csv'}, files
        subs = sorted(n for n in top if os.path.isdir(os.path.join(out, n)))
        eqs = sorted({V.gslug(c) for c in V.load([C])})
        assert subs == sorted(eqs + [V.CROSS]), subs
        man = list(csv.DictReader(open(os.path.join(out, 'manifest_herm_plots_v2.csv'), encoding='utf-8')))
        assert all(m['cost_metric'] == V.COST_METRIC for m in man)
        for m in man:
            folder = os.path.basename(os.path.dirname(m['png']))
            srcs = m['data_files'].split(';')
            if m['kind'] in V.MAIN_KINDS: assert os.path.dirname(m['png']) == os.path.abspath(out), m
            elif m['kind'] in ('composites', 'exact_ratio_at_equal_error_vs_q'): assert folder == V.CROSS, m
            else:                                     # a per-case / per-equation figure sits in its equation's folder
                assert len({s.split('__M')[0] for s in srcs}) == 1 and folder in eqs, m
                stem_of = srcs[0].split('__M')[0]
                assert folder == next(V.gslug(c) for c in V.load([C]) if os.path.basename(c['path']) == srcs[0]), m
                assert stem_of in srcs[0]
        for d in [os.path.join(out, s) for s in subs]:
            names = os.listdir(d)
            assert 'captions.txt' in names and all(n.endswith('.png') or n == 'captions.txt' for n in names), names
        # ---- 4. log ratio axes everywhere, ratio vs q included; the work label; the metric tag in every caption
        kinds = collections.Counter(d['kind'] for d in figs)
        assert kinds['exact_ratio_at_equal_error_vs_q'] == 1 and kinds['combined_ratio_at_equal_error_vs_M'] >= 2
        for d in figs:
            assert all(sc == 'log' for sc in d['ratio']), (d['stem'], d['ratio'])
            if d['kind'] != 'combined_work_at_equal_error_vs_dt': assert d['ratio'], d['stem']
            assert not any('(RHS evaluations)' in y for y in d['ylabels']), d['ylabels']
            assert all(y.startswith('work (RHS-evaluation equivalents)') or 'ratio' in y or y == '' for y in d['ylabels']), d['ylabels']
            assert V.COST_METRIC in d['cap'] and '(RHS evaluations)' not in d['cap']
            assert not V.FORBIDDEN.search(d['cap'])
            assert "comparator's cheapest stable run; its error is below the target" in d['cap'], d['stem']
        # ---- 3. fallback-dominated HERM runs: on the work axis of the vs-dt figure, never on its ratio axes
        case = next(c for c in V.load([C]) if c['M'] == 512 and c['case_stem'] == stems[0])
        rej = [V.dt_(r) for r in V.herm_runs(case, 'l2') if r.get('rejected_regime')]
        assert rej
        for d in figs:
            if d['kind'] in ('exact_work_at_equal_error_vs_dt', 'exact_ratio_at_equal_error_vs_dt_full') and d['stem'] == V.stem(case):
                for _, xs in d['ratio_pts']: assert not any(abs(x - rej[0]) <= 1e-12 for x in xs), d['stem']
                if d['kind'] == 'exact_work_at_equal_error_vs_dt':
                    assert any(abs(x - rej[0]) <= 1e-12 for x in d['work_pts'][0])
                assert 'left out of the ratio panels: dt = %.3g' % rej[0] in d['cap']
        # ---- 1/2 on the records: every completed row's scaled work = raw x N / (N - s); the pair ratios
        rows = list(csv.DictReader(open(os.path.join(out, 'startfree_cost_rows.csv'), encoding='utf-8')))
        assert rows and all(r['cost_metric'] == V.COST_METRIC for r in rows)
        for r in rows:
            if r['stable'] != 'True': assert r['start_steps'] == ''; continue
            N, s = int(r['Nt']), int(r['start_steps'])
            assert abs(float(r['scale_factor']) - N / (N - s)) <= 1e-12 * N
            assert abs(float(r['cost_startfree']) - float(r['cost_post_start_raw']) * N / (N - s)) <= 1e-12 * float(r['cost_startfree'])
            assert (r['start_extrapolated'] == 'True') == (s / N >= 0.25)
        prs = list(csv.DictReader(open(os.path.join(out, 'startfree_pairs.csv'), encoding='utf-8')))
        ex = [p for p in prs if p['pair'] == 'exact']
        assert ex and any(p['stability_limited'] == 'True' for p in ex)
        for p in ex:
            assert abs(float(p['ratio_startfree']) - float(p['herm_cost_startfree']) / float(p['comp_cost_startfree'])) <= \
                1e-12 * float(p['ratio_startfree'])
            assert (p['verdict_flips'] == 'True') == ((float(p['ratio_raw']) < 1) != (float(p['ratio_startfree']) < 1))
        # the all-levels caption carries the line-style key (the canvas has no level legend)
        al = next(d for d in figs if d['stem'] == 'all_cases_all_levels')
        assert 'Line-style key: eps* near' in al['cap'] and not any('1e-0' in t for t in al['texts'])
    finally:
        V.Out.save = real_save
        shutil.rmtree(tmp, ignore_errors=True)


def test_load_refuses_missing_span(tmp=None):
    tmp = tmp or tempfile.mkdtemp(prefix='herm_startfree_')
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
    test_steady_cost_synthetic(); test_same_window_both_sides(); test_marker_classes(); test_load_refuses_missing_span()
    test_render_by_case_layout_axes_and_records()
    print('test_herm_plots_startfree: OK')
