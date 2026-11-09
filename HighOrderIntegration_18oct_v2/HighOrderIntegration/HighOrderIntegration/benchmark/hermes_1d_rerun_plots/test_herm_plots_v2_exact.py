"""test_herm_plots_v2_exact.py -- seconds-long checks of herm_plots_v2 --exact / --exact-only and herm_exact_tables on SYNTHETIC
per-case JSONs carrying stored exact equal-error searches. No simulation; everything goes to a temporary folder that is deleted.
python test_herm_plots_v2_exact.py  (or pytest)"""
import os, sys, json, math, shutil, tempfile, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import herm_plots_v2 as V
import herm_exact_tables as TB
from test_hermes_plots import synth_case

COMP_COST = 5.0          # synthetic comparator work per step


def with_searches(d):
    """attach equal_error_exact to every HERM row: comparator 0 = ladder floor, 1 = not reached, 2 = non-monotone exact pair,
    3 = exact pair with N*-1 unstable, the rest = clean exact pairs; the N* / N*-1 comparator rows are appended to the file"""
    rows = d['rows']; extra = []
    herm = [r for r in rows if r['scheme'] == 'HERMES']
    for i, r in enumerate(herm):
        r['q_map'] = 0.2 + 0.1 * i; r['start_fraction'] = 0.3 if i == 0 else 0.05
        ee = {}
        for k, m in enumerate(V.COMPARATORS):
            ee[m] = {}
            for nm, col in (('l2', 'err_T_rel_l2'), ('linf', 'err_T_rel_linf')):
                eh = r[col]
                if k == 0: ee[m][nm] = dict(status='meets_at_ladder_floor', N_star=4, N_star_minus_1=None, e_hermes=eh, err_N_star=eh / 2,
                                            err_N_star_minus_1=None, flags=['N = 4 (the ladder floor NMIN = 4) already meets the error'])
                elif k == 1: ee[m][nm] = dict(status='not_reached', N_star=None, N_star_minus_1=None, e_hermes=eh,
                                              flags=['comparator ladder stop: cap'])
                else:
                    N = 1000 + 100 * i + 10 * k + (0 if nm == 'l2' else 5)
                    eN, eM = 0.99 * eh, (None if k == 3 else 1.01 * eh)
                    ee[m][nm] = dict(status='exact', N_star=N, N_star_minus_1=N - 1, e_hermes=eh, err_N_star=eN, err_N_star_minus_1=eM,
                                     flags=['nonmonotone: N*-2 = %d meets the error' % (N - 2)] if k == 2 else [])
                    for NN, e in ((N, eN), (N - 1, eM)):
                        rr = dict(next(x for x in rows if x['scheme'] == m))
                        rr.update(Nt=NN, dt=d['case']['T'] / NN, cost_feq=COMP_COST * NN, cost_components_feq={'main': COMP_COST * NN},
                                  stable=e is not None, status='ok' if e is not None else 'unstable')
                        other = 'err_T_rel_linf' if nm == 'l2' else 'err_T_rel_l2'
                        rr[col] = e; rr[other] = (3 * e if nm == 'l2' else e / 3) if e is not None else None
                        extra.append(rr)
        r['equal_error_exact'] = ee
    rows += extra
    return d


def write_cases(jd, stem='burgers_steep_shock_synthetic', Ms=(256, 512)):
    os.makedirs(jd, exist_ok=True)
    for M in Ms:
        with open(os.path.join(jd, f'{stem}__M{M}.json'), 'w') as fh: json.dump(with_searches(synth_case(stem, M)), fh)


def test_exact_pair_logic(tmp=None):
    tmp = tmp or tempfile.mkdtemp(prefix='herm_exact_test_')
    try:
        jd = os.path.join(tmp, 'json'); write_cases(jd)
        case = V.load([jd])[0]
        r = V.herm_runs(case, 'l2')[1]
        c = V.COMPARATORS
        assert V.exact_pair(case, r, c[0], 'l2')['kind'] == 'floor'
        assert V.exact_pair(case, r, c[1], 'l2')['kind'] == 'not_reached'
        p = V.exact_pair(case, r, c[2], 'l2'); assert p['kind'] == 'exact' and p['nonmono']
        p = V.exact_pair(case, r, c[3], 'l2'); assert p['kind'] == 'exact' and p['nm1_unstable']
        for nm in ('l2', 'linf'):
            p = V.exact_pair(case, r, c[5], nm)
            assert p['kind'] == 'exact' and not p['nonmono'] and not p['nm1_unstable']
            assert abs(p['cost'] - COMP_COST * p['N']) < 1e-9 and abs(p['ratio'] - V.cost(r) / (COMP_COST * p['N'])) < 1e-12
        # a broken pair is refused, never patched: N*-1 meets the error, or the stored HERM error is not this run's
        bad = dict(r, equal_error_exact=json.loads(json.dumps(r['equal_error_exact'])))
        bad['equal_error_exact'][c[5]]['l2']['err_N_star_minus_1'] = 0.5 * V.err(r, 'l2')
        assert V.exact_pair(case, bad, c[5], 'l2')['kind'] == 'inconsistent'
        bad['equal_error_exact'][c[6]]['l2']['e_hermes'] = 2 * V.err(r, 'l2')
        assert V.exact_pair(case, bad, c[6], 'l2')['kind'] == 'inconsistent'
        bad['equal_error_exact'][c[7]]['l2']['N_star'] = 999999
        assert V.exact_pair(case, bad, c[7], 'l2')['kind'] in ('no_row', 'inconsistent')
        del bad['equal_error_exact'][c[4]]
        assert V.exact_pair(case, bad, c[4], 'l2')['kind'] == 'no_search'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_exact_render_and_tables(tmp=None):
    tmp = tmp or tempfile.mkdtemp(prefix='herm_exact_test_')
    calls = []
    real = V.cost_at
    V.cost_at = lambda *a, **k: calls.append(a) or real(*a, **k)       # the exact modes must never interpolate
    try:
        jd = os.path.join(tmp, 'json'); write_cases(jd)
        stem = 'burgers_steep_shock_synthetic'
        out = os.path.join(tmp, 'exact_only')
        rc, o = V.run([jd], out, regimes=[stem, stem], flat=True, exact_only=True, echo=lambda s: None)
        assert rc == 0, o.bad
        assert not calls, 'exact-only mode called the interpolation'
        assert o.n['exact_work_at_equal_error_vs_dt'] == 2 and o.n['exact_ratio_at_equal_error_vs_dt_full'] == 2
        assert o.n['exact_ratio_at_equal_error_vs_M'] == 1 and o.n['exact_ratio_at_equal_error_vs_q'] == 1
        assert o.n['composites'] == 1 and o.n['cost_vs_M_at_equal_error_vs_comparators'] == 0 and o.n['order_of_accuracy_base_only'] == 0
        files = os.listdir(out)
        assert all(n.endswith('.png') or n in ('captions.txt', 'manifest_herm_plots_v2.csv') for n in files)
        cap = open(os.path.join(out, 'captions.txt'), encoding='utf-8').read()
        assert 'exact equal-error pair (N* meets, N*-1 misses)' in cap and not V.FORBIDDEN.search(cap)
        assert 'interpolat' not in cap.replace('Nothing is interpolated', '').replace('never interpolated', '')
        # --exact = the full set, interpolated matched-error kinds replaced
        calls.clear()
        out2 = os.path.join(tmp, 'exact')
        assert V.main(['--json', jd, '--out', out2, '--flat', '--exact', '--regimes', f'{stem},{stem}']) == 0
        assert not calls, 'exact mode called the interpolation'
        names = os.listdir(out2)
        assert any(n.startswith('temporal_convergence_HERM__') for n in names)
        assert not any(n.startswith('work_at_matched_error_vs_resolution') for n in names)
        assert 'composite__matched_error_cost_vs_resolution_1x2.png' not in names
        assert 'composite__exact_matched_error_ratio_vs_resolution_1x2.png' in names
        assert 'work_ratio_at_exact_matched_error_vs_q__all_cases_all_runs.png' in names
        # the old interpolated mode is still there
        out3 = os.path.join(tmp, 'interp')
        rc3, o3 = V.run([jd], out3, regimes=[stem, stem], eps_levels=(1e-3,), flat=True, echo=lambda s: None)
        assert rc3 == 0 and o3.n['cost_vs_M_at_equal_error_vs_comparators'] >= 1 and o3.n['exact_work_at_equal_error_vs_dt'] == 0
        # tables
        tout = os.path.join(tmp, 'tables')
        assert TB.main(['--json', jd, '--out', tout]) == 0
        rows = list(csv.DictReader(open(os.path.join(tout, 'herm_runs_exact.csv'), encoding='utf-8')))
        assert len(rows) == 10                                            # 2 files x 5 HERM runs, every run
        c = V.COMPARATORS
        r0 = rows[0]
        assert r0[f'{c[0]}_L2_pair'].startswith('no pair') and r0[f'{c[1]}_max_pair'].startswith('no pair')
        assert r0[f'{c[5]}_L2_pair'] == 'exact' and float(r0[f'{c[5]}_L2_work_feq']) == COMP_COST * int(r0[f'{c[5]}_L2_Nstar'])
        assert abs(float(r0[f'{c[5]}_L2_ratio']) - float(r0['herm_work_feq']) / float(r0[f'{c[5]}_L2_work_feq'])) < 1e-12
        assert 'non-monotone' in r0[f'{c[2]}_L2_flags'] and 'unstable' in r0[f'{c[3]}_max_flags']
        md = open(os.path.join(tout, 'ALL_TABLES.md'), encoding='utf-8').read()
        assert md.count('\n## ') == 2 and 'no pair: floor' in md and 'no pair: not reached' in md
    finally:
        V.cost_at = real
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    test_exact_pair_logic(); test_exact_render_and_tables(); print('test_herm_plots_v2_exact: OK')
