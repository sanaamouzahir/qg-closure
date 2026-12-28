"""test_ts.py -- light tests of the theory-check sweep package (no HERM run here; the one laptop run is a separate step).
  python -s test_ts.py            (from the package folder, PYTHONPATH = pinned/7131a955_wt20261030, HOI_BACKEND=banded)
  python -s test_ts.py RUN_DIR    (also: the record readers on the finished runs of a test run folder)"""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import ts_plan as P, ts_job as J, ts_post as Q


def test_plan():
    plan, T = J.build_plan(os.path.join(HERE, '_plan_test_unused'))
    bad = J.check_prices() + J.plan_problems(plan, T)
    assert not bad, bad
    herm = [t for t in T if t['kind'] == 'herm']
    assert len(herm) == 1792 and plan['counts']['ref'] == 64 and plan['counts']['b2'] == 64, plan['counts']
    per = {}
    for t in herm: per.setdefault((t['u0'], t['kappa0'], t['amp_factor'], t['M'], t['exit']), []).append(t)
    assert len(per) == 128 and {len(v) for v in per.values()} == {14}
    for t in herm:
        um = t['u0'] * (1 + t['amp_factor']); dtt = t['number'] * t['kappa0'] / um ** 2
        assert t['N'] == int(round(2.0 / dtt)) and t['run'] == (t['N'] >= 4)
        if t['run']: assert abs(t['dt'] * t['N'] - 2.0) < 1e-12 and abs(t['number_actual'] - t['dt'] * um ** 2 / t['kappa0']) < 1e-12
        assert t['case']['kw']['mean'] == t['u0'] and t['case']['kw']['amp'] == t['amp'] and t['case']['kw']['kappa0'] == t['kappa0']
        assert t['case']['kw']['T'] == 2.0 and t['case']['kw']['M'] == t['M'] and t['case']['kw']['case'] == 'sindecay'
    ids = [t['id'] for t in T]; assert len(set(ids)) == len(ids)
    print(f"plan PASS: {len(T)} tasks, HERM {len(herm)} (to run {plan['herm_runs_to_run']}, not run {plan['herm_not_run_N_below_4']}, "
          f"duplicate N {plan['herm_duplicates']}), 128 groups x 14")


def test_flags():
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    import ts_task as K
    on, off = K.expected_flags('on'), K.expected_flags('off')
    assert set(H.FLAGS) <= set(on) and all(on[f] for f in H.FLAGS) and on['piece_tol'] is True and on['budget'] == 19
    assert off['exit_rule'] is False and all(off[f] for f in H.FLAGS if f != 'exit_rule')
    print('flags PASS: exit on = FLAGS_LOCKED; exit off = FLAGS_LOCKED with exit_rule False; piece_tol True, budget 19')


def test_identity_reader(run_dir):
    """identity_prefix on real records: a run against itself (must PASS or report NO_EXIT_REJECT) and against a copy with one
    d_norm changed before the reject (must FAIL); contraction() on the same passes.csv"""
    import shutil, csv, tempfile
    tasks = os.path.join(run_dir, 'tasks')
    for d in sorted(os.listdir(tasks)):
        p = os.path.join(tasks, d, 'passes.csv')
        if not os.path.isfile(p): continue
        c = Q.contraction(p); print(f'contraction {d}: {json.dumps(c)}')
        r = Q.identity_prefix(os.path.join(tasks, d), os.path.join(tasks, d)); print(f'identity self {d}: {r}')
        rows = Q.read_csv(p)
        i = next((i for i, x in enumerate(rows) if x['decision'] == 'reject:exit_rule'), None)
        if i is not None:
            assert r['result'] == 'PASS', r
            tmp = tempfile.mkdtemp(); 
            for f in ('passes.csv', 'start.csv', 'steps.csv'): shutil.copy(os.path.join(tasks, d, f), tmp)
            rows[max(0, i - 1)]['d_norm'] = repr(float(rows[max(0, i - 1)]['d_norm']) * (1 + 1e-15) + 1e-300)
            with open(os.path.join(tmp, 'passes.csv'), 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            r2 = Q.identity_prefix(os.path.join(tasks, d), tmp); print(f'identity perturbed: {r2}')
            assert r2['result'] == 'FAIL'
        else: assert r['result'] == 'NO_EXIT_REJECT', r
    print('record readers PASS')


if __name__ == '__main__':
    test_plan(); test_flags()
    if len(sys.argv) > 1: test_identity_reader(sys.argv[1])
