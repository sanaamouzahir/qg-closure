"""v3 comparator driver (ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/comparators.py): plan, M guard, resume skip, failure
isolation. Tiny synthetic group monkeypatched into splits.test_settings; no simulation runs (fake runner / fake tasks)."""
import os, sys, csv, json
import pytest
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import comparators as C
from HighOrderIntegration.benchmark import group as G
from HighOrderIntegration.benchmark import nnpred_nnest_runs as D

SCHEMES = ['ARK3', 'EXPRB43']

@pytest.fixture
def tiny(monkeypatch, tmp_path):
    real = splits.test_settings
    def fake():
        T = real()
        T['Ttiny'] = [('F1', dict(M=16, kappa0=1.1), splits.CAMPAIGN_LADDER), ('F5', dict(M=32), splits.CAMPAIGN_LADDER)]
        T['Tlow'] = [('F1', dict(M=16), splits.CAMPAIGN_LADDER)]
        return T
    monkeypatch.setattr(splits, 'test_settings', fake)
    monkeypatch.setattr(G, 'DENSE_CAP_MAX_M', 16)          # makes the EXPRB43 x F5 exclusion bite at tiny M
    from HighOrderIntegration import paths
    monkeypatch.setattr(paths, 'RESULTS', str(tmp_path / 'res'))
    monkeypatch.setenv('HOI_GIT_HASH', 'deadbeef')
    return tmp_path

def test_plan_and_exclusion(tiny):
    items, excl = C.plan(['Ttiny'], SCHEMES, [16, 32], mmin=1)
    assert [(d['index'], d['scheme']) for d in items] == [(0, 'ARK3'), (0, 'EXPRB43'), (1, 'ARK3')]
    assert [(d['index'], d['scheme']) for d in excl] == [(1, 'EXPRB43')]
    assert all(not d['done'] for d in items)
    items2, _ = C.plan(['Ttiny'], SCHEMES, [32], mmin=1)           # M filter
    assert {d['M'] for d in items2} == {32}

def test_M_guard(tiny):
    with pytest.raises(SystemExit): C.check_M([256, 512])
    assert C.check_M(['512', 1024]) == [512, 1024]
    with pytest.raises(SystemExit): C.plan(['Tlow'], SCHEMES, [512])        # a group with M < 512 settings is refused
    with pytest.raises(SystemExit): C.plan(['Ttiny'], SCHEMES, [16])        # default mmin = 512
    with pytest.raises(SystemExit): C.main(['plan', '--groups', 'Ttiny', '--M', '256'])

def test_resume_skip_and_failure_isolation(tiny):
    items, excl = C.plan(['Ttiny'], SCHEMES, [16, 32], mmin=1)
    dp = items[0]['done_path']; os.makedirs(os.path.dirname(dp), exist_ok=True)
    with open(dp, 'w') as fh: json.dump({'scheme': 'ARK3'}, fh)               # pair (0, ARK3) finished earlier
    seen = []
    def runner(tasks, pool, logdir):                                           # fake: refs ok; pair (0, EXPRB43) fails
        seen.append([t.name for t in tasks])
        return [(t, 1 if getattr(t, 'key', None) == ('Ttiny', 0, 'EXPRB43') else 0, 0.0, 'x.log') for t in tasks]
    out = str(tiny / 'out')
    rc = C.run(['Ttiny'], SCHEMES, [16, 32], 2, out, mmin=1, runner=runner)
    assert rc == 1
    pairs_run = seen[1]
    assert not any(n.endswith('__ARK3') and '__0__' in n for n in pairs_run)  # skipped (done marker)
    assert len(pairs_run) == 2
    rows = list(csv.DictReader(open(os.path.join(out, 'csv', 'comparators_summary.csv'))))
    by = {(r['M'], r['scheme']): r for r in rows}
    assert by[('16', 'ARK3')]['skipped'] == '1'
    assert by[('16', 'EXPRB43')]['failed'] == '1'
    assert by[('32', 'ARK3')]['done'] == '1'
    assert by[('32', 'EXPRB43')]['excluded'] == '1'
    f = list(csv.DictReader(open(os.path.join(out, 'csv', 'comparators_failures.csv'))))
    assert len(f) == 1 and f[0]['stage'] == 'pair'

def test_pool_failure_does_not_stop_others(tmp_path):
    py = sys.executable
    tasks = [D.Task('ok1', [py, '-c', 'pass']), D.Task('bad', [py, '-c', 'import sys; sys.exit(2)']), D.Task('ok2', [py, '-c', 'pass'])]
    res = D.run_pool(tasks, 2, str(tmp_path))
    assert sorted((t.name, rc) for t, rc, _, _ in res) == [('bad', 2), ('ok1', 0), ('ok2', 0)]
