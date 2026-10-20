"""tests of the 19 Oct benchmarker patches: one dt_max reader (M1), limit kept on a fully resumed pair (L2), no wall in tables
or figures until v5 (R6), forced rerun by HOI_RERUN_MMIN (R6), and the on-disk reference cache (refcache.py)."""
import os, tempfile, numpy as np, pytest
from HighOrderIntegration import paths
from HighOrderIntegration.equations import Heater1D
from HighOrderIntegration.benchmark import cost, compare, figures, group, refcache, protocols
from HighOrderIntegration.io.naming import physics_label
from HighOrderIntegration.io.records import read_rows

@pytest.fixture
def results(monkeypatch):
    monkeypatch.setattr(paths, 'RESULTS', tempfile.mkdtemp())
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): monkeypatch.setenv(v, '1')     # the comparator-lane row checklist
    monkeypatch.setattr(group, 'REPEATS', 1); monkeypatch.setattr(group, 'WARMUP', 0)
    return paths.RESULTS

def test_limit_path_is_the_file_save_limit_writes(results):
    p = Heater1D(M=32)
    out = protocols.save_limit(dict(scheme='ARK3', dt_max=0.01, capped=False), p, 'ARK3', 'g')
    assert os.path.normpath(out) == os.path.normpath(cost.limit_path('g', physics_label(p), 32, 'ARK3'))

def _pair(monkeypatch, ladder=(32, 64)):
    monkeypatch.setattr(group, 'campaign_ladder', lambda: list(ladder))
    calls = []; real = group.stability_limit
    monkeypatch.setattr(group, 'stability_limit', lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls

def test_compare_prints_bisected_dt_max_and_rung_no_wall(results, monkeypatch):
    _pair(monkeypatch)
    group.run_pair('g', ('F1', dict(M=32), None), 'ARK3', verbose=False)
    p = Heater1D(M=32); fn = cost.limit_path('g', physics_label(p), 32, 'ARK3')
    rows = read_rows(paths.rows_dir('g'))
    v, capped = cost.dt_max('g', rows, 'ARK3'); assert v is not None and os.path.exists(fn)
    t = compare.table('g', 'ARK3', 'ARK3')
    assert '| wall |' not in t and '| dt_max | dt_stable_rung |' in t and f'{v:.2e}' in t
    os.remove(fn)
    assert cost.dt_max('g', rows, 'ARK3', missing='none') == (None, False)
    with pytest.raises(FileNotFoundError): cost.dt_max('g', rows, 'ARK3')

def test_figures_refuse_wall_until_v5():
    assert cost.WALL_REPORTED is False
    with pytest.raises(ValueError): figures.fig_M('none', 'wall')
    with pytest.raises(ValueError): figures.fig_E('none', 'wall')

def test_resumed_pair_keeps_limit_and_rerun_overwrites(results, monkeypatch):
    calls = _pair(monkeypatch)
    group.run_pair('g', ('F1', dict(M=32), None), 'ARK3', verbose=False); assert len(calls) == 1
    group.run_pair('g', ('F1', dict(M=32), None), 'ARK3', verbose=False); assert len(calls) == 1      # all rungs kept + limit present
    path = group._row_path(Heater1D(M=32).label(Nt=32), 'ARK3', 'g'); t0 = os.path.getmtime(path)
    with open(path) as fh: before = fh.read()
    monkeypatch.setenv('HOI_RERUN_MMIN', '64')
    group.run_pair('g', ('F1', dict(M=32), None), 'ARK3', verbose=False); assert len(calls) == 1      # M 32 < 64: kept
    monkeypatch.setenv('HOI_RERUN_MMIN', '32')
    os.utime(path, (t0 - 100, t0 - 100))                                   # mark the file old: a rerun must rewrite it
    group.run_pair('g', ('F1', dict(M=32), None), 'ARK3', verbose=False); assert len(calls) == 2      # rerun + new bisection
    assert os.path.getmtime(path) > t0 - 100
    with open(path) as fh: after = fh.read()
    head = lambda s: s.splitlines()[0].split(',')
    a = dict(zip(head(before), before.splitlines()[1].split(','))); b = dict(zip(head(after), after.splitlines()[1].split(',')))
    assert a['err'] == b['err'] and a['cost'] == b['cost'] and a['cost1d'] == b['cost1d']           # counts identical on rerun

def test_refcache_roundtrip_identical_and_refuses_other_setting(results, monkeypatch):
    a = Heater1D(M=32); p, how = refcache.build(a); assert os.path.exists(p) and how.startswith('built')
    assert refcache.build(Heater1D(M=32))[1] == 'present'
    b = Heater1D(M=32); assert refcache.install(b); c = Heater1D(M=32); refcache.prepare(c, mmin=10 ** 9)      # c: the same banded Radau, computed here
    for t in (0.0, 0.4 * c.T, c.T): assert np.array_equal(b.ref_at(t), c.ref_at(t))
    assert protocols.stiffness_number(b) == protocols.stiffness_number(c)
    r1, r2 = protocols.run_one(b, 'ARK3', 32), protocols.run_one(c, 'ARK3', 32); assert r1['err'] == r2['err'] and r1['cost'] == r2['cost']
    other = Heater1D(M=32, S=150.0); monkeypatch.setattr(refcache, 'cache_path', lambda eq, rtol=1e-12: p)
    with pytest.raises(RuntimeError): refcache.install(other)
