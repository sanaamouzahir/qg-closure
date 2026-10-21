"""INDEPENDENT tests of three Sanaa rulings (fullT z2c, 21 Oct), written against the evaluate.py / refcache.py interfaces
named by the implementing agents, not against their own tests. Tiny synthetic settings; Radau is monkeypatched (a recorder
returning a fake dense-output solution), so no real reference is ever solved.

1. M = 256 with --allow-resolution-check-256 (T1 / T5): the reference is built in-job through refcache.build_ref_m256, i.e. the
   SAME compute path as the old M = 256 comparator rows (Radau rtol 1e-12 / atol 1e-13 + floor solve 1e-10 / 1e-11), written to
   the cache; a second use reads the cache (no solve). M >= 512: building is refused (no_ref) even with the builder present.
2. val group: every arm row carries err_vs_base = ||u_arm(T) - u_base(T)|| / ||u_base(T)|| against the base arm's final state at
   the same (setting, M, Nt); base row 0; no Radau / reference is ever touched.
3. a ladder whose every rung is no_ref stops at the comparator N_t cap (never runs away to 2^15)."""
import os, numpy as np, pytest
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
from HighOrderIntegration.benchmark import refcache as RC, protocols as PR
from HighOrderIntegration.equations.base import Equation
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.io.naming import run_label
from HighOrderIntegration import paths

TINY = ('F3', dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0))

class FakeSol:
    """picklable stand-in for scipy's OdeSolution (dense output): sol(t) -> a fixed vector; the Radau stats refcache.compute reads"""
    def __init__(self, y):
        self.y_T = np.asarray(y, float); self.t = np.array([0.0, 1.0]); self.nfev = 1; self.njev = 1; self.nlu = 1; self.wall_s = 0.0
    def sol(self, t): return self.y_T.copy()

@pytest.fixture
def radau_spy(monkeypatch):
    """refcache.radau replaced by a recorder of (M, rtol, atol); the fake solution is u0 scaled by (1 + rtol)"""
    calls = []
    def fake(eq, rtol=RC.REF_RTOL, atol=RC.ATOL):
        calls.append((int(getattr(eq, 'M', eq.n)), float(rtol), float(atol)))
        return FakeSol(np.asarray(eq.u0(), float) * (1.0 + rtol)), 'fake Radau (test)'
    monkeypatch.setattr(RC, 'radau', fake)
    return calls

@pytest.fixture
def builds_blocked(monkeypatch, tmp_path):
    """the fullT CLI state: REF_BUILD off, HOI_REF_NOBUILD = 1, empty refcache folder"""
    monkeypatch.setattr(E, 'REF_BUILD', False); monkeypatch.setenv('HOI_REF_NOBUILD', '1')
    monkeypatch.setenv('HOI_REF_DIR', str(tmp_path / 'refcache')); monkeypatch.delenv('HOI_REF_INLINE', raising=False)
    monkeypatch.setattr(E, 'PRICES_REQUIRED', False)
    return tmp_path

def _eq_at(group, M):
    f, kw, _ = E.group_settings(group, M)[0]; return f, kw, splits.make_equation(f, kw)

def _builder_spy(monkeypatch):
    calls = []; orig = RC.build_ref_m256
    def spy(eq, *a, **k): calls.append(int(getattr(eq, 'M', eq.n))); return orig(eq, *a, **k)
    monkeypatch.setattr(RC, 'build_ref_m256', spy)
    return calls

# ------------------------------------------------------------------------------------------------------------------- ruling 1
def test_cli_sets_build256_env_only_for_T1_T5_at_256(monkeypatch, builds_blocked):
    seen = []
    monkeypatch.setattr(E, 'ladder', lambda *a, **k: seen.append(os.environ.get(E.REF256_ENV)))
    E.main(['ladder', 'x.csv', '--M', '256', '--group', 'T1', '--allow-resolution-check-256'])
    E.main(['ladder', 'x.csv', '--M', '256', '--group', 'T5', '--allow-resolution-check-256'])
    E.main(['ladder', 'x.csv', '--M', '512', '--group', 'T1hiM', '--allow-resolution-check-256'])
    E.main(['ladder', 'x.csv', '--M', '512', '--group', 'T1hiM'])
    assert seen == ['1', '1', '0', '0'], seen

def test_m256_reference_built_in_job_with_old_tolerances_then_cached(monkeypatch, builds_blocked, radau_spy):
    monkeypatch.setenv(E.REF256_ENV, '1'); bcalls = _builder_spy(monkeypatch)
    f, kw, eq = _eq_at('T1', 256); assert eq.n == 256
    p = RC.cache_path(eq); assert not os.path.exists(p)
    st = E._ref_guard(eq)
    assert st == 'built256' and bcalls == [256]
    # the old M = 256 comparator rows' reference: refcache.compute = Radau at REF_RTOL / ATOL plus the floor solve
    assert radau_spy == [(256, 1e-12, 1e-13), (256, RC.FLOOR_RTOL, RC.FLOOR_ATOL)] and (RC.FLOOR_RTOL, RC.FLOOR_ATOL) == (1e-10, 1e-11)
    assert os.path.isfile(p)
    yref = PR.error_ref(eq, eq.T); assert np.allclose(yref, np.asarray(eq.u0(), float) * (1 + 1e-12), rtol=0, atol=1e-15)
    # second use (a fresh equation object, as the next rung / worker): read from the cache, nothing solved, nothing rebuilt
    n_radau = len(radau_spy); eq2 = splits.make_equation(f, kw)
    assert E._ref_guard(eq2) == 'refcache' and len(radau_spy) == n_radau
    assert np.array_equal(PR.error_ref(eq2, eq2.T), yref)

def test_m256_timed_run_row_reads_built_reference(monkeypatch, builds_blocked, radau_spy):
    monkeypatch.setenv(E.REF256_ENV, '1'); monkeypatch.setattr(E, 'WALL_REPEATS', 1); monkeypatch.setattr(E, 'WALL_WARMUP', 0)
    _, _, eq = _eq_at('T1', 256)
    r = E.timed_run(eq, 'rHEM3-base', {}, 'ladder', 8, arm='base')
    assert r['ref_source'] == 'built256' and r['ref_status'] == 'ok' and r['err'] is not None and np.isfinite(r['err']), r
    assert len(radau_spy) == 2
    _, _, eq2 = _eq_at('T1', 256)
    r2 = E.timed_run(eq2, 'rHEM3-base', {}, 'ladder', 8, arm='base')
    assert r2['ref_source'] == 'refcache' and r2['err'] == r['err'] and len(radau_spy) == 2

def test_m512_build_refused_even_with_builder_and_env(monkeypatch, builds_blocked, radau_spy):
    monkeypatch.setenv(E.REF256_ENV, '1'); bcalls = _builder_spy(monkeypatch)       # env on: still refused at M >= 512
    _, _, eq = _eq_at('T1hiM', 512); assert eq.n == 512
    assert E._ref_guard(eq) == 'missing'
    with pytest.raises(E.NoReference): PR.error_ref(eq, eq.T)
    with pytest.raises(Exception): E.ensure_ref256(eq)
    assert bcalls == [] and radau_spy == [] and not os.path.exists(RC.cache_path(eq))
    with pytest.raises(ValueError): RC.build_ref_m256(eq)                       # the builder itself refuses M != 256

def test_m256_build_refused_without_env(monkeypatch, builds_blocked, radau_spy):
    monkeypatch.setenv(E.REF256_ENV, '0'); bcalls = _builder_spy(monkeypatch)
    _, _, eq = _eq_at('T1', 256)
    assert E._ref_guard(eq) == 'missing' and bcalls == [] and radau_spy == []

# ------------------------------------------------------------------------------------------------------------------- ruling 2
def _plain_uT(eq, scheme, Nt):
    s = REGISTRY[scheme](eq, backend=PR.BACKEND); return s.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START)

def test_val_err_vs_base_no_radau(monkeypatch, builds_blocked):
    def boom(*a, **k): raise AssertionError('a reference was requested in the val group')
    for mod, name in ((RC, 'radau'), (RC, 'compute'), (RC, 'build_ref_m256'), (RC, 'install'), (Equation, 'reference'), (PR, 'error_ref')):
        monkeypatch.setattr(mod, name, boom)
    monkeypatch.setattr(E, 'WALL_REPEATS', 1); monkeypatch.setattr(E, 'WALL_WARMUP', 0)
    lad = (8, 16)
    monkeypatch.setattr(E, 'group_settings', lambda g, M, fam=None, mode='ladder': [(TINY[0], TINY[1], lad)])
    out = str(builds_blocked / 'val' / 'csv' / 'rows.csv')
    rows = E.ladder(out, 'base=rHEM3-base;alt=ARK3', 32, verbose=False, group='val')
    by = {(r['arm'], r['Nt']): r for r in rows}
    assert set(by) == {(a, n) for a in ('base', 'alt') for n in lad}, sorted(by)
    eq = splits.make_equation(*TINY)
    for Nt in lad:
        assert by[('base', Nt)]['err_vs_base'] == 0.0
        ub = _plain_uT(eq, 'rHEM3-base', Nt); ua = _plain_uT(eq, 'ARK3', Nt)
        want = np.linalg.norm(ua - ub) / np.linalg.norm(ub)
        got = by[('alt', Nt)]['err_vs_base']
        assert want > 0 and np.isclose(got, want, rtol=1e-9, atol=0), (Nt, got, want)
        assert by[('alt', Nt)]['err'] is None and by[('alt', Nt)]['ref_status'] == 'vs_base'
    # pairing is per Nt: the Nt = 8 value is not the Nt = 16 one
    assert by[('alt', 8)]['err_vs_base'] != by[('alt', 16)]['err_vs_base']

# ------------------------------------------------------------------------------------------------------------------- ruling 3
def test_noref_ladder_stops_at_comparator_cap(monkeypatch, builds_blocked, capsys):
    ran = []
    def stub(eq, scheme, opts, mode, it, arm=None, **k):
        ran.append(it)
        return dict(label=run_label(eq, Nt=it), M=eq.n, Nt=it, dt=eq.T / it, err=None, stable=True, rejected_regime=False,
                    ref_status='no_ref', status='no_ref', ref_source='missing')
    monkeypatch.setattr(E, 'timed_run', stub)
    CAP = 64
    monkeypatch.setattr(E, 'noref_nt_cap', lambda *a, **k: (CAP, 'test'))
    monkeypatch.setattr(E, 'group_settings', lambda g, M, fam=None, mode='ladder': [(TINY[0], TINY[1], splits.CAMPAIGN_LADDER)])
    out = str(builds_blocked / 't' / 'csv' / 'rows.csv')
    E.ladder(out, 'base=rHEM3-base', 32, verbose=True, group='T1hiM')
    assert ran and max(ran) <= CAP and CAP in ran, ran
    assert max(ran) < 2 ** 15
    assert 'NOREF CAP:' in capsys.readouterr().out
    ran.clear(); E.ladder(out, 'base=rHEM3-base', 32, verbose=False, group='T1hiM')    # resume: nothing past the cap either
    assert all(n <= CAP for n in ran), ran

def test_noref_nt_cap_from_comparator_rows(monkeypatch, tmp_path):
    """default policy: rHEM3 row max Nt, else comparator max (SSPRK3 excluded), else the finite ladder max; always < 2^15"""
    from HighOrderIntegration.io.records import write_row
    monkeypatch.delenv(E.NOREF_CAP_ENV, raising=False)
    d = tmp_path / 'rows'; monkeypatch.setattr(paths, 'rows_dir', lambda group, root=None: str(d))
    eq = splits.make_equation(*TINY); CL = splits.CAMPAIGN_LADDER
    def put(e, Nt, sch):
        lab = run_label(e, Nt=Nt); write_row(str(d / f'{lab}__{sch}.csv'), dict(label=lab, M=e.n, Nt=Nt, scheme=sch, err=0.1))
    cap0, _ = E.noref_nt_cap('T1hiM', eq, CL)                                    # no comparator rows: finite fallback
    assert cap0 <= E.NOREF_NT_HARD_MAX < 2 ** 15 and cap0 == max(splits.LADDER_ALL)
    for Nt in (4, 8, 16, 128): put(eq, Nt, 'ARK3')
    put(eq, 2 ** 15, 'SSPRK3')                                                   # explicit scheme: excluded
    put(splits.make_equation(TINY[0], dict(TINY[1], M=64)), 4096, 'ARK3')       # other M: ignored
    assert E.noref_nt_cap('T1hiM', eq, CL)[0] == 128
    put(eq, 32, 'rHEM3'); put(eq, 64, 'rHEM3')                                   # the rHEM3 comparator row wins (default policy)
    assert E.noref_nt_cap('T1hiM', eq, CL)[0] == 64
    for Nt in (2 ** 15,): put(eq, Nt, 'rHEM3')
    assert E.noref_nt_cap('T1hiM', eq, CL)[0] == E.NOREF_NT_HARD_MAX            # clipped by the hard guard

def test_noref_ladder_real_cap_no_rows(monkeypatch, builds_blocked):
    """end to end with the real noref_nt_cap and an empty comparator dir: the campaign ladder stops at the finite fallback"""
    ran = []
    def stub(eq, scheme, opts, mode, it, arm=None, **k):
        ran.append(it)
        return dict(label=run_label(eq, Nt=it), M=eq.n, Nt=it, dt=eq.T / it, err=None, stable=True, rejected_regime=False,
                    ref_status='no_ref', status='no_ref', ref_source='missing')
    monkeypatch.setattr(E, 'timed_run', stub); monkeypatch.delenv(E.NOREF_CAP_ENV, raising=False)
    monkeypatch.setattr(paths, 'rows_dir', lambda group, root=None: str(builds_blocked / 'empty_rows'))
    monkeypatch.setattr(E, 'group_settings', lambda g, M, fam=None, mode='ladder': [(TINY[0], TINY[1], splits.CAMPAIGN_LADDER)])
    E.ladder(str(builds_blocked / 'r' / 'csv' / 'rows.csv'), 'base=rHEM3-base', 32, verbose=False, group='T5hiM')
    assert ran and max(ran) <= max(splits.LADDER_ALL), ran
