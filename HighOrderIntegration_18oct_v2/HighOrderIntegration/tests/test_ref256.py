"""refcache.build_ref_m256 (v3 fullT M = 256 resolution check): refuses M != 256, builds through refcache.compute (Radau
stubbed here), caches atomically at cache_path, a second call reads the cache without solving, and the normal no-build readers
(refcache.install, evaluate._ref_guard under HOI_REF_NOBUILD=1) find it. Run from T: python -m pytest tests/test_ref256.py -q"""
import os, types
import numpy as np
import pytest
from HighOrderIntegration.benchmark import refcache as RC
from HighOrderIntegration.ml.training import splits

KW = dict(case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0)


class _Sol:
    def __init__(self, n, v): self.n, self.v = n, v
    def __call__(self, t): return np.full(self.n, self.v)


def _eq(M): return splits.make_equation('F3', dict(KW, M=M))


@pytest.fixture
def stub(monkeypatch, tmp_path):
    monkeypatch.setenv('HOI_REF_DIR', str(tmp_path / 'refs'))
    calls = []
    def radau(eq, rtol=RC.REF_RTOL, atol=RC.ATOL):
        calls.append((rtol, atol))
        sol = types.SimpleNamespace(sol=_Sol(eq.n, 1.0 + rtol), nfev=1, njev=1, nlu=1,
                                    t=np.array([0.0, eq.T]), wall_s=0.0)
        return sol, 'stub'
    monkeypatch.setattr(RC, 'radau', radau)
    return calls


def test_refuses_M_not_256(stub):
    for M in (128, 512):
        with pytest.raises(ValueError): RC.build_ref_m256(_eq(M))
    with pytest.raises(ValueError): RC.build_ref_m256(_eq(256), T=_eq(256).T * 2)
    assert stub == []


def test_builds_caches_and_rereads(stub, monkeypatch):
    eq = _eq(256); sol, m = RC.build_ref_m256(eq)
    assert stub == [(RC.REF_RTOL, RC.ATOL), (RC.FLOOR_RTOL, RC.FLOOR_ATOL)]      # the compute() pair, same tolerances
    p = RC.cache_path(eq); assert m['path'] == p and os.path.exists(p)
    assert not [f for f in os.listdir(os.path.dirname(p)) if '.tmp' in f]       # atomic write, no leftover tmp
    assert np.allclose(sol.sol(eq.T), 1.0 + RC.REF_RTOL) and m['rtol'] == RC.REF_RTOL and m['atol'] == RC.ATOL
    n = len(stub); sol2, m2 = RC.build_ref_m256(_eq(256)); assert len(stub) == n     # second call: cache read, no solve
    assert m2['hash'] == m['hash']
    # the normal readers, no build allowed
    assert RC.install(_eq(256))['path'] == p


def test_evaluate_nobuild_reader_finds_it(stub, monkeypatch):
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E   # lazy: evaluate.py is co-edited
    RC.build_ref_m256(_eq(256)); n = len(stub)
    monkeypatch.setattr(E, 'REF_BUILD', False); monkeypatch.setenv('HOI_REF_NOBUILD', '1')
    e3 = _eq(256); assert E._ref_guard(e3) == 'refcache'
    assert np.allclose(e3.reference().sol(e3.T), 1.0 + RC.REF_RTOL) and len(stub) == n
