"""v5 merge (19 Oct): v5 must not change any network input or target. The generator (rHEM3, KrylovRational below
BANDED_FROM_M) reproduces the 673d8444 records BIT FOR BIT: L and J are handed to every non-Banded back-end as the same
dense matrices as before v5 (Integrator._form), and scheme decisions never read the accounting (Counters.decision_work).
Diagnosis: the BandedOperator matvec (diagonal-by-diagonal sums) differs from the dense matvec in round-off (fn ~7e-14,
alpha ~2e-9 norm-relative), which grew until a first-step rejection flipped (F3 M512 Nt16: 8 vs 7 records)."""
import hashlib, os, numpy as np, pytest
from HighOrderIntegration.equations import Heater1D, BurgersConduction1D
from HighOrderIntegration.equations.banded_operator import is_operator
from HighOrderIntegration.integrators import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational, DenseExact
from HighOrderIntegration.integrators.linear.banded import Banded
from HighOrderIntegration.ml.training import datasets
from HighOrderIntegration.benchmark import cost as C

KEYS = ('un', 'um', 'uq', 'fn', 'fm', 'fq', 'uP', 'u1', 'alpha', 'e_sharp', 'e_bound', 'kappa', 'upp')

@pytest.mark.parametrize('be,op', [(DenseExact, False), (KrylovRational, False), (Banded, True)])
def test_storage_form_per_backend(be, op):
    eq = BurgersConduction1D(M=32, kappa0=0.1, n_exp=0.0, mean=1.3, amp=0.4); s = REGISTRY['rHEM3'](eq, backend=be); u = eq.u0()
    assert is_operator(s._L(u)) == op and is_operator(s._jac(u, 0.0)) == op and is_operator(s._eye()) == op
    if not op: assert isinstance(s._L(u), np.ndarray) and isinstance(s._jac(u, 0.0), np.ndarray)

def test_decision_work_ignores_prices(monkeypatch):
    eq = Heater1D(M=32); s = REGISTRY['SANAA5-ML'](eq); s.advance(eq.u0(), eq.T / 16, eq.T, start='ramp'); w0 = s.c.decision_work(eq.n)
    monkeypatch.setitem(C.PRICES['cost'], 'r_heat', 99.0); monkeypatch.setitem(C.PRICES['cost'], 'w_L', 7.0)
    assert s.c.decision_work(eq.n) == w0 != s.c.cost(C.PRICES['cost'], n=eq.n)

def test_generator_backend_choice():
    assert datasets.generator_backend('train', 512) is KrylovRational and datasets.generator_backend('val', 1024) is KrylovRational
    assert datasets.generator_backend('train', 2048) is Banded
    for g in datasets.RECORD_TEST_GROUPS: assert datasets.generator_backend(g, 128) is Banded          # R9: test records are v5 (banded) runs

# digests of the 673d8444 generator records (laptop, numpy 2 / OpenBLAS); machine-dependent BLAS may differ elsewhere,
# so this runs only when HOI_RECORD_DIGEST=1 (the laptop guard)
DIGESTS = {'Heater1D': (5, '16b9f568561d59694cf30789de33b337bb652d364754038d4dbcee2116bf7ade'),
           'BurgersConduction1D': (2, '4af3441f31dbe13ae32d5fcd9752919c4e1bee23d4f09cc577505379c0225ecc')}
@pytest.mark.skipif(os.environ.get('HOI_RECORD_DIGEST') != '1', reason='laptop-only bit check (set HOI_RECORD_DIGEST=1)')
@pytest.mark.parametrize('mk', [lambda: Heater1D(M=32), lambda: BurgersConduction1D(M=32, kappa0=0.1, n_exp=0.0, mean=1.3, amp=0.4)])
def test_records_bit_identical_to_673d8444(mk):
    eq = mk(); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / 8, eq.T, start='ramp')
    h = hashlib.sha256()
    for r in rec:
        for k in KEYS: h.update(np.ascontiguousarray(np.asarray(r[k], dtype=float)).tobytes())
    assert (len(rec), h.hexdigest()) == DIGESTS[type(eq).__name__]

# R19 (19 Oct night): rhem3 adds RECORD-ONLY stop fields; the scheme's arithmetic and every existing record field are unchanged
STOP_FIELDS = ('rate0', 'npass', 'nd1', 'e_prev_used', 'theta')
def test_stop_fields_are_record_only():
    eq = Heater1D(M=32); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / 8, eq.T, start='ramp')
    assert rec and all(all(k in r for k in STOP_FIELDS) for r in rec)
    assert datasets.RECORD_KEYS[:len(datasets.RECORD_KEYS_673D)] == datasets.RECORD_KEYS_673D and datasets.STOP_RECORD_KEYS == STOP_FIELDS   # appended only
    assert datasets.RECORD_KEYS == datasets.RECORD_KEYS_673D + STOP_FIELDS + datasets.STOP_BOUND_RECORD_KEYS
    for r in rec:
        assert r['npass'] >= 1 and r['theta'] == 0.1
        assert abs(r['nd1'] - np.linalg.norm(r['u1'] - r['uP'])) <= 1e-12 * max(r['nd1'], 1e-300) or r['npass'] > 1
        if r['npass'] == 1:                                                        # the stop identity of a one-pass step
            assert r['rate0'] * r['nd1'] <= r['theta'] * r['e_prev_used'] or r['nd1'] <= 1e-9 * (1 + np.linalg.norm(r['uP']))

@pytest.mark.skipif(os.environ.get('HOI_RECORD_DIGEST') != '1', reason='laptop-only bit check (set HOI_RECORD_DIGEST=1)')
def test_old_record_fields_unchanged_with_stop_fields():
    # the digest test above hashes exactly the pre-R19 fields of these records: it still matches 673d8444 (bit-identical arithmetic)
    test_records_bit_identical_to_673d8444(lambda: Heater1D(M=32))

def test_records_npz_old_fields_byte_identical_new_fields_present(tmp_path):
    """the generator's records.npz: every 673d8444 array byte-identical to a write of the old field set, plus the R19 stop fields"""
    from HighOrderIntegration.io.records import write_records
    eq = Heater1D(M=32); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / 8, eq.T, start='ramp')
    new = [{k: r[k] for k in datasets.RECORD_KEYS if k in r} for r in rec]; old = [{k: r[k] for k in datasets.RECORD_KEYS_673D if k in r} for r in rec]
    write_records(str(tmp_path / 'new'), new, {}); write_records(str(tmp_path / 'old'), old, {})
    zn, zo = np.load(tmp_path / 'new' / 'records.npz'), np.load(tmp_path / 'old' / 'records.npz')
    assert set(zn.files) == set(zo.files) | set(STOP_FIELDS) | set(datasets.STOP_BOUND_RECORD_KEYS)     # + the stop_bound fields (20 Oct)
    assert np.all(zn['stop_bound'] == 0.0)                                            # default generator = 'q'
    for k in zo.files: assert zn[k].dtype == zo[k].dtype and zn[k].tobytes() == zo[k].tobytes(), k
    assert np.all(zn['npass'] >= 1) and np.all(zn['theta'] == 0.1)
