"""integrators/tools/ledger3d.py: same semantics as the 1-D ledger (HighOrderIntegration benchmark/ledger.py), checked
against it when the 1-D package is present; price side; informational keys never priced.  Laptop, pure python.

    python -B -I integrators/tests/test_ledger3d.py
"""
import csv
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SIROOT = os.path.dirname(os.path.dirname(HERE))
if SIROOT not in sys.path:
    sys.path.insert(0, SIROOT)
from integrators.tools import ledger3d as LG  # noqa: E402


def _script(L, mod):
    """one charging script, run through a ledger module's API"""
    with mod.activate(L):
        mod.charge('f')
        with mod.component('pass'):
            mod.charge('jv', 2)
            with mod.atomic('solve_r'):
                mod.charge('L_apply', 5)                  # suppressed (inside an atomic call)
            with mod.suppress():
                mod.charge('f')
            mod.charge('axpy[n=10]', 3)
        mod.charge('f')
    return L.counts


def test_semantics():
    L = LG.Ledger()
    c = _script(L, LG)
    assert c == {('main', 'f'): 2, ('pass', 'jv'): 2, ('pass', 'solve_r'): 1, ('pass', 'axpy[n=10]'): 3}, c
    for bad in (-1, 1.5, True):
        try:
            L.charge('f', bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    with L.atomic('solve_c'):
        L.info('vcycle_c', 7)                             # informational counts pass through an atomic call
    assert L.counts[('main', 'vcycle_c')] == 7
    print("ledger semantics ok")


def test_same_as_1d():
    r = os.environ.get("HOI_ROOT", r"C:\Users\mouza\Downloads\qg-closure\HighOrderIntegration_18oct_v2\HighOrderIntegration")
    if not os.path.isdir(os.path.join(r, "HighOrderIntegration", "benchmark")):
        print("SKIP test_same_as_1d (no HOI_ROOT)")
        return
    sys.path.insert(0, r)
    from HighOrderIntegration.benchmark import ledger as L1
    a = _script(LG.Ledger(), LG)
    b = _script(L1.Ledger(), L1)
    assert a == b, (a, b)
    print("same counts as the 1-D ledger:", sorted(a.items()))


def test_sticky_component():
    """inside a sticky component every nested component keeps its name (all the block's work is charged to it);
    outside, the innermost component wins as before"""
    L = LG.Ledger()
    with L.component('pass'):
        with L.component('einv'):
            L.charge('solve_r')
    with L.component('refresh', sticky=True):
        L.charge('L_form[3d]')
        with L.component('einv'):
            L.charge('solve_r', 2)
            with L.component('pass'):
                L.charge('f')
    L.charge('f')
    t = L.totals_by_comp()
    assert t['einv'] == {'solve_r': 1} and t['refresh'] == {'L_form[3d]': 1, 'solve_r': 2, 'f': 1}, t
    assert t['main'] == {'f': 1} and 'pass' not in t, t
    print('sticky component ok:', t)


def test_price_run():
    L = LG.Ledger()
    L.charge('f', 10)
    with L.component('einv'):
        L.charge('solve_r', 4)
        L.charge('solve_c', 4)
        L.info('vcycle_r', 33)
    d = tempfile.mkdtemp()
    p = LG.price_table_path(d, 'TGVm', 64, 'NVIDIA L40S')
    os.makedirs(os.path.dirname(p))
    with open(p, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['key', 'median_s', 'n_timings'])
        w.writerow(['f', '0.007', '33'])
        w.writerow(['solve_r', '0.014', '9'])
        w.writerow(['solve_c', '0.028', '9'])
    pr = LG.load_prices(p)
    out = LG.price_run(L, pr)
    assert abs(out['Cmeas'] - (10 + 4 * 2 + 4 * 4)) < 1e-12, out['Cmeas']
    assert out['n_vcycle_r'] == 33 and abs(out['C_einv'] - 24) < 1e-12, out
    L.charge('jv')
    try:
        LG.price_run(L, pr)
        raise AssertionError('unpriced key accepted')
    except ValueError as ex:
        assert "'jv'" in str(ex)
    print("price_run ok: Cmeas", out['Cmeas'])


def test_keys():
    class N:
        meta = {"name": "n2_full"}
    assert LG.net_key(N()) == 'nn[n2_full]'
    assert LG.feat_key(lambda: LG.vkey('axpy', 3)) == 'feat[LG]'
    assert LG.vkey('norm', 5 * 64 ** 3) == 'norm[n=1310720]'
    rc = LG.RetraceCounter()
    f = rc.wrap('k', lambda x: x + 1)
    f(1)
    f(2)
    assert rc.retraced() == {'k': 2}
    t = LG.SyncTimer(True)
    assert t.time('f', lambda: 3) == 3 and t.n['f'] == 1
    print("keys ok")


if __name__ == "__main__":
    test_semantics()
    test_same_as_1d()
    test_sticky_component()
    test_price_run()
    test_keys()
    print("ALL PASS")
