"""test_st3.py -- light tests of package v3 (real modules; plan only, no run):  python -s test_st3.py
(PYTHONPATH = the pinned package, HOI_BACKEND=banded; run from the package folder)"""
import os, sys, json, tempfile, inspect
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import st3_plan as P3
import st3_job as J3
import st1_job as J1


def test_plan():
    cs = P3.cells()
    assert len(cs) == 16 and {c['key'] for c in cs} == {'F1_n1', 'F6_n0p7', 'F3_sindecay_n0', 'F9_zeldovich'}, [c['key'] for c in cs]
    assert 'F5_S10_k0p02_n1' not in {c['key'] for c in cs}                          # no low-Mach gas (SPEC_9 2)
    with tempfile.TemporaryDirectory() as d:
        plan, T = J3.build_plan(d, d)
    nr = sum(len(P3.P1.herm_rungs(c)) for c in cs)
    assert plan['counts'] == dict(gate=1, herm=15 * nr, cmp=16 * 6), plan['counts']
    assert plan['comparators'] == ['AdamsPade5', 'SBDF4', 'SBDF5', 'ARK4', 'ARK5', 'ETDRK4']
    h = [t for t in T if t['kind'] == 'herm']
    assert all(t['piece_tol'] is False and t['series'] == 'ptol1e-7_B19' for t in h)
    assert sum(1 for t in h if t['scheme'] == 'HERM31new') == nr and all((t['member'], t['rules']) == ('HERM31', 'RL') for t in h if t['scheme'] == 'HERM31new')
    assert len({t['id'] for t in T}) == len(T)
    assert all(t['deps'] == ['gate'] for t in T if t['kind'] != 'gate')
    print(f"plan: {plan['counts']} ({nr} HERM rungs per variant over 16 cells; 15 variants) PASS")
    return plan, T


def test_pool_one_change():
    a = inspect.getsource(J1.run_pool); assert a.count("'st1_task.py'") == 1
    assert J3._POOL_NS['run_pool'] is J3.run_pool and J3._POOL_NS['prio'] is J3.prio
    assert J3.run_pool.__code__.co_consts is not None and 'st3_task.py' in J3.run_pool.__code__.co_consts
    assert 'st1_task.py' not in J3.run_pool.__code__.co_consts
    print('pool: st1_job.run_pool with the task script st3_task.py (one replacement) PASS')


def test_estimate(T):
    import st3_post as SP
    e = SP.estimate(T)
    assert e['runs'] > 0 and e['cpu_h'] > 0 and e['cpu_h'] == e['cpu_h']
    print(f"estimate: likely {e['runs']} runs (HERM {e['herm_runs']}, comparators {e['cmp_runs']}), {e['cpu_h']:.1f} CPU-h; "
          f"upper {e['upper']['runs']} runs, {e['upper']['cpu_h']:.1f} CPU-h; ratios from {e['herm_ratio_source']} PASS")
    print(json.dumps(dict(likely=e['cpu_h_per_scheme'], upper=e['upper']['cpu_h_per_scheme']), indent=1))
    return e


if __name__ == '__main__':
    P3.P1._mods()
    _plan, T = test_plan(); test_pool_one_change(); test_estimate(T)
    print('test_st3: ALL PASS')
