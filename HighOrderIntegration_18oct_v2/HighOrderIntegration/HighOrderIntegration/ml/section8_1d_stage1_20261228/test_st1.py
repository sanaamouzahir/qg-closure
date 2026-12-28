"""test_st1.py -- light tests of the Stage-1 job (real modules; plan only, no run):
  python -s test_st1.py      (PYTHONPATH = the pinned package, HOI_BACKEND=banded)"""
import os, sys, json, math, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import st1_plan as P
import st1_job as J


def test_cells_and_ladders():
    cs = P.cells()
    assert len(cs) == 16 and {c['key'] for c in cs} == set(P.KEYS) and {c['M'] for c in cs} == set(P.FULL_M)
    tf = {c['key']: c['T_f'] for c in cs}
    assert tf == {'F1_n1': 1.5, 'F6_n0p7': 5.0, 'F3_sindecay_n0': 5.0, 'F9_zeldovich': 3.0}, tf
    for c in cs:
        Ns = P.herm_N(c); assert Ns == sorted(set(Ns)) and min(Ns) >= 4
    assert P.threshold(1e-13) == 1e-11 and P.threshold(1e-11) == 3e-11 and P.threshold(None) == 1e-11
    assert P.ladder_doubling([], 2 ** 19) == 2 ** 20 and P.ladder_doubling([], 2 ** 20) is None


def test_plan_counts():
    with tempfile.TemporaryDirectory() as d:
        plan, T = J.build_plan(d, d)
    nh = sum(len(P.P1.herm_rungs(c)) for c in P.cells())
    assert plan['counts'] == dict(gate=1, herm=nh, cmp=16 * len(P.comparators())), plan['counts']
    assert all(t['deps'] == ['gate'] for t in T if t['kind'] != 'gate')
    g = T[0]; assert g['kind'] == 'gate' and len(g['cells']) == 16
    assert all(t['piece_tol'] is False and t['series'] == 'ptol1e-7_B19' for t in T if t['kind'] == 'herm')   # tol_p 1e-7 everywhere (28 Dec)
    print(f"plan: {plan['counts']} (HERM rungs per cell = the final job's ladder) PASS")


def test_prices_and_reused():
    bad = J.check_prices(os.path.join(HERE, 'prices'), {(c['family'], c['M']) for c in P.cells()})
    if os.path.isdir(os.path.join(HERE, 'prices')): assert not bad, bad
    exp = json.load(open(os.path.join(HERE, 'reused', 'expected_refs.json')))
    assert set(exp) == {f"{c['key']}__M{c['M']}" for c in P.cells()}
    import csv
    rows = list(csv.DictReader(open(os.path.join(HERE, 'reused', 'final_job_rows.csv'))))
    et = [r for r in rows if r['scheme'] == 'ETDRK4']; assert len({r['cell'] for r in et}) == 16
    print(f'reused: {len(et)} ETDRK4 rows over 16 cells; 16 expected reference hashes; price tables {"OK" if not bad else "not in this folder"} PASS')


def test_estimate():
    import st1_post as SP
    with tempfile.TemporaryDirectory() as d:
        _plan, T = J.build_plan(d, d)
    e = SP.estimate(T); assert e['cpu_h'] > 0 and e['runs'] > 0
    print(f"estimate: {e['runs']} runs, {e['cpu_h']:.1f} CPU-h, disk {e['disk_gb']:.2f} GB PASS")


def test_end_cause_dt32():
    """real modules, light: Burgers M 256 N 20 (fallback steps at tol_p 1e-7) with the piece exit test FORCED to reject every
    piece -> the first fallback chain fails at dt/32 by the piece exit test alone -> the run fails -> end_cause 'dt32_piece_exit'.
    Then a forced failure of another kind (an existing piece failure test) -> 'dt32_other_piece_test'. Needs HOI_REF_DIR with the
    F3 M 256 reference (skipped otherwise)."""
    import tempfile, glob
    rd = os.environ.get('HOI_REF_DIR')
    if not rd or not glob.glob(os.path.join(rd, 'F3_*__N256_*')): print('end_cause test: skipped (no F3 M256 reference in HOI_REF_DIR)'); return
    import st1_task as T
    _P, CO, D, R, M, S = T._mods()
    c = P.P1.make_case('F3_sindecay_n0', 256, P.P1.CASES['F3_sindecay_n0'][3])
    for kind, msg, want in (('exit', S.PIECE_EXIT_MSG + ': forced (test)', 'dt32_piece_exit'),
                            ('other', 'start: functional corrections do not contract', 'dt32_other_piece_test')):
        def bs(eq, arm, piece_tol=False, budget=19, **o):
            s, f = S.build_scheme(eq, piece_tol=piece_tol, budget=budget, piece_exit=True)
            def forced(it, nd, rate, tol, nu): raise RuntimeError(msg)
            s._s8_piece_exit_test = forced
            return s, f
        orig = D.build_scheme; D.build_scheme = bs
        try:
            with tempfile.TemporaryDirectory() as d:
                row, _c, s, _r = D.run_one(c, 20, 'on', d, price_dir=None, write=False, piece_tol=False, budget=19)
        finally: D.build_scheme = orig
        ec = T.end_cause_of(row['status'], str(row.get('reason') or ''), s.s8_fallback_failures)
        assert row['status'] not in ('ok', 'completed') and ec == want, (kind, row['status'], row.get('reason'), s.s8_fallback_failures[-1:])
        print(f"end_cause ({kind} forced at every piece): status {row['status']}, end_cause {ec} PASS")
    assert T.end_cause_of('ok', '', []) == 'completed' and T.end_cause_of('failed', 'x', []) == 'failed_other'


if __name__ == '__main__':
    test_cells_and_ladders(); test_plan_counts(); test_prices_and_reused(); test_estimate(); test_end_cause_dt32(); print('ALL PASS')
