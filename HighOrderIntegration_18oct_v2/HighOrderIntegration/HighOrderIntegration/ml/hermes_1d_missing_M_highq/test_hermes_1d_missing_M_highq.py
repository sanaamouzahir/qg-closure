"""test_hermes_1d_missing_M_highq.py -- laptop checks of the HERMES-only lane. NOT run by the job.
  PYTHONPATH=<pinned package> python -m pytest -q test_hermes_1d_missing_M_highq.py   (../hermes_1d_rerun beside this folder)
The numerics test runs three TINY two-front bistable Burgers runs (M = 32, T <= 1, Nt <= 8: well under a second each; one has a
rejected macro step redone as halves with a halved piece, one has accepted main steps) through the OLD path (hermes_core._one's
construction: REGISTRY['HERMES'] + evaluate._attach_trace, then s.advance) and the NEW traced path (hermes_trace.traced_advance):
final states bit-identical, every counter and ledger count identical, the pass_trace sequence identical, and the trace's own pass /
piece / step tables consistent with the counters."""
import os, sys, json, math, gzip
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun')
os.environ.setdefault('HERMES_RERUN_DIR', RERUN)
for p in (RERUN, HERE):
    if p in sys.path: sys.path.remove(p)
sys.path[:0] = [HERE, RERUN]
import hermes_cases as MC
import hermes_only_job as OJ

R = MC.R
TINY = (('F4_two_front', 32, 1.0, 4), ('F4_two_front', 32, 1.0, 6), ('F4_two_front', 32, 0.5, 8))


def test_rerun_registry_is_the_deployed_one():
    import hashlib
    sha = hashlib.sha256(open(os.path.join(RERUN, 'hermes_cases.py'), 'rb').read()).hexdigest()
    assert sha == '0caeb4b1d4f35479d004944d6dde28f1172cf8d1bd958dfdcbf0541949b17373', sha     # job 1904765's manifest entry


def test_the_four_cells_and_nothing_else():
    cs = MC.all_cases()
    assert sorted((c['key'], c['M']) for c in cs) == [('F4_two_front', 512), ('F4_two_front', 2048), ('F8_buckley_leverett', 512), ('F8_buckley_leverett', 2048)]
    ran = {(c['key'], c['M']) for c in R.all_cases()}                 # job 1904765's cells
    assert not ran & {(c['key'], c['M']) for c in cs}
    old = {c['key']: c for c in R.all_cases()}
    for c in cs:
        o = old[c['key']]
        assert c['ladder'] == o['ladder'] and c['family'] == o['family'] and c['group_words'] == o['group_words'] and c['part'] == o['part']
        assert c['kw'] == dict(o['kw'], M=c['M']) and c['case_id'] == f"{c['key']}__M{c['M']}"
        assert MC.case_stem(c) == R.case_stem(o)
    assert MC.check_cases(cs) == []
    assert sorted(f"{MC.case_stem(c)}__M{c['M']}.json" for c in cs) == sorted([         # the stems the submit script's duplicate guard greps
        'bistable_burgers_two_front_start__bistable__r_8__a_1p5__eps_0p05__kappa0_0p05__n_exp_1__T_2__ic_fronts__fw_0p25__M512.json',
        'bistable_burgers_two_front_start__bistable__r_8__a_1p5__eps_0p05__kappa0_0p05__n_exp_1__T_2__ic_fronts__fw_0p25__M2048.json',
        'buckley_leverett__buckleyleverett__M512.json', 'buckley_leverett__buckleyleverett__M2048.json'])
    assert MC.COMPARATORS_RUN == ()
    assert (R.PART1, R.PART2) == (R.PART1, R.PART2) and len(R.all_cases()) == 52      # the rerun's tables restored


def test_launcher_binds_the_rerun_driver_and_never_runs_comparators():
    for m in ('hermes_job', 'hermes_core', 'hermes_scheme'): sys.modules.pop(m, None)
    HC, JB, CO, TR = OJ.load()
    assert HC is MC and JB.HC is MC and JB.CO is CO
    assert os.path.dirname(os.path.abspath(JB.__file__)) == os.path.abspath(RERUN)
    assert JB.RULES == 'g7_20261024' and CO.SCHEMA == 'hermes_1d_rerun_v1'
    assert getattr(CO.run_record, '_hermes_trace', False)
    assert 'comparators' not in OJ.STAGES and 'plots' not in OJ.STAGES
    assert OJ.STAGES == ('refs', 'hermes', 'prices', 'assemble')


def _eq(key, M, T):
    c = MC.R.all_cases({key})[0]
    c = dict(c, kw=dict(c['kw'], M=M, T=T), M=M, case_id=f'{key}__M{M}_T{T}')
    return c, MC.make_eq(c)


def _old(eq, Nt, trace=True):
    """hermes_core._one's construction and advance (trace=True: the warm-up run, with pass_trace; False: a timed repeat)"""
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.benchmark import protocols as PR
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as EV
    import hermes_scheme as HS
    HS.register()
    s = REGISTRY['HERMES'](eq, backend=PR.BACKEND)
    probe = EV._attach_trace(s) if trace else None
    u = s.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START)
    return u, s, probe


@pytest.mark.parametrize('key,M,T,Nt', TINY)
def test_numerics_unchanged_old_vs_traced(key, M, T, Nt):
    import hermes_trace as TR
    c, eq = _eq(key, M, T)
    u0, s0, p0 = _old(eq, Nt, trace=True)
    u1, s1, _ = _old(eq, Nt, trace=False)
    u2, s2, tr, p2, wall, fail = TR.traced_advance(eq, Nt)
    assert fail == '' and u0 is not None
    assert np.array_equal(u0, u1) and np.array_equal(u0, u2)                       # states bit-identical
    F = [k for k in type(s0.c).FIELDS if k not in ('w_ft',)]
    for s in (s1, s2):
        assert {k: getattr(s.c, k) for k in F} == {k: getattr(s0.c, k) for k in F}
        assert dict(s.c.led.counts) == dict(s0.c.led.counts) and dict(s.c.led.bk_kinds) == dict(s0.c.led.bk_kinds)
        assert dict(s.c.led_start) == dict(s0.c.led_start)
        assert (s.max_depth_start, s.max_depth_fallback) == (s0.max_depth_start, s0.max_depth_fallback)
    assert p2['trace'] == p0['trace'] and p2['nn0'] == p0['nn0']                   # the pass sequence (t, k, mode, rate, |D|, thr, refreshed)
    # the trace's tables against the counters
    P, S, Q = tr['passes'], tr['steps'], tr['pieces']
    main_tr = [e for e in p0['trace'][p0['tr0']:]]
    done = [i for i, a in enumerate(P['aborted']) if not a]                         # passes that reached their update
    assert len(P['k']) == tr['counts']['passes_main'] and len(done) == len(main_tr)
    assert [float(P['dc_norm'][i]) for i in done] == [float(e[4]) for e in main_tr]   # |D_k| per pass, same order
    assert [P['k'][i] for i in done] == [int(e[1]) for e in main_tr]
    assert all(P['exception'][i] for i, a in enumerate(P['aborted']) if a)          # an aborted pass ends its attempt
    assert len(S['step']) == s0.c.nsteps and sum(S['fallback']) == s0.c.nsubfb
    assert sum(S['passes']) == s0.c.nnewton - p0['nn0']
    assert len(P['k']) + sum(n for n, ph in zip(Q['passes'], Q['phase']) if ph == 'fallback') == s0.c.nnewton - p0['nn0']
    assert sum(Q['passes']) + len(P['k']) == s0.c.nnewton
    assert all(math.isfinite(x) and x > 1 for x in P['nu'])
    assert all(float(P['d_norm'][i]) == float(P['dc_norm'][i]) for i in done)        # plain Picard: D_k = d_k
    lv = [d for d, l in zip(Q['depth'], Q['leaf']) if l]
    assert max([d for d, ph in zip(Q['depth'], Q['phase']) if ph == 'fallback'] or [0]) == s0.max_depth_fallback
    assert sum(1 for l, ph, d in zip(Q['leaf'], Q['phase'], Q['depth']) if l and ph == 'fallback') >= 2 * s0.c.nsubfb
    for o, l in zip(Q['outcome'], Q['leaf']):
        if l: assert o == 'converged'
    A = tr['attempts']
    assert sum(A['passes']) == len(P['k'])
    assert sum(1 for a in A['accepted'] if a) == s0.c.nsteps - s0.c.nsubfb       # one accepted attempt per step that did not fall back
    json.dumps(__import__('hermes_core').jsafe(tr), allow_nan=False)                # the file is writable as strict JSON


def test_tiny_cells_cover_fallback_halving_and_accepted_steps():
    import hermes_trace as TR
    seen = dict(fb=0, depth=0, acc=0)
    for key, M, T, Nt in TINY:
        _c, eq = _eq(key, M, T)
        _u, s, tr, _p, _w, _f = TR.traced_advance(eq, Nt)
        seen['fb'] += s.c.nsubfb; seen['depth'] = max(seen['depth'], s.max_depth_fallback); seen['acc'] += s.c.nsteps - s.c.nsubfb
    assert seen['fb'] > 0 and seen['depth'] >= 1 and seen['acc'] > 0, seen


def test_run_record_wrapper_end_to_end(tmp_path, monkeypatch):
    """the installed wrapper on a tiny rung: the stored record is the original's, the trace file is written, trace_identical true.
    The Radau reference is replaced by a fixed array (laptop: no reference build); the compared errors use it on both sides."""
    for m in ('hermes_job', 'hermes_core', 'hermes_scheme'): sys.modules.pop(m, None)
    HC, JB, CO, TR = OJ.load()
    c, eq = _eq('F4_two_front', 32, 1.0)
    ref = np.linspace(1.0, 2.0, eq.n)
    monkeypatch.setattr(CO, 'case_eq', lambda case: (eq, dict(ref_path=None, ref_floor=None, ref_hash=None, ref_solver=None)))
    def errors(_eq, u):
        if u is None or not np.all(np.isfinite(u)): return math.inf, math.inf
        return float(np.linalg.norm(u - ref) / np.linalg.norm(ref)), float(np.max(np.abs(u - ref)) / np.max(np.abs(ref)))
    monkeypatch.setattr(CO, 'errors', errors)
    monkeypatch.setenv(TR.ROOT_ENV, str(tmp_path))
    rec = CO.run_record(c, 'HERMES', 6, kind='timed', repeats=1)
    assert rec['repeats_identical'] is True
    assert rec['trace_identical'] is True and rec['trace_mismatch'] == [] and rec['trace_status'] == 'ok', rec.get('trace_status')
    p = os.path.join(str(tmp_path), rec['trace_file']); assert os.path.isfile(p)
    tr = TR.read_trace(p)
    assert tr['identity']['identical'] and tr['run']['err_T_rel_l2'] == rec['err_T_rel_l2'] and tr['run']['err_T_rel_linf'] == rec['err_T_rel_linf']
    for k in ('steps', 'attempts', 'passes', 'rate_tests', 'pieces'): assert k in tr and k in tr['definitions']
    assert set(TR.TRACE_KEYS) <= set(rec)
    # the comparator path is untouched
    assert CO.run_record._orig is not None
