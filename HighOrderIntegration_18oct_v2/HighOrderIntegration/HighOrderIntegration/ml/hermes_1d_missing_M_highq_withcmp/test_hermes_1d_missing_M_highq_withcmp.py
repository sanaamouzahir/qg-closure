"""test_hermes_1d_missing_M_highq_withcmp.py -- laptop checks of the HERMES + comparators lane. NOT run by the job.
  PYTHONPATH=<pinned package> python -m pytest -q test_hermes_1d_missing_M_highq_withcmp.py   (../hermes_1d_rerun beside this folder)

1. the cells, the comparator set and the launcher binding (the rerun's driver, core and scheme; the trace wrapper installed);
2. HERMES numerics unchanged by the trace wrapper (old path vs traced path, bit-identical; as the HERMES-only package);
3. THE COMPARATOR PATH IS JOB 1904765's: a tiny two-front case (M = 32) and a tiny Buckley-Leverett case (M = 32) are run twice, each in
   its own fresh process on the same Radau reference: (A) the plain rerun modules exactly as job 1904765 imports them (no wrapper, the
   rerun's case table), hermes_unit + comparator_unit for all 8 comparators; (B) this lane's launcher (load(): our hermes_cases, the
   trace wrapper installed), the same calls. Every run file (counters, ledger, bookkeeping counts, both errors, status, q_map) and every
   search file (ladder, ladder stop, every N*, N* - 1, flags, h_rk3) must be identical; only walls and host may differ.
4. the reuse helpers (HERMES stage complete, JSON backup, HERMES-row identity) on synthetic files."""
import os, sys, json, math, subprocess, shutil
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun')
os.environ.setdefault('HERMES_RERUN_DIR', RERUN)
os.environ.setdefault('HERMES_WITHCMP_MODE', 'fresh')
for p in (RERUN, HERE):
    if p in sys.path: sys.path.remove(p)
sys.path[:0] = [HERE, RERUN]
import hermes_cases as MC
import withcmp_job as WJ

R = MC.R
TINY = (('F4_two_front', 32, 1.0, 4), ('F4_two_front', 32, 1.0, 6), ('F4_two_front', 32, 0.5, 8))
# the comparator-identity cells: (key, M, T, HERMES ladder)
CMP_TINY = (('F4_two_front', 32, 0.5, (8, 12)), ('F8_buckley_leverett', 32, 0.1, (4, 8)))
VOLATILE = ('wall_s', 'wall_reps', 'wall_warmup', 'wall_single', 'wall_single_probe', 'node', 'wall_rule', 'ref_path')


def test_rerun_registry_is_the_deployed_one():
    import hashlib
    sha = hashlib.sha256(open(os.path.join(RERUN, 'hermes_cases.py'), 'rb').read()).hexdigest()
    assert sha == '0caeb4b1d4f35479d004944d6dde28f1172cf8d1bd958dfdcbf0541949b17373', sha     # job 1904765's manifest entry


def test_the_four_cells_and_all_eight_comparators():
    cs = MC.all_cases()
    assert sorted((c['key'], c['M']) for c in cs) == [('F4_two_front', 512), ('F4_two_front', 2048), ('F8_buckley_leverett', 512), ('F8_buckley_leverett', 2048)]
    ran = {(c['key'], c['M']) for c in R.all_cases()}
    assert not ran & {(c['key'], c['M']) for c in cs}
    old = {c['key']: c for c in R.all_cases()}
    for c in cs:
        o = old[c['key']]
        assert c['ladder'] == o['ladder'] and c['family'] == o['family'] and c['group_words'] == o['group_words'] and c['part'] == o['part']
        assert c['kw'] == dict(o['kw'], M=c['M']) and c['case_id'] == f"{c['key']}__M{c['M']}"
        assert MC.case_stem(c) == R.case_stem(o)
        assert MC.comparators_for(c) == R.comparators_for(o) == ('ARK3', 'ARK3-NI', 'SDIRK3', 'SSPRK3', 'ETDRK4', 'EXPRB43', 'ROS3P', 'BDF4')
    assert MC.check_cases(cs) == []
    assert MC.COMPARATORS_RUN == R.COMPARATORS and len(R.all_cases()) == 52


def test_launcher_binds_the_rerun_driver_and_runs_comparators():
    for m in ('hermes_job', 'hermes_core', 'hermes_scheme', 'hermes_trace'): sys.modules.pop(m, None)
    HC, JB, CO, TR = WJ.load()
    assert HC is MC and JB.HC is MC and JB.CO is CO
    assert os.path.dirname(os.path.abspath(JB.__file__)) == os.path.abspath(RERUN)
    assert JB.RULES == 'g7_20261024' and CO.SCHEMA == 'hermes_1d_rerun_v1'
    assert getattr(CO.run_record, '_hermes_trace', False)
    assert WJ.STAGES == ('refs', 'hermes', 'comparators', 'prices', 'assemble')
    assert [s for s in JB.STAGES if s in WJ.STAGES] == list(WJ.STAGES)      # the driver's own order (comparators before prices)


# ----------------------------------------------------------------------------------------------- 2. HERMES numerics (trace wrapper)
def _eq(key, M, T):
    c = MC.R.all_cases({key})[0]
    c = dict(c, kw=dict(c['kw'], M=M, T=T), M=M, case_id=f'{key}__M{M}_T{T}')
    return c, MC.make_eq(c)


@pytest.mark.parametrize('key,M,T,Nt', TINY)
def test_hermes_numerics_unchanged_old_vs_traced(key, M, T, Nt):
    import hermes_trace as TR
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.benchmark import protocols as PR
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as EV
    import hermes_scheme as HS
    HS.register()
    c, eq = _eq(key, M, T)
    s0 = REGISTRY['HERMES'](eq, backend=PR.BACKEND); p0 = EV._attach_trace(s0)
    u0 = s0.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START)
    u2, s2, tr, p2, wall, fail = TR.traced_advance(eq, Nt)
    assert fail == '' and u0 is not None and np.array_equal(u0, u2)
    F = [k for k in type(s0.c).FIELDS if k not in ('w_ft',)]
    assert {k: getattr(s2.c, k) for k in F} == {k: getattr(s0.c, k) for k in F}
    assert dict(s2.c.led.counts) == dict(s0.c.led.counts) and dict(s2.c.led.bk_kinds) == dict(s0.c.led.bk_kinds)
    assert p2['trace'] == p0['trace']


# ----------------------------------------------------------------------------------------------- 3. comparator path = job 1904765's
DRIVER = r'''
import os, sys, json
path, root, refdir, key, M, T, lad = sys.argv[1:8]
M = int(M); T = float(T); lad = tuple(int(x) for x in lad.split(','))
RERUN = os.environ['HERMES_RERUN_DIR']; HERE = os.environ['WITHCMP_HERE']
os.environ['HOI_REF_DIR'] = refdir; os.environ['HOI_REF_NOBUILD'] = '1'; os.environ.pop('HOI_REF_INLINE', None); os.environ.pop('HOI_PRICE_DIR', None)
if path == 'A':                      # job 1904765: the rerun folder on sys.path, its own hermes_cases, no wrapper
    sys.path.insert(0, RERUN)
    import hermes_cases as HC, hermes_job as JB, hermes_core as CO
    assert os.path.dirname(os.path.abspath(HC.__file__)) == os.path.abspath(RERUN)
    assert not getattr(CO.run_record, '_hermes_trace', False)
    base = HC
else:                                # this lane: our hermes_cases, the trace wrapper installed
    sys.path.insert(0, HERE)
    import withcmp_job as WJ
    HC, JB, CO, TR = WJ.load()
    assert getattr(CO.run_record, '_hermes_trace', False)
    os.environ[TR.ROOT_ENV] = root
    base = HC.R
c = [x for x in base.all_cases({key}) if x['key'] == key][0]
case = dict(c, kw=dict(c['kw'], M=M, T=T), M=M, ladder=lad, case_id=f'{key}__M{M}_T{T}')
if sys.argv[8] == 'ref':
    os.environ.pop('HOI_REF_NOBUILD')
    print(JB.ref_unit(case)); sys.exit(0)
CO.hermes_unit(root, case, 3600.0, None, log=lambda *a, **k: None)
for s in HC.comparators_for(case):
    CO.comparator_unit(root, case, s, 3600.0, None, log=lambda *a, **k: None)
print('done', case['case_id'])
'''


TRACE_ADDED = ('u_T_sha256',)      # hermes_trace.attach adds it (with the trace_* keys) to the HERMES timed records only


def _strip(x, herm=False):
    if isinstance(x, dict): return {k: _strip(v) for k, v in x.items()
                                    if k not in VOLATILE and not k.startswith('trace_') and not (herm and k in TRACE_ADDED)}
    if isinstance(x, list): return [_strip(v) for v in x]
    return x


@pytest.mark.parametrize('key,M,T,lad', CMP_TINY)
def test_comparator_path_identical_to_job_1904765(tmp_path, key, M, T, lad):
    drv = tmp_path / 'drv.py'; drv.write_text(DRIVER)
    env = dict(os.environ, HERMES_RERUN_DIR=os.path.abspath(RERUN), WITHCMP_HERE=HERE, HERMES_WITHCMP_MODE='fresh', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    ref = tmp_path / 'refs'; ref.mkdir()
    args = lambda p, root, what: [sys.executable, '-s', str(drv), p, str(root), str(ref), key, str(M), str(T), ','.join(map(str, lad)), what]
    subprocess.run(args('A', tmp_path / 'A', 'ref'), env=env, check=True, cwd=str(tmp_path))
    for p in ('A', 'B'):
        r = subprocess.run(args(p, tmp_path / p, 'run'), env=env, cwd=str(tmp_path), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
    A, B = tmp_path / 'A', tmp_path / 'B'
    fa = sorted(str(f.relative_to(A)) for f in A.rglob('*.json') if 'budget' not in f.name and 'traces' not in f.parts)
    fb = sorted(str(f.relative_to(B)) for f in B.rglob('*.json') if 'budget' not in f.name and 'traces' not in f.parts)
    assert fa == fb and len(fa) > 10
    schemes = sorted({f.split(os.sep)[2] for f in fa if f.startswith('runs')})
    assert schemes == sorted(['HERMES'] + list(MC.comparators_for(MC.all_cases()[0])))
    compare_trees(A, B, fa)


def compare_trees(A, B, fa):
    nsearch = 0; nexact = 0
    for f in fa:
        a = json.load(open(A / f)); b = json.load(open(B / f))
        herm = f.startswith('runs') and f.split(os.sep)[2] == 'HERMES'
        assert _strip(a, herm) == _strip(b, herm), f
        if not herm: assert a.keys() == b.keys(), f                              # comparator records: not one key added or lost
        if f.startswith('search'):
            nsearch += 1; nexact += sum(v.get('status') == 'exact' for norm in a['search'].values() for v in norm.values())
    assert nsearch == 8 and nexact > 0
    # the B side's HERMES rungs carry a matching trace; the comparators carry none
    for f in fa:
        b = json.load(open(B / f))
        if f.startswith('runs') and f.split(os.sep)[2] == 'HERMES' and b.get('kind') == 'timed': assert b.get('trace_identical') is True, f
        if f.startswith('runs') and f.split(os.sep)[2] != 'HERMES': assert 'trace_identical' not in b, f


# ----------------------------------------------------------------------------------------------- 4. reuse helpers
def test_reuse_helpers(tmp_path):
    cs = MC.all_cases(); work = tmp_path / 'W'; jo = tmp_path / 'J'; jo.mkdir()
    assert len(WJ.hermes_complete(str(work), cs)) == sum(len(c['ladder']) for c in cs) + 1
    for c in cs:
        for Nt in c['ladder']:
            p = work / 'runs' / c['case_id'] / 'HERMES' / f'Nt{Nt:08d}.json'; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('{}')
    assert WJ.hermes_complete(str(work), cs) == ['stage marker hermes.done']
    (work / 'stage_markers').mkdir(); (work / 'stage_markers' / 'hermes.done').write_text('x')
    assert WJ.hermes_complete(str(work), cs) == []
    for c in cs:
        rows = [dict(scheme='HERMES', Nt=n, cost_feq=1.0 * n, equal_error_exact={}) for n in c['ladder']]
        (jo / f"{MC.case_stem(c)}__M{c['M']}.json").write_text(json.dumps(dict(rows=rows)))
    WJ.backup_json(str(work), str(jo), cs, MC, echo=lambda *a: None)
    for c in cs:                                         # the new JSON: comparator rows added, equal_error_exact filled
        p = jo / f"{MC.case_stem(c)}__M{c['M']}.json"; d = json.loads(p.read_text())
        for r in d['rows']: r['equal_error_exact'] = {'ARK3': {'l2': {'N_star': 7}}}
        d['rows'].append(dict(scheme='ARK3', Nt=7)); p.write_text(json.dumps(d))
    assert WJ.hermes_rows_check(str(work), str(jo), cs, MC, echo=lambda *a: None) == 0
    p = jo / f"{MC.case_stem(cs[0])}__M{cs[0]['M']}.json"; d = json.loads(p.read_text()); d['rows'][0]['cost_feq'] = -1.0; p.write_text(json.dumps(d))
    assert WJ.hermes_rows_check(str(work), str(jo), cs, MC, echo=lambda *a: None) == 1
    WJ.backup_json(str(work), str(jo), cs, MC, echo=lambda *a: None)          # never overwrites the first backup
    assert WJ.hermes_rows_check(str(work), str(jo), cs, MC, echo=lambda *a: None) == 1
