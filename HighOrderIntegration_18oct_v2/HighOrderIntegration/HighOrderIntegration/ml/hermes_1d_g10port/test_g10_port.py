"""test_g10_port.py -- laptop toys (M = 64, seconds) on the REAL modules: the pinned package of job 1904765 and the rerun code on
PYTHONPATH. NOT run by the job.
  PYTHONPATH=<pinned 721cff9d_wt20261103>:<ml/hermes_1d_rerun>:<ml/hermes_1d_g10port> HOI_MODELS=<models> HOI_BACKEND=banded \
  G10_TEST_TMP=<dir> python -m pytest -q test_g10_port.py         (artefacts under that dir; deleted at the end)"""
import os, sys, json, math, shutil, glob, csv, inspect, textwrap
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import g10_scheme as G
import g10_cases as GC
import g10_core as GK
import hermes_scheme as HS
import hermes_core as CO
import hermes_cases as HC
from HighOrderIntegration.integrators.sanaa import rhem2 as R2, rhem3 as R3
from HighOrderIntegration.benchmark import protocols as PR
from HighOrderIntegration.ml.training import splits

NN = dict(GC.NN2_OPTS)
F1 = ('F1', dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=1.0, M=64))
F3 = ('F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.1, n_exp=0.0, M=64))
F7 = ('F7', dict(M=64))
F8 = ('F8', dict(M=64))


def _long(p):
    p = os.path.abspath(p)
    return ('\\\\?\\' + p) if os.name == 'nt' and not p.startswith('\\\\?\\') else p


def run(mk, eqd, Nt, **o):
    fam, kw = eqd; eq = splits.make_equation(fam, dict(kw)); s = mk(eq, backend=PR.BACKEND, **o)
    try: u = s.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START)
    except Exception as e: u = None; s._test_exc = e
    return s, u


def fingerprint(s, u):
    c = s.c.as_dict()
    return dict(u=None if u is None else np.asarray(u).tobytes(), counters={k: c[k] for k in type(s.c).FIELDS if k not in ('w_ft', 'cost_start')},
                ledger=dict(s.c.led.counts), bk=dict(s.c.led.bk_kinds), start=dict(s.c.led_start or {}))


# ---------------------------------------------------------------- the patches
def test_step_core_patch_is_line_for_line():
    orig = textwrap.dedent(''.join(inspect.getsourcelines(R3.RHEM3._step_core)[0])).splitlines()
    new = G._STEP_CORE.__g10_source__.splitlines()
    assert len(orig) == len(new)
    diff = [i for i, (a, b) in enumerate(zip(orig, new)) if a != b]
    assert len(diff) == 3, diff                                         # rhem3.py:653, 1074, 1075
    assert G._STEP_CORE.__code__.co_filename == R3.RHEM3._step_core.__code__.co_filename
    assert G._STEP_CORE.__code__.co_firstlineno == R3.RHEM3._step_core.__code__.co_firstlineno


def test_one_step_patch_only_adds():
    orig = textwrap.dedent(''.join(inspect.getsourcelines(R2.RHEM2._one_step_solve)[0])).splitlines()
    new = G._ONE_STEP_SOLVE.__g10_source__.splitlines()
    assert len(new) == len(orig) + 1
    added = [x for x in new if x not in orig]; gone = [x for x in orig if x not in new]
    assert len(gone) == 2 and len(added) == 3, (gone, added)


def test_anchor_must_be_unique():
    with pytest.raises(RuntimeError): G.patch_source(R2.RHEM2._one_step_solve, (("_V('axpy'", "_V('axpy'"),), keep_lines=False)


# ---------------------------------------------------------------- bit identity to g7 at the defaults
@pytest.mark.parametrize('eqd,Nt', [(F1, 8), (F3, 4), (F3, 6), (F8, 8), (F7, 6)])
@pytest.mark.parametrize('net', [False, True])
def test_defaults_bit_identical_to_g7(eqd, Nt, net):
    o = NN if net else {}
    a, ua = run(HS.make_hermes, eqd, Nt, **o); b, ub = run(lambda p, **k: G.make(p, g10={}, **k), eqd, Nt, **o)
    fa, fb = fingerprint(a, ua), fingerprint(b, ub)
    for k in fa: assert fa[k] == fb[k], (k, eqd[0], Nt, net)
    assert b.rule_set == 'g7' and not any(b.g10_counts.values())
    if eqd is F3: assert a.c.nsubfb > 0                                   # the fallback path is covered


def test_rhem3halves_is_the_rerun_hermes():
    HS.register()
    from HighOrderIntegration.integrators.registry import REGISTRY
    a, ua = run(REGISTRY['HERMES'], F3, 6); b, ub = run(lambda p, **k: G.make(p, **k), F3, 6)
    assert fingerprint(a, ua) == fingerprint(b, ub)


# ---------------------------------------------------------------- the switches
def test_rule_set_names():
    assert G.rule_set({}) == 'g7' and G.rule_set(G.G10_1D) == 'g10-1d' and G.rule_set(dict(G.G10_1D, piece_net='on')) == 'g10-1d'
    assert G.rule_set(dict(jf='fd')) == 'custom'
    with pytest.raises(ValueError): G.RHEM3G10(splits.make_equation(*F7), g10=dict(inexact='on'))
    with pytest.raises(ValueError): G.make(splits.make_equation(*F7), g10=dict(piece_net='on'))       # needs a v3 pass net


def test_fd_jvp_accuracy_and_reuse():
    eq = splits.make_equation(*F8); s = G.make(eq, g10=dict(jf='fd'))
    u = eq.u0(); rng = np.random.default_rng(0); v = rng.standard_normal(u.size)
    from HighOrderIntegration.benchmark import ledger as LG
    with LG.activate(s.c.led):
        fu = s._f(u, 0.0); jf = s._jvp(u, fu, 0.0); jv = s._jvp(u, v, 0.0)
    ex_f = eq.jvp(u, fu, 0.0); ex_v = eq.jvp(u, v, 0.0)
    assert np.linalg.norm(jf - ex_f) <= 1e-6 * np.linalg.norm(ex_f) and np.linalg.norm(jv - ex_v) <= 1e-6 * np.linalg.norm(ex_v)
    keys = {k for _, k in s.c.led.counts}
    assert 'jv' not in keys and 'f_fd' in keys and 'fdnorm[n=64]' in keys and 'f_fd_base' not in keys     # f(u) reused, no exact J.f
    assert s.c.nf == 1                                                   # the FD f calls are not ordinary f


def test_g10_run_counts():
    s, u = run(lambda p, **k: G.make(p, g10=G.G10_1D, **k), F8, 12)
    g = s.g10_counts; keys = {k for _, k in s.c.led.counts}
    assert u is not None and np.all(np.isfinite(u))
    assert g['n_jv_fd'] > 0 and g['n_f_fd_base'] == 0 and 'jv' not in keys
    assert g['n_est_bound'] == s.c.nsteps - s.c.nsubfb                   # one bound estimate per accepted formula step
    b, ub = run(lambda p, **k: G.make(p, g10=dict(est_mode='bound'), **k), F8, 12); a, ua = run(HS.make_hermes, F8, 12)
    nc = lambda x: sum(n for (_, k), n in x.c.led.counts.items() if k.startswith('gbtrs[') and k.endswith(',c]'))
    assert a.c.nsubfb == 0 and b.c.nsubfb == 0 and nc(b) < nc(a)         # no E^-1 action for the estimate


def test_piece_stop_skip_pred_after_fallback():
    s, u = run(lambda p, **k: G.make(p, g10=G.G10_1D, **k), F3, 8)
    g = s.g10_counts
    assert s.c.nsubfb > 0 and u is not None
    rel = [p for p in s.piece_log if p.get('stop_rule') == 'relative']
    assert rel and all(p.get('stop_kind') in ('theta', 'floor', None) for p in rel)
    assert g['n_piece_theta'] + g['n_piece_floor'] > 0 and g['n_eref_attempt'] > 0
    assert g['n_skipped'] > 0 and g['n_retry_m'] + g['n_retry_qhat'] > 0
    assert g['n_pred_free_after_fb'] > 0
    assert not [p for p in s.piece_log if p.get('stop_rule') == 'abs']   # the start ramp never logs (start keeps its 1e-7 rule)


def test_skip_decide_rule():
    eq = splits.make_equation(*F7); s = G.make(eq, g10=dict(skip_after_fallback='on'))
    assert s._skip_decide() is None
    s._skip.update(last_fell_back=True, since=0, qhat=None); assert s._skip_decide() is not None
    s._skip.update(since=2); assert s._skip_decide() is not None
    s._skip.update(since=3); assert s._skip_decide() is None              # the 4th step after the fallback attempts the full dt
    s._skip.update(since=0, qhat=0.4); assert s._skip_decide() is None    # q_hat < 0.5
    s._skip.update(since=0, qhat=0.6); assert s._skip_decide() is not None


def test_piece_stop_rule_unit():
    eq = splits.make_equation(*F7); s = G.make(eq, g10=dict(piece_stop='relative'))
    pc = dict(thr=1e-6, rates=[], npass=1, n_net=0, log={}); nu = 10.0
    assert s._g10_piece_stop(pc, 0.5, 5e-7, nu, 1e-7)                     # F(0.5) = 1: 5e-7 <= 1e-6, cap 0.5 * 5e-7 <= 1e-6
    assert not s._g10_piece_stop(pc, 0.98, 5e-7, nu, 1e-7)                # F = 49: theta fails, floor 1e-8 fails
    pc['thr'] = 1.0; assert not s._g10_piece_stop(pc, 0.5, 5e-6, nu, 1e-7)    # theta holds, the 1e-7 cap blocks (0.5 * 5e-6 > 1e-6)
    assert s.g10_counts['n_cap_blocked'] == 1
    assert s._g10_piece_stop(pc, 0.99, 5e-9, nu, 1e-7)                    # the floor 1e-9 (1 + |u|)


def test_piece_net_and_nn2_g10():
    s, u = run(lambda p, **k: G.make(p, g10=dict(G.G10_1D, piece_net='on'), **k), F7, 6, **NN)
    assert u is not None and s.c.nsubfb > 0 and s.g10_counts['n_piece_net'] > 0
    assert any(k.startswith('nn[') for _, k in s.c.led.counts)


# ---------------------------------------------------------------- cells, arms
def test_cells_and_arms():
    cells = GC.all_cells(); ids = [c['case_id'] for c in cells]
    assert len(cells) == 32 and len(set(ids)) == 32 and set(GC.LOSING) <= set(ids)
    assert sum(c['high_q'] for c in cells) == 31 and [c['case_id'] for c in cells if not c['high_q']] == ['F7_fisher_kpp__M256']
    assert next(c for c in cells if c['case_id'] == 'F7_fisher_kpp__M256')['arms'] == ('plain_g10',)
    assert sum(not c['in_rerun'] for c in cells) == 8
    rr = {c['case_id']: c for c in HC.all_cases()}
    for c in cells:
        if c['in_rerun']: assert c['ladder'] == rr[c['case_id']]['ladder'] and c['kw'] == rr[c['case_id']]['kw']
    assert GC.ARMS['nn2_g10']['g10']['piece_net'] == 'on' and set(GC.ARMS) == {'plain_g10', 'nn2_g10', 'plain_g7_stored'} and GC.STORED_ARM not in GC.RUN_ARMS
    assert not HC.check_cases(cells)


# ---------------------------------------------------------------- end to end (toy job: 1 cell, 2 rungs, 2 comparators)
def _fake_table(pd, fam, M, keys):
    from HighOrderIntegration.benchmark import prices as PZ
    os.makedirs(os.path.join(pd, 'csv'), exist_ok=True); os.makedirs(os.path.join(pd, 'json'), exist_ok=True)
    p = os.path.join(pd, 'csv', f'prices_{fam}_M{M}.csv')
    keys = set(keys) | {'f', f'axpy[n={M}]', f'axpy[n={M + 1}]', f'norm[n={M}]'}
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(PZ.COLUMNS)); w.writeheader()
        for i, k in enumerate(sorted(keys)):
            v = 1e-6 * (1 + (i % 7)) * (M / 64 if k.startswith('axpy[') else 1.0)
            w.writerow(dict(key=k, median_s=v, min_s=v, max_s=v, q25_s=v, q75_s=v, K_per_batch=1, n_trials=1, n_warm=0, node='toy', warning=''))
    with open(os.path.join(pd, 'json', f'prices_{fam}_M{M}.json'), 'w') as fh: json.dump(dict(provenance=dict(h=0.001, state='u0')), fh)


@pytest.fixture(scope='module')
def tmp():
    base = os.environ.get('G10_TEST_TMP') or os.path.join(HERE, '_g10_test_tmp')
    d = _long(os.path.join(base, 'g10_t')); os.makedirs(d, exist_ok=True)
    yield d
    shutil.rmtree(d, ignore_errors=True) if os.environ.get('G10_KEEP') != '1' else None


def test_toy_job_end_to_end(tmp, monkeypatch):
    import g10_job as GJ
    from HighOrderIntegration.benchmark import refcache as RC
    cell = GC._case(2, 'F7_fisher_kpp', 'fisher_kpp', 'F7', {}, 64, (6, 8)); cell.update(arms=GC.RUN_ARMS, search_arms=GC.SEARCH_ARMS)
    monkeypatch.setattr(GC, 'all_cells', lambda only=None: [cell]); monkeypatch.setattr(GC, 'check_cells', lambda cells: [])
    monkeypatch.setattr(HC, 'comparators_for', lambda case: ('SSPRK3', 'ARK3')); monkeypatch.setattr(GC, 'COMPARATORS', ('SSPRK3', 'ARK3'))
    monkeypatch.setattr(CO, 'NMAX_EXPLICIT', 2 ** 9); monkeypatch.setattr(CO, 'NMAX_IMPLICIT', 2 ** 8); monkeypatch.setattr(CO, 'WALL_REPEATS', 1)
    monkeypatch.setenv('G10_LAPTOP_TEST', '1')
    W0 = os.path.join(tmp, 'old'); W = os.path.join(tmp, 'work')
    # the "rerun" work folder: its reference, a stored HERMES rung (Nt 6) and two ARK3 rungs, made by the rerun's own code
    monkeypatch.setenv('HOI_REF_DIR', os.path.join(W0, 'references')); RC.build(HC.make_eq(cell)); CO._EQ.clear()
    for N in (6, 8): CO.write_json(CO.run_path(W0, cell['case_id'], 'HERMES', N), CO.run_record(cell, 'HERMES', N, kind='probe'))
    for N in (4, 8): CO.write_json(CO.run_path(W0, cell['case_id'], 'ARK3', N), CO.run_record(cell, 'ARK3', N, kind='probe'))
    CO._EQ.clear()
    args = ['--root', tmp, '--old-work', W0, '--work', W, '--json-out', os.path.join(tmp, 'json'), '--png-out', os.path.join(tmp, 'png'),
            '--report-out', os.path.join(tmp, 'rep'), '--log', os.path.join(tmp, 'log'), '--job-id', 'toy', '--workers', '1']
    for st in ('seed', 'refs', 'identity', 'arms', 'comparators'): assert GJ.main([st] + args) == 0, st
    idt = CO.read_json(os.path.join(W, 'identity', f"{cell['case_id']}.json"))
    assert idt['fresh_vs_rhem3halves'] and idt['stored_identical'] is True
    keys = set()
    for f in glob.glob(os.path.join(W, 'runs', '*', '*', '*.json')):
        rr = CO.read_json(f); keys |= {k for _, k, _ in rr['ledger'] if not GK.is_alias_key(k) and not k.startswith('nn[')} | {k for _, k, _ in rr['bk_kinds']}
    for M in (64, 128, 256): _fake_table(os.path.join(W, 'prices'), 'F7', M, keys if M == 64 else set())     # other M: only the axpy rows of the slope
    assert GJ.main(['prices'] + args) == 0
    assert GJ.main(['assemble'] + args) == 0
    assert GJ.main(['report'] + args) == 0
    for arm in GC.ARMS:
        fs = glob.glob(os.path.join(tmp, 'json', arm, '*__M64.json')); assert len(fs) == 1, arm
        d = json.load(open(_long(fs[0])))
        assert d['schema'] == 'hermes_1d_rerun_v1' and d['case']['arm'] == arm
        hs = [x for x in d['rows'] if x['scheme'] == 'HERMES']
        assert hs and all(x['priced'] for x in d['rows']), [(x['scheme'], x.get('unpriced_reason')) for x in d['rows'] if not x['priced']]
        for x in d['rows']:
            if x['cost_components_feq']: assert abs(sum(x['cost_components_feq'].values()) - x['cost_feq']) <= 1e-9 * x['cost_feq']
        if arm != GC.STORED_ARM: assert {x['Nt'] for x in hs} == {6, 8} and d['case']['rule_set'] == 'g10-1d'
        if GC.ARMS[arm]['search'] and arm != GC.STORED_ARM:
            assert all(set(x['equal_error_exact']) == {'SSPRK3', 'ARK3'} for x in hs)
    rep = open(_long(os.path.join(tmp, 'rep', 'REPORT.md')), encoding='utf-8').read()
    assert 'Fisher-KPP' in rep and 'Table 2' in rep


def _write_row(rows_dir, cell, scheme, N, scale=1.0):
    """a stored comparator row in the job-1904010 csv format (the columns stage_rows reads), from a fresh run of the rerun code"""
    from HighOrderIntegration.io.naming import physics_label
    from HighOrderIntegration.integrators.base import Counters
    eq, refp = CO.case_eq(cell); r = CO.run_record(cell, scheme, N, kind='probe'); lab = physics_label(eq)
    e = r['err_T_rel_l2']
    row = dict(label=f"{lab}__N{cell['M']}_Nt{N}_t{float(eq.T):g}", scheme=scheme, M=cell['M'], Nt=N, T=float(eq.T),
               err=('inf' if e is None else repr(e * scale)), stable=str(bool(r['stable'])), rejected_regime=str(bool(r['rejected_regime'])),
               fail=r['fail'], wall=r['wall_single'], ref_hash=refp['ref_hash'], node='toy', git_hash='toy')
    row.update({k: r['counters'].get(k, 0) for k in Counters.FIELDS if k in r['counters']})
    d = os.path.join(rows_dir, 'T1'); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{lab}__N{cell['M']}_Nt{N}_t{float(eq.T):g}__{scheme}.csv"), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row)
    return r


def test_stored_rows_as_l2_probes(tmp, monkeypatch):
    import g10_job as GJ
    from HighOrderIntegration.benchmark import refcache as RC
    cell = GC._case(3, 'F7_fisher_kpp', 'fisher_kpp', 'F7', {}, 64, (6, 8), in_rerun=False)
    monkeypatch.setattr(GC, 'all_cells', lambda only=None: [cell]); monkeypatch.setattr(GC, 'check_cells', lambda cells: [])
    monkeypatch.setattr(HC, 'comparators_for', lambda case: ('ARK3', 'SSPRK3')); monkeypatch.setenv('G10_LAPTOP_TEST', '1')
    W = os.path.join(tmp, 'rows_work'); RD = os.path.join(tmp, 'rows_src')
    monkeypatch.setenv('HOI_REF_DIR', os.path.join(W, 'references')); RC.build(HC.make_eq(cell)); CO._EQ.clear()
    good = {N: _write_row(RD, cell, 'ARK3', N) for N in (4, 8, 16)}
    _write_row(RD, cell, 'SSPRK3', 4, scale=1.1)                          # a row that the rerun cannot reproduce
    _write_row(RD, cell, 'SSPRK3', 8, scale=1.1)
    CO._EQ.clear()
    args = ['--root', tmp, '--old-work', os.path.join(tmp, 'none'), '--work', W, '--json-out', os.path.join(tmp, 'rj'), '--png-out', os.path.join(tmp, 'rp'),
            '--report-out', os.path.join(tmp, 'rr'), '--log', os.path.join(tmp, 'rl'), '--job-id', 'toy', '--workers', '1', '--rows-dir', RD]
    assert GJ.main(['rows'] + args) == 0
    lg = CO.read_json(os.path.join(W, 'ROWS_IMPORT_LOG.json'))['cells'][cell['case_id']]['comparators']
    assert lg['ARK3']['imported'] == 3 and lg['SSPRK3']['imported'] == 2
    st = GK.Store(W, cell, 'ARK3', log=lambda *a, **k: None)
    assert all(st.recs[N].get('row_probe') and st.recs[N]['err_T_rel_linf'] is None for N in (4, 8, 16))
    assert st.get(8)['row_probe']                                         # an L2 probe: served as stored
    chk = GK.row_probe_check(st); assert chk['ok'] and chk['N'] == 4 and chk['rel_diff'] == 0.0
    r = st.get(8, need_linf=True); assert not r.get('row_probe') and r['err_T_rel_linf'] is not None and r['replaced_stored_row']['rel_diff'] == 0.0
    t = st.get(16, kind='timed'); assert t['kind'] == 'timed' and not t.get('row_probe')
    st2 = GK.Store(W, cell, 'SSPRK3', log=lambda *a, **k: None)
    chk2 = GK.row_probe_check(st2); assert not chk2['ok'] and not any(v.get('row_probe') for v in st2.recs.values())
    assert glob.glob(os.path.join(W, 'runs', cell['case_id'], 'SSPRK3', '*.rowrejected'))


def _old_spec_cache(eq, RC, RS, spec=None):
    """a reference cache written with the pre-62fea34c spec (or `spec`), as the 20-22 Oct bundle caches are"""
    old = RS.old_style_spec(eq) if spec is None else spec; m0 = RC._meta
    RC._meta = lambda e, _m=m0: dict(_m(e), spec=old) if e is eq else _m(e)
    try: RC.build(eq)
    finally: RC._meta = m0
    return RC.cache_path(eq)


def test_refs_stage_accepts_old_spec_F4_cache(tmp, monkeypatch):
    """job 1906225 (5 Nov): the refs stage copied the bundle's old-spec F4 r5 caches and refcache.install refused them ['spec'].
    The job must install the 30 Oct reference-spec shim (parent and workers) and accept ONLY the default ic/fw spec difference."""
    import g10_job as GJ, g10_refshim as RS
    from HighOrderIntegration.benchmark import refcache as RC
    RS.RefSpecShim.uninstall(); RS.RefSpecShim.uses.clear()
    cell = GC._case(3, 'F4_bistable_r5', 'test_group_1', 'F4', dict(r=5.0, a=1.35, eps=0.04, kappa0=0.04, n_exp=1.0, T=0.05), 64, (16, 32), in_rerun=False)
    src = os.path.join(tmp, 'refsrc'); W = os.path.join(tmp, 'refs_work')
    monkeypatch.setenv('HOI_REF_DIR', src); eq = HC.make_eq(cell); p_src = _old_spec_cache(eq, RC, RS)
    with pytest.raises(RuntimeError, match=r"\['spec'\]"): RC.install(HC.make_eq(cell))      # production refuses it (the failure)
    monkeypatch.setattr(GC, 'all_cells', lambda only=None: [cell]); monkeypatch.setattr(GC, 'check_cells', lambda cells: [])
    monkeypatch.setenv('G10_LAPTOP_TEST', '1')
    args = ['--root', tmp, '--old-work', os.path.join(tmp, 'none'), '--work', W, '--json-out', os.path.join(tmp, 'fj'), '--png-out', os.path.join(tmp, 'fp'),
            '--report-out', os.path.join(tmp, 'fr'), '--log', os.path.join(tmp, 'fl'), '--job-id', 'toy', '--workers', '1', '--ref-src', src]
    try:
        assert GJ.main(['refs'] + args) == 0
        assert RS.RefSpecShim.installed() and GJ._unit.__module__ == 'g10_job'
        p = os.path.join(W, 'references', os.path.basename(p_src)); assert os.path.isfile(p)
        assert RS.RefSpecShim.uses and RS.RefSpecShim.uses[-1]['path'] == p
        assert glob.glob(os.path.join(W, 'ref_spec_shim', 'uses_*.jsonl'))
        # a cache with the CURRENT spec: production check, no shim use
        n0 = len(RS.RefSpecShim.uses); cur = GC._case(3, 'F4_bistable_r5', 'g', 'F4', dict(cell['kw'], T=0.04), 64, (16,), in_rerun=False)
        RC.build(HC.make_eq(cur)); assert RC.install(HC.make_eq(cur)) is not None and len(RS.RefSpecShim.uses) == n0
        # any OTHER spec difference is still refused
        bad = GC._case(3, 'F4_bistable_r5', 'g', 'F4', dict(cell['kw'], T=0.03), 64, (16,), in_rerun=False); eb = HC.make_eq(bad)
        _old_spec_cache(eb, RC, RS, spec=RS.old_style_spec(eb).replace('r=5', 'r=6'))
        with pytest.raises(RuntimeError, match='shim'): RC.install(HC.make_eq(bad))
        # a non-default ic is never shimmed
        nd = GC._case(3, 'F4_bistable_r5', 'g', 'F4', dict(cell['kw'], T=0.02, fw=0.3), 64, (16,), in_rerun=False); en = HC.make_eq(nd)
        assert RS.old_style_spec(en) is None
    finally:
        RS.RefSpecShim.uninstall()


def test_refshim_pins_match_the_tree():
    import g10_refshim as RS, HighOrderIntegration as H
    pkg = os.path.dirname(os.path.abspath(H.__file__)); bad = []
    for rel, want in RS.PINNED_SHA.items():
        b = open(os.path.join(pkg, rel), 'rb').read().replace(b'\r\n', b'\n')
        import hashlib; got = hashlib.sha256(b).hexdigest()
        if got != want: bad.append((rel, got))
    assert not bad, bad
