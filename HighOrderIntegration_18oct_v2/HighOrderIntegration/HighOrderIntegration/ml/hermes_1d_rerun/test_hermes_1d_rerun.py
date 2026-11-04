"""test_hermes_1d_rerun.py -- laptop toys (seconds, M = 64) on the real modules (the package on PYTHONPATH). NOT run by the job.
  HERMES_TEST_TMP=<dir> python -m pytest -q test_hermes_1d_rerun.py     (artefacts under that dir; the tests delete them)"""
import os, sys, json, math, shutil, inspect, glob, csv, textwrap
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import hermes_cases as HC, hermes_core as CO, hermes_scheme as HS


def _long(p):
    p = os.path.abspath(p)
    return ('\\\\?\\' + p) if os.name == 'nt' and not p.startswith('\\\\?\\') else p


@pytest.fixture(scope='module')
def tmp():
    base = os.environ.get('HERMES_TEST_TMP') or os.path.join(HERE, '_hermes_test_tmp')
    d = _long(os.path.join(base, 'hermes_t')); os.makedirs(d, exist_ok=True)
    old = os.environ.get('HOI_REF_DIR'); os.environ['HOI_REF_DIR'] = os.path.join(d, 'references')
    yield d
    if old is None: os.environ.pop('HOI_REF_DIR', None)
    else: os.environ['HOI_REF_DIR'] = old
    shutil.rmtree(d, ignore_errors=True)


def toy(fam='F1', M=64, ladder=(8, 16), **kw):
    base = dict(F1=dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=1.0), F3=dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.1, n_exp=0.0))[fam]
    base.update(kw); base['M'] = M
    return dict(case_id=f'toy_{fam}__M{M}', key=f'toy_{fam}', part=1, group_words='test_group_1', family=fam, kw=base, M=M,
                ladder=tuple(ladder), setting=json.dumps(base, sort_keys=True))


@pytest.fixture(scope='module')
def refs(tmp):
    from HighOrderIntegration.benchmark import refcache as RC
    out = {}
    for c in (toy('F1'), toy('F3')):
        RC.build(HC.make_eq(c)); out[c['family']] = c
    return out


# ---------------------------------------------------------------- the halves port: one line differs from RHEM2._step_body
def test_step_body_is_rhem2_with_halves_only():
    from HighOrderIntegration.integrators.sanaa import rhem2
    a = textwrap.dedent(inspect.getsource(rhem2.RHEM2._step_body)).splitlines()
    b = textwrap.dedent(inspect.getsource(HS.RHEM3Halves._step_body)).splitlines()
    norm = lambda s: s.replace('_R2._V', '_V').replace('_R2._admissible', '_admissible').replace('from HighOrderIntegration.benchmark.run_metrics', 'from ...benchmark.run_metrics').strip()
    a = [norm(x) for x in a if not x.strip().startswith(('"""', 'the macro-step', 'stays uniform', 'changing the', 'the production step'))]
    b = [norm(x) for x in b if not x.strip().startswith('"""')]
    a = [x for x in a if x]; b = [x for x in b if x and x not in ('self._in_fb = True', 'self._in_fb = False')]
    da = [x for x in a if x not in b]; db = [x for x in b if x not in a]
    assert da == ['for hh in (h / 16, h / 16, h / 8, h / 4, h / 2):'], da
    assert db == ['for hh in tuple(f * h for f in HALVES):'], db
    assert HS.HALVES == (0.5, 0.5)


def test_hermes_defaults_are_base_g7():
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.integrators.sanaa.rhem3 import RULES_G7
    HS.register(); c = toy()
    s = REGISTRY['HERMES'](HC.make_eq(c))
    assert s.rules_v == RULES_G7 and s.opts.get('stop_bound') == 'exact' and abs(s._picard_rate - 0.98) < 1e-15
    assert type(s).__name__.startswith('RHEM')      # evaluate._attach_trace traces RHEM* only (q_map)


def test_hermes_equals_base_without_fallback(refs):
    c = refs['F1']
    a, _ = CO._one(c, 'HERMES', 16); b, _ = CO._one(c, 'rHEM3-base', 16)
    assert a['counters']['nsubfb'] == 0
    assert a['err_T_rel_l2'] == b['err_T_rel_l2'] and a['counters'] == b['counters'] and a['ledger'] == b['ledger']


def test_halves_fallback_fires_and_is_counted(refs):
    c = refs['F3']; hit = None
    for Nt in (4, 5, 6, 8):
        r, _ = CO._one(c, 'HERMES', Nt)
        if r['counters']['nsubfb'] > 0: hit = (Nt, r); break
    if hit is None: pytest.skip('no fallback at these coarse toy rungs')
    Nt, r = hit; base, _ = CO._one(c, 'rHEM3-base', Nt)
    nfb = r['counters']['nsubfb']
    assert base['counters']['nsubfb'] == nfb                          # the same steps are rejected (the attempt is identical)
    # pieces: start ramp substeps + 2 per redone step (halves) against + 5 per redone step (ramp)
    assert r['counters']['nrampsteps'] - base['counters']['nrampsteps'] == (2 - 5) * nfb or r['counters']['nstarthalve'] != base['counters']['nstarthalve']
    assert r['max_halving_depth_fallback'] <= HS.MAX_DEPTH


def test_records_and_einv_counts(refs):
    c = refs['F1']; r = CO.run_record(c, 'HERMES', 8, kind='timed')
    assert r['wall_rule'].startswith('warmup1_median3') and len(r['wall_reps']) == 3 and r['repeats_identical']
    assert r['q_map'] is None or r['q_map'] >= 0
    assert math.isfinite(r['err_T_rel_l2']) and r['err_T_rel_linf'] >= 0
    tot = CO._cnt(r['ledger'])
    nr = sum(n for (_, k), n in tot.items() if k.startswith('gbtrs[') and k.endswith(',r]'))
    nc = sum(n for (_, k), n in tot.items() if k.startswith('gbtrs[') and k.endswith(',c]'))
    assert nr == nc > 0                                                # one E^-1 action = 1 real + 1 complex solve
    assert r['counters']['nS'] == 3 * nc, (r['counters']['nS'], nc)     # nS: 1 per real pole + 2 per complex pair, per action
    est = [k for kind, k, n in r['bk_kinds'] if kind == 'est']
    assert est, 'no est-kind bookkeeping charge: F1 (count the estimates) would be a no-op'


def _fake_table(pd, fam, M, keys):
    os.makedirs(os.path.join(pd, 'csv'), exist_ok=True); os.makedirs(os.path.join(pd, 'json'), exist_ok=True)
    from HighOrderIntegration.benchmark import prices as PZ
    p = os.path.join(pd, 'csv', f'prices_{fam}_M{M}.csv')
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(PZ.COLUMNS)); w.writeheader()
        for i, k in enumerate(sorted(set(keys) | {'f'})):
            v = 1e-6 * (1 + (i % 7)); w.writerow(dict(key=k, median_s=v, min_s=v, max_s=v, q25_s=v, q75_s=v, K_per_batch=1, n_trials=1, n_warm=0, node='toy', warning=''))
    with open(os.path.join(pd, 'json', f'prices_{fam}_M{M}.json'), 'w') as fh: json.dump(dict(provenance=dict(h=0.001, state='u0')), fh)
    return p


def test_price_identity_against_production(refs, tmp):
    """rule 3: cost_feq - est_counted + C_start == the production Cmeas (group.ledger_cost_fields) of the same counts and table"""
    from HighOrderIntegration.benchmark import group as BG, ledger as LG
    c = refs['F1']
    for sch in ('HERMES', 'ARK3'):
        r, _ = CO._one(c, sch, 8)
        keys = {k for _, k, _ in r['ledger']}
        pd = os.path.join(tmp, f'prices_{sch}'); _fake_table(pd, 'F1', 64, keys)
        prices = LG.load_prices('F1', 64, pd)
        pr = CO.price_record(CO.jsafe_back(r), prices)
        out = BG.ledger_cost_fields(CO._cnt(r['ledger']), 'F1', 64, 1.0, 'toy', os.path.join(tmp, 'side'), price_dir=pd,
                                    bk_kinds=CO._cnt(r['bk_kinds']))
        lhs = pr['cost_feq'] - pr['C_est_counted_feq'] + pr['C_start_feq']
        assert abs(lhs - out['Cmeas']) <= 1e-9 * out['Cmeas'], (sch, lhs, out['Cmeas'])
        assert abs(sum(pr['cost_components_feq'].values()) - pr['cost_feq']) <= 1e-9 * pr['cost_feq']
        assert set(pr['cost_components_feq']) <= set(CO.ALLOWED_COMPONENTS)
        if sch == 'HERMES':
            assert pr['C_est_counted_feq'] > 0 and pr['C_start_feq'] > 0
            assert abs(pr['C_est_counted_feq'] + pr['C_est_norms_excluded_feq'] + pr['C_est_start_feq'] - out['C_bk_est']) <= 1e-9 * out['C_bk_est']


# ---------------------------------------------------------------- the exact search (pure)
def _fake(errs):
    return {N: dict(stable=math.isfinite(e), rejected_regime=False, err_T_rel_l2=(e if math.isfinite(e) else None), err_T_rel_linf=e) for N, e in errs.items()}


def test_exact_nstar_monotone():
    f = lambda N: 1.0 / N ** 3
    known = _fake({N: f(N) for N in (4, 8, 16, 32, 64)}); calls = []
    def get(N): calls.append(N); return _fake({N: f(N)})[N]
    e = f(23) * 1.0000001
    out = CO.exact_nstar(get, known, e, 'l2', 64)
    assert out['status'] == 'exact' and out['N_star'] == 23 and out['N_star_minus_1'] == 22 and not out['flags']
    assert len(calls) <= 8


def test_exact_nstar_unstable_coarse_and_not_reached():
    f = lambda N: (math.inf if N < 10 else 1.0 / N ** 3)
    known = _fake({N: f(N) for N in (4, 8, 16)}); get = lambda N: _fake({N: f(N)})[N]
    out = CO.exact_nstar(get, known, f(11), 'l2', 16)
    assert out['N_star'] == 11 and out['N_star_minus_1'] == 10
    out = CO.exact_nstar(get, known, f(10), 'l2', 16)
    assert out['N_star'] == 10 and out['N_star_minus_1'] == 9
    assert CO.exact_nstar(get, known, 1e-12, 'l2', 16)['status'] == 'not_reached'


def test_exact_nstar_nonmonotone_flag():
    errs = {4: 1.0, 8: 0.001, 16: 0.01, 32: 1e-4}
    known = _fake(errs); get = lambda N: _fake({N: (0.5 if N < 8 else 0.001)})[N]
    out = CO.exact_nstar(get, known, 0.002, 'l2', 32)
    assert out['N_star'] == 5 or out['N_star'] <= 8
    assert any('nonmonotone' in f for f in out['flags'])


def test_floor_never_probed_below_nmin():
    calls = []
    known = _fake({4: 1e-6, 8: 1e-8}); get = lambda N: calls.append(N) or _fake({N: 1e-7})[N]
    out = CO.exact_nstar(get, known, 1e-5, 'l2', 8)
    assert out['status'] == 'meets_at_ladder_floor' and out['N_star'] == 4 and out['N_star_minus_1'] is None and not calls
    n, fl = CO.stability_limit(get, known, 8)
    assert n == 4 and fl and not calls


def test_stability_limit():
    f = lambda N: (math.inf if N < 37 else 1e-3)
    known = _fake({N: f(N) for N in (4, 8, 16, 32, 64)}); get = lambda N: _fake({N: f(N)})[N]
    n, fl = CO.stability_limit(get, known, 64)
    assert n == 37 and not fl


# ---------------------------------------------------------------- end to end (toy job, 2 rungs, 2 comparators) + schema + plots
def test_toy_job_end_to_end(refs, tmp, monkeypatch):
    import hermes_job as HJ
    c = dict(refs['F1'])
    monkeypatch.setattr(HC, 'all_cases', lambda only=None: [c])
    monkeypatch.setattr(HC, 'comparators_for', lambda case: ('SSPRK3', 'ARK3'))
    monkeypatch.setattr(HC, 'check_cases', lambda cases: [])
    monkeypatch.setattr(CO, 'NMAX_EXPLICIT', 2 ** 9); monkeypatch.setattr(CO, 'NMAX_IMPLICIT', 2 ** 8)
    monkeypatch.setattr(CO, 'WALL_REPEATS', 1)
    W = os.path.join(tmp, 'work'); J = os.path.join(tmp, 'json'); P = os.path.join(tmp, 'png'); L = os.path.join(tmp, 'log')
    # the toy references are where the job will look (its own folder)
    os.makedirs(os.path.join(W, 'references'), exist_ok=True)
    for f in glob.glob(os.path.join(os.environ['HOI_REF_DIR'], '*.pkl')): shutil.copyfile(f, os.path.join(W, 'references', os.path.basename(f)))
    plots = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'benchmark', 'hermes_1d_rerun_plots', 'hermes_plots.py')
    args = ['--root', tmp, '--work', W, '--json-out', J, '--png-out', P, '--log', L, '--job-id', 'toy', '--workers', '1', '--plots-script', plots]
    old_ref = os.environ['HOI_REF_DIR']; monkeypatch.setenv('HERMES_ALLOW_UNPINNED', '1')
    try:
        for st in ('refs', 'hermes', 'comparators'): assert HJ.main([st] + args) == 0, st
        # prices: a fake table holding every key the runs charged (measuring a real one takes minutes)
        keys = set()
        for f in glob.glob(os.path.join(W, 'runs', '*', '*', '*.json')):
            r = CO.read_json(f); keys |= {k for _, k, _ in r['ledger']} | {k for _, k, _ in r['bk_kinds']}
        _fake_table(os.path.join(W, 'prices'), 'F1', 64, keys)
        assert HJ.main(['prices'] + args) == 0
        assert HJ.main(['assemble'] + args) == 0
    finally:
        os.environ['HOI_REF_DIR'] = old_ref
    fs = [f for f in glob.glob(os.path.join(J, '*__M64.json'))]; assert len(fs) == 1
    d = json.load(open(fs[0]))
    assert d['schema'] == 'hermes_1d_rerun_v1'
    for k in ('case_stem', 'M_grid', 'test_group', 'family', 'setting', 'title_tex', 'title_tex_all_M', 'T', 'h_rk3', 'scheme_rules',
              'cost_convention', 'job_id'):
        assert k in d['case'], k
    req = ('scheme', 'Nt', 'dt', 'dt_over_h_rk3', 'err_T_rel_l2', 'err_T_rel_linf', 'cost_feq', 'cost_components_feq', 'bookkeeping_excluded_feq',
           'counts', 'wall_s', 'status', 'stable', 'rejected_regime')
    hs = [r for r in d['rows'] if r['scheme'] == 'HERMES']; assert {r['Nt'] for r in hs} == set(c['ladder'])
    for r in d['rows']:
        for k in req: assert k in r, (r['scheme'], k)
        assert r['status'] in ('ok', 'rejected_regime', 'unstable', 'failed', 'not_run')
        if r['cost_feq'] is not None and r['cost_components_feq']:
            assert abs(sum(r['cost_components_feq'].values()) - r['cost_feq']) <= 1e-9 * r['cost_feq']
    for r in hs:
        for k in ('steps_main', 'passes_total', 'passes_start', 'substep_fallbacks', 'pass_cap_rejects'): assert isinstance(r['counts'][k], int), k
        assert 'q_map' in r and 'equal_error_exact' in r
        ee = r['equal_error_exact']['ARK3']['l2']
        if ee['status'] == 'exact':
            cmp_ = {x['Nt']: x for x in d['rows'] if x['scheme'] == 'ARK3'}
            assert cmp_[ee['N_star']]['err_T_rel_l2'] <= r['err_T_rel_l2'] < cmp_[ee['N_star_minus_1']]['err_T_rel_l2']
            assert cmp_[ee['N_star']]['run_kind'] == 'timed' and cmp_[ee['N_star_minus_1']]['run_kind'] == 'timed'
    assert d['case']['h_rk3'] is not None and d['case']['h_rk3'] > 0
    if os.path.isfile(plots):
        rc = HJ.main(['plots'] + args)
        assert rc == 0, 'the plotting agent\'s script refused the toy JSON'
