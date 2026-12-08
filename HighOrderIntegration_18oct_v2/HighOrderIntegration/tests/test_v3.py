"""The ML generation Step1_NoML_Step2_NNcorrection_Step3_NNest end to end on tiny settings in a temporary data/models directory:
one generating run writes every artefact (base and net-in-the-loop); N_3 and N_2 train in PyTorch and load back into the scheme;
the ladder, the adaptive runs, the four summary tables and the figure run; the trained N_2 drives rHEM3 through the v3 loader."""
import os, json, tempfile, numpy as np
from HighOrderIntegration import paths
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import data as D, features as F, models as Mo, train as T, evaluate as E
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.banded import Banded
from HighOrderIntegration.ml.training import splits

TINY = [('F3', dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0), (8, 16)), ('F4', dict(M=32, r=3.0, a=1.45, eps=0.07, kappa0=0.07, n_exp=1.0), (16,)),
        ('F6', dict(M=32, A=1.0, nu=0.5, b=0.5, kappa0=0.05, n_exp=1.0), (8,))]

def test_features_and_models():
    rng = np.random.default_rng(0); n = 16; dup = rng.standard_normal(n); u = 1 + 0.1 * rng.standard_normal(n); un = u + 1e-3 * rng.standard_normal(n)
    ch, s = F.pass_channels(dup, None, u, un, np.ones(n), None, 0.01, 0.1, rate=0.3); assert ch.shape == (9, n) and abs(s - 0.3 * np.abs(dup).max()) < 1e-12 and np.all(ch[1] == 0)
    net = Mo.build('N2', 'dil2t', 9, 1); y = net.infer(ch); assert y.shape == (1, n) and net.macs_per_point() == 9 * 2 * 3 + 2 * 2 * 3 + 2 * 1 * 3
    f, eb, es = F.est_features(rng.standard_normal(n) * 1e-6, 0.01, np.ones(n), 0.1, ewom=0.3); assert f.shape == (9,) and np.all(np.isfinite(f))
    mlp = Mo.build('N3', cin=9); assert isinstance(mlp.infer(f), float)

def test_row_sink_resume_and_widening():
    """R3b: rows are on disk as soon as appended; a row with new keys widens the header and keeps the old rows; a legacy .part folds in"""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'csv', 'rows.csv'); s = E.RowSink(p); s.append(dict(arm='a', label='L1', err=1e-3, rejected_regime=False))
        assert len(E.read_rows(p)) == 1
        s.append(dict(arm='b', label='L1', err=float('inf'), fail='x', extra=np.float64(2.5)))
        r = E.read_rows(p); assert [x['arm'] for x in r] == ['a', 'b'] and r[0]['extra'] is None and r[1]['extra'] == 2.5 and r[1]['err'] == float('inf') and r[0]['rejected_regime'] is False
        with open(p + '.part', 'w') as fh: fh.write('arm,label,err\nc,L2,0.5\na,L1,9\n')
        s2 = E.RowSink(p); assert s2.done() == {('a', 'L1'), ('b', 'L1'), ('c', 'L2')} and not os.path.exists(p + '.part') and len(E.read_rows(p)) == 3
        with open(p, 'a') as fh: fh.write('d,L3,0.1')                                     # a killed write: last line without newline
        s3 = E.RowSink(p); assert ('d', 'L3') not in s3.done() and len(E.read_rows(p)) == 3 and open(p, 'rb').read().endswith(b'\n')
    try: E.check_M([256], 'x'); assert False
    except SystemExit: pass
    assert E.check_M([512, 2048], 'x') == [512, 2048]
    o = E.order_table([dict(family='F', setting='s', arm='a', stable=True, rejected_regime=False, dt=d, err=3.0 * d ** 4) for d in (0.1, 0.05, 0.025)])
    assert abs(o[0]['order'] - 4.0) < 1e-9 and o[0]['n_rungs_used'] == 3
    lim = E.stability_limits([dict(family='F', setting='s', arm='a', stable=s_, rejected_regime=r_, dt=d) for s_, r_, d in ((False, False, 0.2), (True, True, 0.1), (True, False, 0.05))])
    assert lim[0]['stable'] == 2 and lim[0]['unstable'] == 1 and lim[0]['dt_max_stable'] == 0.1 and lim[0]['dt_max_formula'] == 0.05
    assert set(E.parse_arms(E.DEFAULT_ARMS)) == {'base', 'est', 'NE'} and E.parse_arms(E.DEFAULT_ARMS)['NE'][1]['pass_net'] == 'n2_v3'
    st = D._stack([dict(q_in=0.3, x=1.0), dict(x=2.0)], ('x', 'q_in')); assert st['q_in'][0] == 0.3 and np.isnan(st['q_in'][1])
    assert D._complete([{k: 0 for k in D.PASS_KEYS if k != 'q_in'}], D.PASS_KEYS)[1] == 0

def test_train_guards():
    """R3b: non-finite records are dropped and counted; float32 overflow is caught; empty sets raise"""
    assert T._cast32(np.array([1.0, np.nan])) is None and T._cast32(np.array([1e300])) is None and T._cast32(np.array([1.0])).dtype == np.float32
    d = {}; X, Y = T.build_n3([(None, [dict(e_sharp=np.nan, e_bound=1.0)])], dropped=d); assert X.shape == (0, 9) and d.get('nonfinite', 0) == 0
    try: T.fit(Mo.build('N3', cin=9), {}, {}, 1); assert False
    except ValueError: pass
    assert T.resolve_device('cpu') == 'cpu' and T.resolve_device('auto') in ('cpu', 'cuda')

def test_generation_training_evaluation_end_to_end():
    old = (paths.DATA, paths.MODELS)
    with tempfile.TemporaryDirectory() as td:
        paths.DATA = os.path.join(td, 'data'); paths.MODELS = os.path.join(td, 'models')
        try:
            for f, kw, lad in TINY: D.generate_setting(f, kw, lad, 'tiny', verbose=False)
            for f, kw, lad in TINY[:1]: D.generate_setting(f, kw, lad, 'tinyv', verbose=False)
            P = D.load_passes('tiny'); R = D.load_steps('tiny'); c = D.count('tiny')
            assert c['runs'] == 4 and c['finished'] == 4 and len(P) > 50 and sum(len(r) for _, r in R) > 10
            r0 = P[0]; assert all(k in r0 for k in D.PASS_KEYS) and r0['corr'].shape == r0['u'].shape and np.isfinite(r0['t_pass'])
            d0 = [os.path.join(dp, x) for dp, _, fs in os.walk(paths.DATA) for x in fs]; assert any(x.endswith('trace.npz') for x in d0)
            m = json.load(open([x for x in d0 if x.endswith('meta.json')][0])); assert m['finished'] and 'code_hash' in m and 'measured' in m
            T.train_n3('n3_t', 'tiny', 'tinyv', epochs=5, per_run=20, log=open(os.devnull, 'w'), device='cpu')
            T.train_n2('n2_t', 'dil2t', 'tiny', 'tinyv', epochs=3, per_run=8, kmax=4, rate_weight=True, log=open(os.devnull, 'w'))
            for nm, kind in (('n3_t', 'N3'), ('n2_t', 'N2')):
                mf = json.load(open(os.path.join(paths.MODELS, nm, 'manifest.json'))); assert mf['kind'] == kind and mf['framework'] == 'torch' and mf['features_version'] == F.FEATURES_VERSION[kind]
            assert 'band_table' in json.load(open(os.path.join(paths.MODELS, 'n2_t', 'manifest.json')))
            # the in-loop lane with the trained net, then a training with --loop
            for f, kw, lad in TINY[:1]: D.generate_setting(f, kw, lad, 'tiny', net='n2_t', verbose=False); D.generate_setting(f, kw, lad, 'tinyv', net='n2_t', verbose=False)
            assert D.count('tiny_loop')['pass_records'] > 0 and json.load(open([x for x in [os.path.join(dp, y) for dp, _, fs in os.walk(os.path.join(paths.DATA, 'tiny_loop')) for y in fs] if x.endswith('meta.json')][0]))['loop_net']['name'] == 'n2_t'
            T.train_n2('n2_l', 'tiny', 'tiny', 'tinyv', epochs=2, per_run=8, kmax=4, loop=True, log=open(os.devnull, 'w'))
            # the scheme runs with the v3 nets (torch loader) and counts their time
            p = splits.make_equation('F4', TINY[1][1]); h = p.T / 16
            s = REGISTRY['rHEM3-est'](p, backend=Banded, pass_net='n2_t', est_model='n3_t', E1=0.1); assert s._v3_pass and s._v3_est
            u = s.advance(p.u0(), h, p.T, start='ramp'); assert np.all(np.isfinite(u)) and s.c.nMAC > 0 and s.c.t_NN > 0
            # evaluation: ladder + adaptive on one validation parameter set at M=32, the summaries, the figure
            E.settings_for = lambda split, Ms=None, families=None: [('F4', TINY[1][1], (8, 16))]
            rows = os.path.join(td, 'rows.csv'); arms = 'base=rHEM3-base;NE=rHEM3-est:pass_net=n2_t,est_model=n3_t,E1=0.1'
            E.PRICES_REQUIRED = False                                                                  # cost lane: no price tables in this test
            df = E.ladder(rows, arms, 32, verbose=False); assert len(df) == 4 and {r['arm'] for r in df} == {'base', 'NE'}
            BANNED = {'cost', 'cost1d', 'cost3d', 'costm', 'cost_meas', 'cost_wall', 'cost_meas_noNN', 'C_5', 'C_1'}
            assert all(not (BANNED & set(r)) for r in df), [sorted(BANNED & set(r)) for r in df]                          # R3b-3: Cmeas + wall only
            bad = [(r['arm'], r['Nt'], r['Cmeas_olddef'], r['wall'], r['timer_coverage'], r['same_as_instrumented']) for r in df if r['stable'] and not (r['Cmeas_olddef'] > 0 and r['wall'] > 0 and r['timer_coverage'] == 'ok' and r['same_as_instrumented'])]
            assert not bad, bad
            # z2c ruling 2: val is compared with the rHEM3 base arm (err_vs_base, base row 0), never Radau (err empty)
            assert all(r['ref_source'] == 'rHEM3_base' and r['ref_status'] == 'vs_base' and r['err'] is None for r in df)
            assert all(r['err_vs_base'] == 0.0 for r in df if r['arm'] == 'base') and all(np.isfinite(r['err_vs_base']) for r in df if r['arm'] == 'NE')
            assert len(E.ladder(rows, arms, 32, verbose=False)) == 4                                                       # resume: nothing re-run
            dt = E.adaptive(os.path.join(td, 'rows_tol.csv'), arms, 32, tols=(1e-4,), verbose=False); assert len(dt) == 2
            S = E.summarize(rows, os.path.join(td, 'rows_tol.csv'), print_=False, csv_prefix=os.path.join(td, 'csv', 'summary'))
            assert set(S) == {'equal_error', 'pass_limited', 'stability', 'stability_limits', 'order', 'adaptive', 'attribution'} and len(S['order']) == 2 and len(S['stability_limits']) == 2
            assert S['attribution'] and all('err_vs_base' in r for t in S['attribution'].values() for r in t)        # val: no Radau err -> attribution + stability tables
            assert all(os.path.exists(os.path.join(td, 'csv', f'summary_{t}.csv')) for t in ('stability', 'stability_limits', 'order', 'equal_error'))
            E.figure(rows, os.path.join(td, 'fig.png'), rows_tol=os.path.join(td, 'rows_tol.csv')); assert os.path.exists(os.path.join(td, 'fig.png'))
            w = E.figure(rows, 'fig_M32', rows_tol=os.path.join(td, 'rows_tol.csv'), png_dir=os.path.join(td, 'png'), pdf_dir=os.path.join(td, 'pdf'))
            assert w == [os.path.join(td, 'png', 'fig_M32.png'), os.path.join(td, 'pdf', 'fig_M32.pdf')] and all(os.path.exists(x) for x in w)
        finally: paths.DATA, paths.MODELS = old

# ---- R6 (deploy-tree checks): torch stays out of the existing arms; every pass record is complete; rejected steps leave no passes ----
def test_existing_arms_do_not_import_torch():
    """R6: importing rhem3 + registry and building / running the existing arms (no v3 manifest named) never imports torch"""
    import subprocess, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import numpy as np\n"
            "import HighOrderIntegration.integrators.sanaa.rhem3, HighOrderIntegration.integrators.registry\n"
            "from HighOrderIntegration.integrators.registry import REGISTRY\n"
            "from HighOrderIntegration.integrators.linear.banded import Banded\n"
            "from HighOrderIntegration.ml.training import splits\n"
            "a = 'torch' in sys.modules\n"
            "p = splits.make_equation('F4', dict(M=32, r=3.0, a=1.45, eps=0.07, kappa0=0.07, n_exp=1.0))\n"
            "for arm in ('rHEM3', 'rHEM3-base', 'rHEM3-quintic', 'SANAA5-num', 'SANAA5-noML'):\n"
            "    u = REGISTRY[arm](p, backend=Banded).advance(p.u0(), p.T / 8, p.T, start='ramp'); assert np.all(np.isfinite(u)), arm\n"
            "print(a, 'torch' in sys.modules)\n")
    r = subprocess.run([sys.executable, '-I', '-c', code, root], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-2:] == ['False', 'False'], r.stdout

def _pass_run(net=None, Nt=8):
    from HighOrderIntegration.ml.training import splits as _sp
    eq = _sp.make_equation('F3', TINY[0][1]); rec, prec = [], []
    s = REGISTRY['rHEM3'](eq, backend=Banded, record=rec, **({'pass_net': net} if net else {}))
    s.opts.update(D.BASE_OPTS, record_passes=prec, pass_tight=1e-12)
    u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp'); assert np.all(np.isfinite(u)); return s, rec, prec

def test_pass_records_complete_with_and_without_v3_net():
    """R6: every pass record rhem3 emits carries all data.PASS_KEYS, with no net and with a v3 (torch) N_2 in the loop
    (a synthetic zero-output N_2 saved by the package's own save_net: the v3 loader, feature build and record path run)"""
    import torch
    s, rec, prec = _pass_run()
    assert len(prec) > 0 and all(all(k in q for k in D.PASS_KEYS) for q in prec) and getattr(s, 'n_pass_incomplete', 0) == 0
    old = paths.MODELS
    with tempfile.TemporaryDirectory() as td:
        paths.MODELS = os.path.join(td, 'models')
        try:
            net = Mo.build('N2', 'dil2t', 9, 1)
            with torch.no_grad():
                for prm in net.parameters(): prm.zero_()
            Mo.save_net('n2_zero', net, dict(kind='N2', arch='dil2t', cin=9, cout=1, macs_per_point=net.macs_per_point(), consts=None,
                                             features_version=F.FEATURES_VERSION['N2']))
            s, rec, prec = _pass_run('n2_zero')
            assert s._v3_pass and s.c.nNN > 0 and s.c.t_NN > 0
            assert len(prec) > 0 and all(all(k in q for k in D.PASS_KEYS) for q in prec) and getattr(s, 'n_pass_incomplete', 0) == 0
            assert {round(q['t_step'], 12) for q in prec} <= {round(r['t'], 12) for r in rec}
        finally: paths.MODELS = old

def test_rejected_step_passes_do_not_leak():
    """R6 (R3a fix, RHEM3.step): steep Burgers M=128 Nt=8 - every constant step is rejected (5 sub-step fallbacks); with
    record_passes on and no pass_tight, the passes of those steps were left behind (5 before the fix), now 0, matching the
    0 step records"""
    from HighOrderIntegration.equations import FAMILIES
    eq = FAMILIES['F3'](case='steep', kappa0=0.1, amp=0.95); rec, prec = [], []
    s = REGISTRY['rHEM3'](eq, backend=Banded, record=rec); s.opts.update(D.BASE_OPTS, record_passes=prec, pass_tight=None)
    s.advance(eq.u0(), eq.T / 8, eq.T, start='ramp')
    assert s.c.nsubfb == 5 and len(rec) == 0 and len(prec) == 0

# ---------------------------------------------------------------- round 2 (lane A, 21 Oct): T1hiM / T5hiM, the 256 gate, compare
def test_hiM_groups():
    """T1hiM / T5hiM = the T1 / T5 physics exactly, at M = 512, 1024, 2048, on the campaign ladder; leak audit stays clean"""
    T = splits.test_settings()
    for g in ('T1', 'T5'):
        base = {(f, json.dumps({k: v for k, v in kw.items() if k != 'M'}, sort_keys=True)) for f, kw, _ in T[g]}
        hi = T[g + 'hiM']; phys = {(f, json.dumps({k: v for k, v in kw.items() if k != 'M'}, sort_keys=True)) for f, kw, _ in hi}
        assert phys == base and {kw['M'] for _, kw, _ in hi} == {512, 1024, 2048} and len(hi) == 3 * len(base)
        assert all(lad == splits.CAMPAIGN_LADDER for _, _, lad in hi)
    from HighOrderIntegration.ml.validation.leak_audit import audit
    assert audit(verbose=False) == []
    assert [len(E.group_settings(g, M)) for g in ('T1hiM', 'T5hiM') for M in (512, 2048)] == [len(T['T1']) // 2] * 2 + [len(T['T5']) // 2] * 2
    assert {kw['M'] for _, kw, _ in E.group_settings('T1', 256)} == {256}
    from HighOrderIntegration.benchmark.group import campaign_ladder
    assert E.campaign_items('T1hiM', splits.CAMPAIGN_LADDER)[0] == tuple(campaign_ladder()) and E.campaign_items('val', (4, 6))[1] is None

def test_resolution_gate_256():
    """CLI: 256 refused without the flag, 128 refused even with it, val (and T1hiM) refused at 256; T1 / T5 only at 256"""
    def refused(argv):
        try: E.main(argv)
        except SystemExit: return True
        return False
    assert refused(['ladder', 'x.csv', '--M', '256'])                                               # val, no flag
    assert refused(['ladder', 'x.csv', '--M', '256', '--group', 'T1'])                              # T1, no flag
    assert refused(['ladder', 'x.csv', '--M', '128', '--group', 'T1', '--allow-resolution-check-256'])
    assert refused(['ladder', 'x.csv', '--M', '256', '--allow-resolution-check-256'])               # val at 256
    assert refused(['adaptive', 'x.csv', '--M', '256', '--group', 'T1hiM', '--allow-resolution-check-256'])
    assert refused(['compare', 'x.csv', '--M', '512', '--group', 'T5', '--comparators', 'd'])         # T5 only at 256
    assert refused(['ladder', 'x.csv', '--M', '512', '--group', 'T3'])                              # not a contract group
    assert E.check_group_M('T1', 256, True) == 256 and E.check_group_M('T5', 256, True) == 256
    assert E.check_group_M('T1hiM', 2048) == 2048 and E.check_group_M('val', 512) == 512 and E.M_MIN == 512

def test_compare_synthetic(monkeypatch):
    """compare joins arm rows with comparator rows written in the benchmark/group.py format (one CSV per (label, scheme))"""
    from HighOrderIntegration.io.records import write_row
    from HighOrderIntegration.io.naming import run_label
    st = ('F3', dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0)); eq = splits.make_equation(*st)
    monkeypatch.setattr(E, 'group_settings', lambda g, M, fam=None, mode='ladder': [(st[0], st[1], splits.CAMPAIGN_LADDER)] if M == 32 else [])
    with tempfile.TemporaryDirectory() as td:
        arms = os.path.join(td, 'csv', 'arms.csv'); sink = E.RowSink(arms); cdir = os.path.join(td, 'rows')
        for Nt in (4, 8, 16, 32):
            dt = eq.T / Nt
            sink.append(dict(arm='base', scheme_name='rHEM3-base', label=run_label(eq, Nt=Nt), family='F3', M=32, Nt=Nt, dt=dt, err=1e-1 * dt ** 3, stable=True,
                             rejected_regime=False, Cmeas=100.0 * Nt, wall=0.01 * Nt))
            base = dict(label=run_label(eq, Nt=Nt), family='F3', M=32, scheme='ARK3', N=Nt, Nt=Nt, dt=dt, err=1e-1 * dt ** 3 * 4, stable=True, rejected_regime=False,
                        nf=10 * Nt, t_f=1e-3 * Nt, nS=4 * Nt, nlin=2 * Nt, nSJ=0, t_S=6e-4 * Nt, nphi=0, t_phi=0.0, nJ=0, nft=0, nL=0, nNN=0, nfeat=0, nfft=0, nrfft=0,
                        wall=0.02 * Nt, node='cmpnode', threads_omp='1')
            write_row(os.path.join(cdir, f"{base['label']}__ARK3.csv"), base)
            bad = dict(base, scheme='ETDRK4', nJ=Nt)                                                    # J counted, no t_J column -> NaN
            write_row(os.path.join(cdir, f"{base['label']}__ETDRK4.csv"), bad)
        write_row(os.path.join(cdir, 'other__N64_Nt4_t1__ARK3.csv'), dict(label='other__N64_Nt4_t1', M=64, Nt=4, scheme='ARK3', err=0.1))   # other M: ignored
        pre = os.path.join(td, 'csv', 'cmp_T1hiM_M32'); png = os.path.join(td, 'png'); pdf = os.path.join(td, 'pdf')
        t = E.compare(arms, 'T1hiM', 32, cdir, pre, png, pdf, print_=False)
        cells = t['cells']; assert len(cells) == 12 and {c['method'] for c in cells} == {'base', 'ARK3', 'ETDRK4'}
        ark = [c for c in cells if c['method'] == 'ARK3']
        assert all(abs(c['Cmeas_olddef'] - 16 * c['Nt']) < 1e-9 and np.isnan(c['Cmeas']) for c in ark)   # cost lane: old rows = old definition          # (t_f + t_S) / tau_f = (1e-3 + 6e-4) Nt / 1e-4
        assert all(np.isnan(c['Cmeas_olddef']) and 't_J' in c['Cmeas_olddef_source'] for c in cells if c['method'] == 'ETDRK4')
        o = {r['method']: r for r in t['order']}; assert abs(o['base']['order'] - 3) < 1e-9 and abs(o['ARK3']['order'] - 3) < 1e-9
        assert {r['method']: r['stable'] for r in t['stability_limits']} == {'base': 4, 'ARK3': 4, 'ETDRK4': 4}
        ee = {r['comparator']: r for r in t['equal_error'] if r['arm'] == 'base'}
        # arm at the comparator error e_c(Nt) = 4 e_b(Nt) = e_b(Nt / 4^(1/3)): wall_arm = 0.01 Nt / 4^(1/3) vs 0.02 Nt
        assert abs(ee['ARK3']['wall_ratio_arm_over_comp'] - 0.5 / 4 ** (1 / 3)) < 1e-9 and np.isnan(ee['ETDRK4']['Cmeas_ratio_arm_over_comp'])
        assert ee['ARK3']['wall_rungs_used'] == 3                                                       # e_c of the Nt=4 rung is outside the arm's range
        for n in ('cells', 'order', 'stability_limits', 'equal_error'): assert os.path.exists(f'{pre}_{n}.csv')
        lab = run_label(eq, Nt=1); stem = 'cost_v1_F3__' + lab[:lab.rfind('_Nt')] + lab[lab.rfind('_t'):] + '__N32'   # fullT_plots: the comparator-plot naming
        fig_root = os.path.join(td, 'cost_v1', 'cmp_T1hiM_M32')
        assert os.listdir(os.path.join(fig_root, 'png')) == [stem + '.png'] and os.listdir(os.path.join(fig_root, 'pdf')) == [stem + '.pdf']
        assert all(c['wall_def'] for c in cells)
