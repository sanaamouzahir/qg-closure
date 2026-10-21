"""tests for benchmark/nnpred_nnest_runs.py (the pool driver) and benchmark/perf_plots.py, on synthetic data only (no time stepping)."""
import os, sys, csv, json, math, time, tempfile
import numpy as np
import pytest
from HighOrderIntegration.benchmark import nnpred_nnest_runs as D
from HighOrderIntegration.benchmark import perf_plots as PP
from HighOrderIntegration.benchmark.step_profile import measured_cost
from HighOrderIntegration import paths

# ------------------------------------------------------------------ pool ---------------------------------------------------
def test_pool_runs_in_parallel_and_survives_failures(tmp_path):
    py = sys.executable
    tasks = [D.Task(f'sleep{k}', [py, '-c', 'import time, os; time.sleep(0.6); print(os.environ["OMP_NUM_THREADS"], os.environ.get("X", ""))'], env={'X': str(k)}, size=k) for k in range(6)]
    tasks.append(D.Task('boom', [py, '-c', 'import sys; sys.exit(3)']))
    tasks.append(D.Task('missing_exe', ['/no/such/python_exe']))
    t0 = time.time(); res = D.run_pool(tasks, 8, str(tmp_path), echo=lambda *a, **k: None); wall = time.time() - t0
    assert len(res) == 8
    rc = {t.name: r for t, r, _, _ in res}
    assert rc['boom'] == 3 and rc['missing_exe'] == -999 and all(rc[f'sleep{k}'] == 0 for k in range(6))
    assert wall < 6 * 0.6, f'not parallel: {wall:.2f} s'
    log = open(tmp_path / 'sleep4.log').read()
    assert '1 4' in log                                     # threads forced to 1, the task's own env applied
    assert os.path.exists(tmp_path / 'missing_exe.log')

def test_pool_size_one_is_serial(tmp_path):
    py = sys.executable
    tasks = [D.Task(f't{k}', [py, '-c', 'import time; time.sleep(0.3)']) for k in range(3)]
    t0 = time.time(); D.run_pool(tasks, 1, str(tmp_path), echo=lambda *a, **k: None)
    assert time.time() - t0 >= 0.85

def test_arm_and_group_parsing():
    assert D._arms(None) == ['SANAA5-ML-v2', 'rHEM3-samenode']
    assert D._arms('SANAA5-ML-v2:mlEst,mlPred') == ['SANAA5-ML-v2', 'SANAA5-mlEst-v2', 'SANAA5-mlPred']
    assert D._groups('T1:T7') == ['T1', 'T7']
    with pytest.raises(SystemExit): D._arms('bogus')
    with pytest.raises(SystemExit): D._groups('T9')

def test_arm_keys_exist_in_registry():
    from HighOrderIntegration.integrators.registry import REGISTRY
    for a in set(D.ARM_ALIASES.values()): assert a in REGISTRY or D.ALIAS[a] in REGISTRY
    for s in D.COMP: assert s in REGISTRY

def test_profile_complete(tmp_path):
    p = tmp_path / 'x.csv'
    assert not D.profile_complete(str(p))
    def w(st):
        with open(p, 'w', newline='') as fh:
            c = csv.writer(fh); c.writerow(['Nt', 'status']); c.writerows([[4, 'ok'], [8, st]])
    w('ok'); assert D.profile_complete(str(p))
    w('skipped: unstable rung (q_loc>=1)'); assert D.profile_complete(str(p))
    w('failed: ValueError: x'); assert not D.profile_complete(str(p))
    w('skipped: nets absent (FileNotFoundError)'); assert not D.profile_complete(str(p))

# ------------------------------------------------------------------ synthetic rows + profiles --------------------------------
PHYS = 'F1_heater_S50_tau0.05_w0.4_kappa1T3_diff2_arith_Lexact'
PARAMS = json.dumps({'S': 50.0, 'tau': 0.05, 'w': 0.4, 'kappa': [1.0, 3.0]})
ORDER = {'ARK3': 3, 'SANAA5-ML-v2': 5, 'rHEM3': 4}
START = dict(nf_start=10, nft_start=0, nJ_start=4, nL_start=8, nS_start=6, nphi_start=0, nNN_start=2, nMAC_start=0, nfft_start=0, nrfft_start=0, nfeat_start=0)
PER_STEP = dict(nf=3.0, nft=0.0, nJ=2.0, nL=5.0, nS=3.0, nphi=0.0, nNN=1.0, nfeat=0.0, nfft=0.0, nrfft=0.0, nSJ=0.0, nlin=0.0)
US = dict(f=10.0, ft=float('nan'), J=12.0, L=4.0, S=30.0, phi=float('nan'), NN=50.0)

def _row(scheme, M, Nt, T=0.3):
    dt = T / Nt; err = 2.0 * dt ** ORDER[scheme] * (1 + M / 1024)
    r = dict(label=f'{PHYS}__N{M}_Nt{Nt}_t{T:g}', family='F1', scheme=scheme, M=M, n=M, N=Nt, Nt=Nt, dt=dt, T=T, err=err,
             stable=True, rejected_regime=False, reason='', params=PARAMS, nsteps=Nt - 1, nrej=0, wall=1e-3 * Nt * M / 128,
             cost=10.0 * Nt, cost1d=6.0 * Nt, ref_floor=1e-11, sigma=1e3 * (M / 128) ** 2, dt_cap='', q_loc=0.1,
             git_hash='1234e567', node='n1', w_J=1.1, w_L=0.4, r_heat=3.0, w_phi=float('nan'), w_NN=5.0, w_fft=float('nan'), w_feat=float('nan'), w_ft_meas=float('nan'))
    r.update(START); return r

def _profile_line(scheme, M, Nt, T=0.3):
    counts = dict(PER_STEP); pc = {k: US[k] * 1e-6 for k in US}
    full = {k: pc.get(k, float('nan')) for k in ('f', 'ft', 'J', 'L', 'S', 'phi', 'NN', 'SJ', 'lin', 'feat', 'fft')}
    C = measured_cost(counts, full)
    l = dict(group='G', physics=PHYS, M=M, n=M, T=T, scheme=scheme, Nt=Nt, dt=T / Nt, status='ok', Cmeas=C, profiler_sha='abc123def456', commit='1234e567',
             t_extra_ms=json.dumps(dict(SJ=0.0, lin=0.0, feat=0.0, fft=0.0)))
    for k, v in US.items(): l[f'us_per_{k}'] = v
    l.update(PER_STEP); return l

def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True); keys = list(rows[0])
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]

@pytest.fixture
def synth(tmp_path):
    saved = paths.RESULTS; paths.RESULTS = str(tmp_path)
    g = 'T3sweep'
    try:
        for sch in ORDER:
            for M in (128, 256, 512):
                prof = []
                for Nt in (4, 8, 16, 32, 64, 128, 256):
                    r = _row(sch, M, Nt); _write(os.path.join(paths.rows_dir(g), f"{r['label']}__{sch}.csv"), [r])
                    if not (sch == 'rHEM3' and Nt == 4): prof.append(_profile_line(sch, M, Nt))   # one rung without a profile line
                _write(os.path.join(paths.results_dir('testing', 'csv', 'step_profile', g), f'{PHYS}__N{M}__{sch}.csv'), prof)
                lp = os.path.join(paths.results_dir('testing', 'json', 'limits', g), f'{PHYS}__N{M}__{sch}.json'); os.makedirs(os.path.dirname(lp), exist_ok=True)
                json.dump(dict(scheme=sch, dt_max=0.3 / 4 / (M / 128), capped=False, label=f'{PHYS}__N{M}_t0.3'), open(lp, 'w'))
        yield g, tmp_path
    finally: paths.RESULTS = saved

def test_measured_total_is_step_times_n_plus_start():
    r = _row('ARK3', 128, 64); l = _profile_line('ARK3', 128, 64)
    meas, cs, n, c0, src, note, _ = PP.measured_total(r, l)
    step = (3 * 10 + 2 * 12 + 5 * 4 + 3 * 30 + 1 * 50) / 10.0
    start = (10 * 10 + 4 * 12 + 8 * 4 + 6 * 30 + 2 * 50) / 10.0
    assert math.isclose(cs, step) and n == 63 and math.isclose(c0, start) and src == 'profile'
    assert math.isclose(meas, step * 63 + start)

def test_start_uses_row_weight_when_profile_lacks_a_primitive():
    r = _row('ARK3', 128, 64); l = _profile_line('ARK3', 128, 64); l['us_per_NN'] = float('nan')
    c0, src, _ = PP.start_cost(r, l)
    assert src == 'profile+row' and math.isclose(c0, (10 * 10 + 4 * 12 + 8 * 4 + 6 * 30) / 10.0 + 2 * 5.0)

def test_no_profile_line_gives_nan_never_a_fallback():
    meas, *_, note, _tot = PP.measured_total(_row('ARK3', 128, 64), None)
    assert math.isnan(meas) and note == 'no profile line'
    l = _profile_line('ARK3', 128, 64); l['status'] = 'failed: X'
    assert math.isnan(PP.measured_total(_row('ARK3', 128, 64), l)[0])

def test_adaptive_prices_rejected_steps_no_start():
    r = _row('ARK3', 128, 64); r.update(Nt=0, tol=1e-6, nsteps=40, nrej=5); l = _profile_line('ARK3', 128, 64)
    r.update(nf=3 * 45, nft=0, nJ=2 * 45, nL=5 * 45, nS=3 * 45, nSJ=0, nlin=0, nphi=0, nNN=45, nfeat=0, nfft=0, nrfft=0)
    meas, cs, n, c0, src, note, tot = PP.measured_total(r, l)
    assert n == 45 and math.isnan(c0) and math.isclose(meas, tot) and math.isclose(meas, cs * 45)

def test_observed_order_recovers_slope():
    rs = PP.perf_table([_row('ARK3', 128, Nt) for Nt in (4, 8, 16, 32, 64, 128)], {})
    p, nfit, lo, hi, loc = PP.observed_order(rs)
    assert abs(p - 3.0) < 1e-9 and nfit >= 3 and all(abs(x - 3.0) < 1e-9 for x in loc)

def test_make_group_writes_every_type_in_its_folder(synth):
    g, root = synth
    outs = PP.make_group(g)
    base = os.path.join(str(root), 'testing')
    for ext in ('png', 'pdf', 'csv', 'md'):
        d = os.path.join(base, ext, PP.RUN_NAME, g); assert os.path.isdir(d), d
        assert all(f.endswith('.' + ext) for f in os.listdir(d)), f'mixed types in {d}'
    png = os.listdir(os.path.join(base, 'png', PP.RUN_NAME, g))
    for cur in PP.CUR:
        assert f'F-E_{PHYS}__N128_{cur}.png' in png and f'F-M_{PHYS}_{cur}.png' in png
    assert f'order_{PHYS}__N256.png' in png and 'F-D_F1.png' in png
    T = list(csv.DictReader(open(os.path.join(base, 'csv', PP.RUN_NAME, g, 'perf_rows.csv'))))
    assert len(T) == 3 * 3 * 7
    miss = [t for t in T if t['meas'] == '']
    assert len(miss) == 3 and all(t['scheme'] == 'rHEM3' and t['Nt'] == '4' for t in miss)
    # F-M table: the cost at 1e-6 of ARK3 at M=128 in C_5 = cost_at over its rows (the one logic)
    fm = list(csv.DictReader(open(os.path.join(base, 'csv', PP.RUN_NAME, g, f'F-M_{PHYS}_cost.csv'))))
    from HighOrderIntegration.benchmark.cost import cost_at
    rs = PP.perf_table([_row('ARK3', 128, Nt) for Nt in (4, 8, 16, 32, 64, 128, 256)], {})
    want, _ = cost_at(rs, 1e-6, key='cost')
    got = [float(x['C']) for x in fm if x['scheme'] == 'ARK3' and x['M'] == '128' and float(x['target']) == 1e-6]
    assert got and math.isclose(got[0], want)
    order = list(csv.DictReader(open(os.path.join(base, 'csv', PP.RUN_NAME, g, f'order_{g}.csv'))))
    po = {(o['scheme'], o['M']): float(o['p_fit']) for o in order if o['p_fit']}
    assert abs(po[('ARK3', '128')] - 3) < 1e-6 and abs(po[('rHEM3', '512')] - 4) < 1e-6
    fd = list(csv.DictReader(open(os.path.join(base, 'csv', PP.RUN_NAME, g, 'F-D_F1.csv'))))
    assert {x['scheme'] for x in fd} == set(ORDER) and all(x['dt_max'] for x in fd)
    # provenance (L020): the hex-looking commit stays a string, every CSV and figure carries it and the profiler sha
    assert all(t['row_commit'] == '1234e567' for t in T)
    assert {t['profiler_sha'] for t in T} == {'abc123def456', ''}
    fe = list(csv.DictReader(open(os.path.join(base, 'csv', PP.RUN_NAME, g, f'F-E_{PHYS}__N128_meas.csv'))))
    assert all(x['row_commit'] == '1234e567' for x in fe)
    assert all(x['row_commit'] == '1234e567' for x in fm) and all(x['row_commit'] == '1234e567' for x in fd)
    from PIL import Image
    meta = Image.open(os.path.join(base, 'png', PP.RUN_NAME, g, f'F-E_{PHYS}__N128_meas.png')).info
    assert '1234e567' in meta.get('Description', '') and 'abc123def456' in meta['Description'] and 'perf_plots.py sha256' in meta['Description']
    pdf = open(os.path.join(base, 'pdf', PP.RUN_NAME, g, f'F-E_{PHYS}__N128_meas.pdf'), 'rb').read()
    assert b'1234e567' in pdf
    caps = open(os.path.join(base, 'md', PP.RUN_NAME, g, 'captions.md'), encoding='utf-8').read()
    assert '1234e567' in caps and 'abc123def456' in caps
    assert 'NOT written by this run' in caps and 'no done marker' in caps          # synthetic arm rows: foreign commit, no markers
    assert all(t['this_run'] == 'False' for t in T)
    assert 'F-E_' in caps and 'order_' in caps

def test_profile_tasks_skip_settings_without_rows_and_complete_profiles(tmp_path, monkeypatch):
    saved = paths.RESULTS; paths.RESULTS = str(tmp_path)
    try:
        class Eq:
            def __init__(s, M): s.M = M; s.n = M
        fake = {'ARK3': [(0, 0, Eq(128), 128, None), (1, 1, Eq(256), 256, None)]}
        monkeypatch.setattr(D, '_settings', lambda g, s: fake.get(s, []))
        import HighOrderIntegration.io.naming as N
        monkeypatch.setattr(N, 'physics_label', lambda eq: PHYS)
        monkeypatch.setattr(N, 'run_label', lambda eq, Nt=None, tol=None: f'{PHYS}__N{eq.M}_Nt{Nt}_t0.3')
        import HighOrderIntegration.benchmark.step_profile as SP
        monkeypatch.setattr(SP, 'physics_label', lambda eq: PHYS, raising=False)
        r = _row('ARK3', 128, 8); _write(os.path.join(paths.rows_dir('T1'), f"{r['label']}__ARK3.csv"), [r])
        tasks, notes = D.profile_tasks(['T1'], [], 10, 8)
        assert [t.argv[3:8] for t in tasks] == [['exec', 'step_profile', 'run', 'T1', '0']] and notes['no_rows'] == 1
        assert tasks[0].argv[8] == 'ARK3' and '--no-ml' in tasks[0].argv and tasks[0].argv[tasks[0].argv.index('--mmax') + 1] == 'all'
        _write(os.path.join(paths.results_dir('testing', 'csv', 'step_profile', 'T1'), f'{PHYS}__N128__ARK3.csv'), [dict(Nt=8, status='ok')])
        tasks, notes = D.profile_tasks(['T1'], [], 10, 8)
        assert tasks == [] and notes['done'] == 1
    finally: paths.RESULTS = saved

def test_ml_tasks_skip_done_and_set_timing(tmp_path, monkeypatch):
    monkeypatch.setenv('HOI_GIT_HASH', 'dac63eced5d78e077b99463fd1d4a6831ba3a511')
    saved = paths.RESULTS; paths.RESULTS = str(tmp_path)
    try:
        class Eq:
            def __init__(s, M): s.M = M; s.n = M
        monkeypatch.setattr(D, '_settings', lambda g, s: [(0, 0, Eq(128), 128, None), (1, 3, Eq(1024), 1024, None)])
        import HighOrderIntegration.benchmark.group as G
        monkeypatch.setattr(G, 'done_path', lambda g, eq, s: os.path.join(str(tmp_path), f'done_{eq.M}_{s}.json'))
        import HighOrderIntegration.io.naming as N
        monkeypatch.setattr(N, 'physics_label', lambda eq: PHYS)
        tasks, notes = D.ml_tasks(['T3sweep'], ['SANAA5-ML-v2', 'SANAA5-mlPred'])
        assert len(tasks) == 4
        big = [t for t in tasks if t.size == 1024]
        assert all(t.env['HOI_TIMING_REPEATS'] == '1' and t.env['HOI_TIMING_WARMUP'] == '0' for t in big)
        assert all(t.argv[3:] == ['exec', 'group', 'run-setting', 'T3sweep', t.argv[7], t.argv[8], 'all'] for t in tasks)
        assert [t.env.get('HOI_NET_MAP') for t in tasks if t.argv[7] == 'SANAA5-mlPred'] == ['predictor3_small_h3=predictor3_v2'] * 2
        open(os.path.join(str(tmp_path), 'done_128_SANAA5-ML-v2.json'), 'w').write('{}')
        tasks, notes = D.ml_tasks(['T3sweep'], ['SANAA5-ML-v2'])
        assert len(tasks) == 1 and notes['done'] == 1
        monkeypatch.delenv('HOI_GIT_HASH')
        with pytest.raises(SystemExit): D.ml_tasks(['T3sweep'], ['SANAA5-ML-v2'])
    finally: paths.RESULTS = saved


def test_exec_registers_the_alias_and_uses_the_group_cli(capsys):
    from HighOrderIntegration.integrators import registry
    D.main(['exec', 'group', 'count-settings', 'T1', 'rHEM3-samenode'])
    n_alias = int(capsys.readouterr().out.strip().splitlines()[-1])
    D.main(['exec', 'group', 'count-settings', 'T1', 'rHEM3'])
    assert int(capsys.readouterr().out.strip().splitlines()[-1]) == n_alias > 0
    assert registry.REGISTRY['rHEM3-samenode'] is registry.REGISTRY['rHEM3']

def test_stage1_hash_records_driver_and_alias(monkeypatch):
    monkeypatch.setenv('HOI_GIT_HASH', 'dac63eced5d78e077b99463fd1d4a6831ba3a511')
    h = D.stage1_hash('rHEM3-samenode')
    assert h.startswith('dac63ece') and f'+{D.RUN_NAME}:' in h and h.endswith('+alias:rHEM3-samenode=rHEM3')
    assert 'alias' not in D.stage1_hash('SANAA5-ML-v2')

def test_foreign_done_marker_is_kept_and_reported(tmp_path, monkeypatch, capsys):
    class Eq:
        def __init__(s, M): s.M = M; s.n = M
    monkeypatch.setattr(D, '_settings', lambda g, s: [(0, 0, Eq(128), 128, None)])
    import HighOrderIntegration.benchmark.group as G
    dp = tmp_path / 'done.json'; dp.write_text(json.dumps(dict(git_hash='dac63ece')))
    monkeypatch.setattr(G, 'done_path', lambda g, eq, s: str(dp))
    tasks, notes = D.ml_tasks(['T1'], ['SANAA5-ML-v2'])
    assert tasks == [] and notes['done_elsewhere'] == 1 and 'WARNING' in capsys.readouterr().out

def test_submit_script_makes_exactly_one_qsub():
    import re as _re
    p = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'submit_Step1_NNpredictor_noMLinStep2_Step3_NNestimator.sh')
    src = open(p, newline='').read()
    assert chr(13) not in src
    code = [l for l in src.splitlines() if not l.lstrip().startswith('#')]
    builds = [l for l in code if 'Q=(qsub ' in l]
    assert len(builds) == 1 and ' -t ' not in builds[0] and 'hold_jid' not in builds[0]
    calls = [l for l in code if '"${Q[@]}"' in l]
    assert sum(1 for l in code if l.strip() == 'count_qsub') == 1
    assert len(calls) == 1 and all('hold_jid' not in l or 'case ' in l for l in code)

def test_meas_identity_column_and_flag():
    r = _row('ARK3', 128, 64); l = _profile_line('ARK3', 128, 64)
    r.update(nf=3 * 63 + 10, nft=0, nJ=2 * 63 + 4, nL=5 * 63 + 8, nS=3 * 63 + 6, nSJ=0, nlin=0, nphi=0, nNN=63 + 2, nfeat=0, nfft=0, nrfft=0)
    meas, cs, n, c0, src, note, tot = PP.measured_total(r, l)
    assert math.isclose(meas, tot) and 'differs' not in note
    r['nNN'] = 10 * 63                                  # the run did far more network calls than the profiled step says
    meas, cs, n, c0, src, note, tot = PP.measured_total(r, l)
    assert 'differs from the run counters' in note
    r.update(Nt=0, tol=1e-6, nsteps=63, nrej=2)
    meas, *_, tot = PP.measured_total(r, l)
    assert math.isclose(meas, tot)                     # T7: the run counters, start and rejections included
