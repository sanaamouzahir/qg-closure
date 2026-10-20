"""tests/test_per_setting_mode.py — the per-setting comparator mode (Sanaa, 20 Oct): one task = one setting x all its schemes in
one process (benchmark/group.py run_setting / run-setting). It must write the same rows, states, snapshots and limits as the
per-pair mode (every non-timing column identical, the timing columns present and finite where the per-pair ones are), build
the reference once, skip finished schemes on resubmission, and go on past a failing scheme (exit 1 at the end)."""
import os, csv, json, math, tempfile, numpy as np, pytest
from HighOrderIntegration import paths
from HighOrderIntegration.benchmark import group, instrument, refcache
from HighOrderIntegration.ml.training import splits

TIMING_EXACT = {'wall', 'wall_start', 'wall_per_step', 'wall_reps', 'wall_warmup', 'r_heat', 't_f1', 'w_J', 'w_L', 'w_ft_meas',
                'w_phi', 'w_NN', 'w_fft', 'w_feat', 'w_Jrem', 'timer_overhead_s', 'timer_overhead_frac', 'costm', 'cost_startm'}
PATH_COLS = ('state_path', 'snapshot_path')
def is_timing(k): return k in TIMING_EXACT or k.startswith('t_')

@pytest.fixture
def env(monkeypatch):
    for v in instrument.THREAD_VARS: monkeypatch.setenv(v, '1')
    monkeypatch.setenv('HOI_EXPECT_BACKEND', 'banded'); monkeypatch.delenv('HOI_EXPECT_GIT', raising=False)
    monkeypatch.delenv('HOI_RERUN_MMIN', raising=False)
    monkeypatch.setattr(group, 'REPEATS', 2); monkeypatch.setattr(group, 'WARMUP', 1)
    monkeypatch.setattr(splits, 'CAMPAIGN_LADDER', (4, 256))           # a short ladder keeps the test cheap; same in both modes
    return monkeypatch

def _files(root, *sub):
    d = os.path.join(root, *sub)
    return sorted(os.listdir(d)) if os.path.isdir(d) else []

def _csv(path):
    with open(path, newline='') as fh: rd = csv.reader(fh); return next(rd), next(rd)

def _finite(v):
    try: return math.isfinite(float(v))
    except ValueError: return v.startswith('[')                       # wall_reps: a JSON list

SCHEMES = ['ARK3', 'SSPRK3', 'rHEM3']
ADAPTIVE = ['ARK3', 'ROS3P', 'rHEM3']               # T7 runs only adaptive schemes (SSPRK3 has no error estimate)

@pytest.mark.parametrize('grp,setting', [('T0campaign', ('F1', dict(M=32), splits.CAMPAIGN_LADDER)),
                                         ('T7', ('F1', dict(M=32), ('tol', 1e-3)))], ids=['ladder_T0campaign', 'adaptive_T7'])
def test_setting_rows_equal_pair_rows(env, grp, setting):
    SCHEMES = ADAPTIVE if setting[2][0] == 'tol' else globals()['SCHEMES']
    A, B = tempfile.mkdtemp(), tempfile.mkdtemp(); prep = []; orig = refcache.prepare
    env.setattr(refcache, 'prepare', lambda eq, *a, **k: (prep.append(1), orig(eq, *a, **k))[1])
    env.setattr(paths, 'RESULTS', A)
    for s in SCHEMES: group.run_pair(grp, setting, s, verbose=False)
    npair = len(prep); env.setattr(paths, 'RESULTS', B)
    assert group.run_setting(grp, setting, SCHEMES, verbose=False) == []
    assert npair == len(SCHEMES) and len(prep) == npair + 1             # per-setting: ONE reference for all schemes
    rows = ('testing', 'csv', 'rows', grp); fa = _files(A, *rows); assert fa and fa == _files(B, *rows)
    assert {f.rsplit('__', 1)[1][:-4] for f in fa} == set(SCHEMES)
    for f in fa:
        (ha, va), (hb, vb) = _csv(os.path.join(A, *rows, f)), _csv(os.path.join(B, *rows, f))
        assert ha == hb, f                                               # same columns, same order
        for k, a, b in zip(ha, va, vb):
            if is_timing(k): assert _finite(a) == _finite(b), (f, k, a, b)             # present in both; finite where per-pair is
            elif k in PATH_COLS: assert os.path.relpath(a, A) == os.path.relpath(b, B), (f, k)
            else: assert a == b, (f, k, a, b)
        r = dict(zip(hb, vb)); assert _finite(r['wall']) and float(r['wall']) > 0 and _finite(r['t_f1']) and r['cpu_model'] and r['node']
        if r['stable'] == 'True': assert np.load(r['state_path'])['u'].shape == (32,), f           # the final state is saved (adaptive too)
    for sub in (('testing', 'npz', 'states', grp), ('testing', 'npz', 'snapshots', grp)):
        fa = _files(A, *sub); assert fa == _files(B, *sub)
        for f in fa:
            za, zb = np.load(os.path.join(A, *sub, f)), np.load(os.path.join(B, *sub, f))
            assert za.files == zb.files and all(np.array_equal(za[k], zb[k]) for k in za.files), f
    if grp == 'T0campaign': assert _files(A, 'testing', 'npz', 'snapshots', grp)       # snapshots on T0campaign (M <= 512)
    lim = ('testing', 'json', 'limits', grp); fa = _files(A, *lim); assert fa == _files(B, *lim)
    for f in fa: assert json.load(open(os.path.join(A, *lim, f))) == json.load(open(os.path.join(B, *lim, f)))
    if setting[2][0] != 'tol': assert len(fa) == len(SCHEMES)
    assert len(_files(B, 'testing', 'json', 'done', grp)) == len(SCHEMES) and not _files(B, 'testing', 'csv', 'failures', grp)
    assert not _files(A, 'testing', 'json', 'done', grp)                # the per-pair mode writes nothing new

def _fake(env, fail=()):
    calls, prep = [], []
    def ladder(g, eq, lad, s, refprov, verbose=True, floor=None):
        calls.append(s)
        if s in fail: raise RuntimeError(f'boom {s}')
    env.setattr(group, '_scheme_ladder', ladder)
    env.setattr(refcache, 'prepare', lambda eq, *a, **k: (prep.append(1), dict(ref_kind='radau', ref_path='x', ref_floor=1e-12))[1])
    return calls, prep

ST = ('F1', dict(M=32), splits.CAMPAIGN_LADDER)

def test_resume_skips_finished_schemes(env):
    env.setattr(paths, 'RESULTS', tempfile.mkdtemp()); calls, prep = _fake(env)
    assert group.run_setting('g', ST, SCHEMES, verbose=False) == [] and calls == SCHEMES and len(prep) == 1
    calls.clear(); prep.clear()
    assert group.run_setting('g', ST, SCHEMES, verbose=False) == [] and calls == [] and prep == []   # all marked: no reference either
    assert group.run_setting('g', ST, SCHEMES + ['BDF4'], verbose=False) == [] and calls == ['BDF4'] and len(prep) == 1
    calls.clear(); env.setenv('HOI_RERUN_MMIN', '16')                    # forced rerun ignores the markers (as it does the rungs)
    group.run_setting('g', ST, SCHEMES, verbose=False); assert calls == SCHEMES
    calls.clear(); env.setenv('HOI_RERUN_MMIN', '64')                    # M = 32 < 64: markers kept
    group.run_setting('g', ST, SCHEMES, verbose=False); assert calls == []

def test_failure_does_not_stop_the_other_schemes(env):
    R = tempfile.mkdtemp(); env.setattr(paths, 'RESULTS', R); calls, _ = _fake(env, fail=('SSPRK3',))
    failed = group.run_setting('g', ST, SCHEMES, verbose=False, index=7)
    assert calls == SCHEMES and [s for s, _ in failed] == ['SSPRK3']
    h, v = _csv(failed[0][1]); r = dict(zip(h, v))
    assert r['scheme'] == 'SSPRK3' and r['error_type'] == 'RuntimeError' and 'boom SSPRK3' in r['error'] and r['setting_index'] == '7'
    assert r['git_hash'] and r['threads_omp'] == '1' and 'traceback' in r
    assert len(_files(R, 'testing', 'json', 'done', 'g')) == 2
    assert not any('SSPRK3' in f for f in _files(R, 'testing', 'json', 'done', 'g'))
    assert not _files(R, 'testing', 'csv', 'rows', 'g')                  # failure rows never land in the rows folder
    env.setattr(group, 'setting_tasks', lambda g, s, mmax=None: [(7, ST, SCHEMES)])
    calls.clear()
    with pytest.raises(SystemExit) as e: group.main(['run-setting', 'g', ' '.join(SCHEMES), '0', '256'])
    assert e.value.code == 1 and calls == ['SSPRK3']                     # resubmission: only the failed scheme reruns, and fails again
    _fake(env); group.main(['run-setting', 'g', ' '.join(SCHEMES), '0', '256'])     # now it succeeds: exit 0, marker supersedes the failure row
    d = [f for f in _files(R, 'testing', 'json', 'done', 'g') if 'SSPRK3' in f]; assert len(d) == 1
    assert json.load(open(os.path.join(R, 'testing', 'json', 'done', 'g', d[0])))['supersedes_failure'] == failed[0][1]

def test_setting_tasks_map(env):
    COMP = ['ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4', 'SSPRK3', 'rHEM3', 'SANAA5-num']
    for g in ('T0campaign', 'T1', 'T3sweep', 'T5'):
        S = group.setting_tasks(g, COMP, 256); P = group.pairs(g, COMP)
        assert all(int(st[1].get('M', 128)) <= 256 for _, st, _ in S)
        assert sum(len(ss) for _, _, ss in S) == sum(1 for i, st, s in P if int(st[1].get('M', 128)) <= 256)
        assert [i for i, _, _ in S] == sorted(i for i, _, _ in S) and all(ss == COMP for _, _, ss in S)
    assert len(group.setting_tasks('T3', COMP, 256)) == 0                 # T3's new settings are M >= 2048
    assert len(group.setting_tasks('T3sweep', COMP)) == 29

def test_requeue_safety_truncated_limit_and_atomic_row(env):
    d = tempfile.mkdtemp(); lp = os.path.join(d, 'lim.json')
    assert not group._limit_ok(lp)
    open(lp, 'w').write('{"dt_max": 0.0'); assert not group._limit_ok(lp)          # a truncated file (preempted write): bisection redone
    open(lp, 'w').write('{"dt_max": 0.01, "capped": false}'); assert group._limit_ok(lp)
    from HighOrderIntegration.io.records import write_row
    p = os.path.join(d, 'r.csv'); write_row(p, dict(a=1, b='x')); assert open(p).read().splitlines() == ['a,b', '1,x']
    assert sorted(os.listdir(d)) == ['lim.json', 'r.csv']                             # no temporary file left behind
    assert instrument.env_fields()['cpu_model'] not in ('', None)
