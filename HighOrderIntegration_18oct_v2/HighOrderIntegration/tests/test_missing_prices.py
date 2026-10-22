"""cost lane fix (21 Oct, job 1903655 PricingError): scripts/submit_comparators_missing_prices.sh dry run (one qsub, ib.q,
-pe smp 24, stage order 0 -> 1 -> 2, the 18 --append commands), the wall rule of the comparator pair tasks (TIMING_ENV 3/1 and
its precedence over the parent env in the pool), and the checks of benchmark/missing_prices.py on synthetic tables / failure
rows (prefix verification, cmp -n, coverage, not-done count), recost_v2_fullT summary --comparators-only."""
import os, sys, csv, json, re, shutil, subprocess
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from HighOrderIntegration.benchmark import missing_prices as MP          # noqa: E402
from HighOrderIntegration.benchmark import prices as PZ                  # noqa: E402

SH = os.path.join(ROOT, 'scripts', 'submit_comparators_missing_prices.sh')
FAMS = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6'); MS = (512, 1024, 2048)


def _bash():
    for b in (shutil.which('bash'), r'C:\Program Files\Git\bin\bash.exe'):
        if b and os.path.exists(b) and 'System32' not in b: return b
    return None


def _env(**kw):
    e = dict(os.environ, VENV='/nonexistent', HOI_BUNDLE=ROOT.replace('\\', '/'), HOI_CRLF_CHECK='0')   # laptop checkout is CRLF (autocrlf)
    e.pop('PLAN_PYTHON', None); e.update(kw); return e


# ------------------------------------------------------------------ the script ---------------------------------------------------
@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_script_syntax_and_lf():
    assert subprocess.run([_bash(), '-n', SH]).returncode == 0
    assert b'\r' not in open(SH, 'rb').read()


@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_dry_run_one_qsub_stage_order_and_appends():
    r = subprocess.run([_bash(), SH, '--dry-run'], capture_output=True, text=True, env=_env())
    assert r.returncode == 0, r.stderr
    q = [l for l in r.stdout.splitlines() if l.startswith('qsub ')]
    assert len(q) == 1, q
    q = q[0]
    assert '-q ib.q' in q and '-pe smp 24' in q and 'h_vmem' not in q and ' -t ' not in q and '-hold_jid' not in q and 'ibamd' not in q
    assert 'qsub calls that would be made: 1' in r.stdout
    names = re.findall(r'^\s+\[stage ([^\]]+)\]', r.stdout, flags=re.M)
    major = [n[0] for n in names]
    assert major == sorted(major) and set(major) == {'0', '1', '2'}, names           # 0 -> 1 -> 2, never interleaved
    assert names[0].startswith('0.0 tables') and names[1].startswith('0.1 snapshot before')
    plan = [l for l in r.stdout.splitlines() if l.strip().startswith('[stage ')]
    app = [l for l in plan if 'HighOrderIntegration.benchmark.prices' in l and '--append' in l]
    assert len(app) == 18
    for F in FAMS:
        for M in MS:
            assert sum(f'--family {F} --M {M} ' in l for l in app) == 1, (F, M)
    assert all('1903655' in l and '--reason' in l for l in app)
    i_app = max(plan.index(l) for l in app)
    i_cmp = next(i for i, l in enumerate(plan) if 'cmp_prefix' in l)
    i_cov = next(i for i, l in enumerate(plan) if ' coverage ' in l)
    i_todo = next(i for i, l in enumerate(plan) if ' todo ' in l)
    i_pool = next(i for i, l in enumerate(plan) if 'comparators run' in l)
    i_sum = next(i for i, l in enumerate(plan) if '--comparators-only' in l)
    assert i_app < i_cmp < i_cov < i_todo < i_pool < i_sum
    assert '--stage pool' in plan[i_pool] and '--pool 24' in plan[i_pool] and 'HOI_RERUN_MMIN=512' in plan[i_pool]
    assert '--expect 38' in plan[i_todo] and '--allow-count-mismatch' not in plan[i_todo]
    assert 'cost_v1_comparators_and_v2' in plan[i_sum] and 'T1hiM' in plan[i_sum]
    assert 'runtime estimate' in r.stdout


@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_dry_run_options_and_refusals():
    r = subprocess.run([_bash(), SH, '--nslots', '8', '--allow-count-mismatch', '--keep-rung-rows', '--dry-run'], capture_output=True, text=True, env=_env())
    assert r.returncode == 0, r.stderr
    q = [l for l in r.stdout.splitlines() if l.startswith('qsub ')]
    assert len(q) == 1 and '-pe smp 8' in q[0]
    pool = [l for l in r.stdout.splitlines() if 'comparators run' in l][0]
    assert '--pool 8' in pool and 'HOI_RERUN_MMIN' not in pool
    assert '--allow-count-mismatch' in [l for l in r.stdout.splitlines() if ' todo ' in l][0]
    r2 = subprocess.run([_bash(), SH, '--queue', 'ibamd.q', '--dry-run'], capture_output=True, text=True, env=_env())
    assert r2.returncode != 0 and 'ibamd.q' in r2.stderr and 'qsub ' not in r2.stdout
    r3 = subprocess.run([_bash(), SH, '--M', '256', '--dry-run'], capture_output=True, text=True, env=_env())
    assert r3.returncode != 0 and '>= 512' in r3.stderr
    r4 = subprocess.run([_bash(), SH, '--nslots', '0', '--dry-run'], capture_output=True, text=True, env=_env())
    assert r4.returncode != 0
    r5 = subprocess.run([_bash(), SH, '--stage', 'runs', '--dry-run'], capture_output=True, text=True, env=_env())
    names = re.findall(r'^\s+\[stage ([^\]]+)\]', r5.stdout, flags=re.M)
    assert r5.returncode == 0 and names and all(n.startswith('1') for n in names) and 'coverage' in names[0]


@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_dry_run_python_plan_read_only(tmp_path):
    before = sorted(os.listdir(os.path.join(ROOT, 'data', 'comparators', 'testing')))
    r = subprocess.run([_bash(), SH, '--dry-run'], capture_output=True, text=True, env=_env(PLAN_PYTHON=sys.executable.replace('\\', '/')))
    assert r.returncode == 0, r.stderr
    assert 'TODO ' in r.stdout and 'warmup1_median3' in r.stdout
    assert sorted(os.listdir(os.path.join(ROOT, 'data', 'comparators', 'testing'))) == before      # the dry run writes nothing


# ------------------------------------------------------------------ wall rule of the pair tasks ----------------------------------
def test_timing_env_is_warmup1_median3_and_reaches_tasks(monkeypatch, tmp_path):
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import comparators as C
    from HighOrderIntegration.benchmark import nnpred_nnest_runs as D
    assert C.TIMING_ENV == {'HOI_TIMING_REPEATS': '3', 'HOI_TIMING_WARMUP': '1'}
    assert MP.wall_rule_of(C.TIMING_ENV) == 'warmup1_median3'
    items = [dict(group='T1hiM', index=i, family='F1', M=M, scheme='EXPRB43', label=f'L{i}', done=(i == 0), size=1.0) for i, M in enumerate((512, 1024, 2048))]
    pts = C.pair_tasks(items, 'abc+v3comparators:x', cost_env=dict(HOI_PRICE_DIR='/p', HOI_PRICE_FAMILY_KEY=''))
    assert len(pts) == 2                                                            # done pairs are not tasks
    for t in pts:
        assert t.env['HOI_TIMING_REPEATS'] == '3' and t.env['HOI_TIMING_WARMUP'] == '1' and t.env['HOI_PRICE_DIR'] == '/p'
    # the pool merges os.environ < THREAD_ENV < task.env: a parent 1 / 0 never reaches the task
    monkeypatch.setenv('HOI_TIMING_REPEATS', '1'); monkeypatch.setenv('HOI_TIMING_WARMUP', '0')
    out = tmp_path / 'env.json'
    t = D.Task('probe', [sys.executable, '-c', f"import os, json; json.dump({{k: os.environ.get(k) for k in ('HOI_TIMING_REPEATS', 'HOI_TIMING_WARMUP', 'OMP_NUM_THREADS')}}, open(r'{out}', 'w'))"],
               env=pts[0].env)
    res = D.run_pool([t], 1, str(tmp_path / 'log'), echo=lambda *a, **k: None)
    assert res[0][1] == 0
    got = json.load(open(out))
    assert got == {'HOI_TIMING_REPEATS': '3', 'HOI_TIMING_WARMUP': '1', 'OMP_NUM_THREADS': '1'}
    # and group.py turns that env into the row's wall rule
    r = subprocess.run([sys.executable, '-c', 'from HighOrderIntegration.benchmark import group as G; print(G.WALL_RULE)'], cwd=ROOT,
                       capture_output=True, text=True, env=dict(os.environ, **pts[0].env))
    assert r.returncode == 0 and r.stdout.strip() == 'warmup1_median3', r.stderr


# ------------------------------------------------------------------ synthetic price tables --------------------------------------
def _row(k, v):
    return {'key': k, 'median_s': repr(v), 'min_s': repr(v), 'max_s': repr(v), 'q25_s': repr(v), 'q75_s': repr(v), 'K_per_batch': 1,
            'n_trials': 10, 'n_warm': 3, 'node': 'n', 'warning': ''}


def _tables(pdir, keys=('f', 'jv')):
    os.makedirs(os.path.join(pdir, 'csv'), exist_ok=True)
    for F in FAMS:
        for M in MS:
            with open(os.path.join(pdir, 'csv', f'prices_{F}_M{M}.csv'), 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(PZ.COLUMNS)); w.writeheader()
                for i, k in enumerate(keys): w.writerow(_row(k, 1e-6 * (i + 1)))


def _append(pdir, F, M, key):
    p = os.path.join(pdir, 'csv', f'prices_{F}_M{M}.csv')
    with open(p, 'a', newline='') as fh: csv.DictWriter(fh, fieldnames=list(PZ.COLUMNS)).writerow(_row(key, 2e-6))


def test_snapshot_verify_append_and_tamper(tmp_path):
    pdir, run = str(tmp_path / 'prices'), str(tmp_path / 'run'); _tables(pdir)
    assert MP.cmd_tables(pdir, require=True) == 0
    assert MP.cmd_snapshot(pdir, run, 'before', reason='job 1903655') == 0
    _append(pdir, 'F1', 2048, 'wood_setup[bw=2,s=3,r]'); _append(pdir, 'F5', 512, 'dense_lu[n=513,r]')
    assert MP.cmd_verify(pdir, run) == 0
    assert MP.cmd_snapshot(pdir, run, 'after') == 0
    doc = json.load(open(os.path.join(run, 'json', MP.PROV)))
    t = doc['tables']['prices_F1_M2048.csv']
    assert t['added_keys'] == ['wood_setup[bw=2,s=3,r]'] and t['before']['csv_sha256'] != t['after']['csv_sha256'] and t['prefix_verified']
    assert doc['tables']['prices_F2_M512.csv']['n_added'] == 0 and doc['reason'] == 'job 1903655'
    # an old row changed -> fail
    p = os.path.join(pdir, 'csv', 'prices_F3_M1024.csv'); b = open(p, 'rb').read(); open(p, 'wb').write(b.replace(b'1e-06', b'9e-06', 1))
    assert MP.cmd_verify(pdir, run) == 2


def test_tables_missing_fails(tmp_path):
    pdir = str(tmp_path / 'prices'); _tables(pdir); os.remove(os.path.join(pdir, 'csv', 'prices_F4_M1024.csv'))
    assert MP.cmd_tables(pdir, require=True) == 2 and MP.cmd_tables(pdir, require=False) == 0
    assert not os.path.exists(os.path.join(pdir, 'csv', 'prices_F4_M1024.csv'))      # never created


@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_shell_cmp_prefix(tmp_path):
    pdir, run = str(tmp_path / 'prices'), str(tmp_path / 'run'); _tables(pdir)
    assert MP.cmd_snapshot(pdir, run, 'before') == 0
    _append(pdir, 'F6', 512, 'gmres_small[m=1500]')
    fn = re.search(r'^cmp_prefix\(\) \{.*?^\}', open(SH, encoding='utf-8').read(), flags=re.M | re.S).group(0)
    sc = tmp_path / 'c.sh'
    sc.write_bytes((f'TABLE_FAMILIES="F1 F2 F3 F4 F5 F6"; TABLE_MS="512 1024 2048"\nOUT="{run}"; PRICE_DIR="{pdir}"\n'.replace('\\', '/') + fn + '\ncmp_prefix\n').encode())
    r = subprocess.run([_bash(), str(sc)], capture_output=True, text=True)
    assert r.returncode == 0 and 'cmp: 18/18' in r.stdout, r.stdout + r.stderr
    p = os.path.join(pdir, 'csv', 'prices_F2_M2048.csv'); b = open(p, 'rb').read(); open(p, 'wb').write(b[:-5] + b'X' + b[-4:])
    r = subprocess.run([_bash(), str(sc)], capture_output=True, text=True)
    assert r.returncode != 0 and 'prices_F2_M2048' in r.stderr


# ------------------------------------------------------------------ coverage of the failure rows --------------------------------
def _failure(res, group, stem, family, M, key):
    d = os.path.join(res, 'testing', 'csv', 'failures', group); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, stem + '.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['group', 'family', 'M', 'scheme', 'error_type', 'error']); w.writeheader()
        w.writerow(dict(group=group, family=family, M=M, scheme='EXPRB43', error_type='PricingError',
                        error=f"L__EXPRB43: price_run: no price for counted key '{key}' (component 'phi', count 7) (price table x)"))


def test_coverage(tmp_path, monkeypatch):
    from HighOrderIntegration import paths
    res = str(tmp_path / 'res'); monkeypatch.setattr(paths, 'RESULTS', res)
    pdir = str(tmp_path / 'prices'); _tables(pdir)
    assert MP.cmd_coverage(pdir, ['T1hiM', 'T5hiM']) == 2                          # no failure row: vacuous -> fail
    _failure(res, 'T1hiM', 'F1_a__N2048__EXPRB43', 'F1', 2048, 'wood_setup[bw=2,s=3,r]')
    _failure(res, 'T5hiM', 'F5_b__N512__EXPRB43', 'F5', 512, 'dense_lu[n=513,c]')
    assert MP.cmd_coverage(pdir, ['T1hiM', 'T5hiM']) == 2                          # keys not priced yet
    _append(pdir, 'F1', 2048, 'wood_setup[bw=2,s=3,r]')
    assert MP.cmd_coverage(pdir, ['T1hiM', 'T5hiM']) == 2                          # one still missing
    _append(pdir, 'F5', 512, 'dense_lu[n=513,c]')
    assert MP.cmd_coverage(pdir, ['T1hiM', 'T5hiM']) == 0
    # a superseded failure (done marker present) with an unpriced key only warns
    _failure(res, 'T1hiM', 'F6_c__N512__EXPRB43', 'F6', 512, 'gmres_small[m=9999]')
    dd = os.path.join(res, 'testing', 'json', 'done', 'T1hiM'); os.makedirs(dd, exist_ok=True)
    open(os.path.join(dd, 'F6_c__N512__EXPRB43.json'), 'w').write('{}')
    assert MP.cmd_coverage(pdir, ['T1hiM', 'T5hiM']) == 0


# ------------------------------------------------------------------ not-done count ----------------------------------------------
def test_todo_count_guard(monkeypatch, tmp_path):
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import comparators as C
    from HighOrderIntegration import paths
    monkeypatch.setattr(paths, 'RESULTS', str(tmp_path / 'res'))
    items = [dict(group='T5hiM', index=i, family='F5', M=512, scheme='EXPRB43', label=f'F5_{i}', done=False) for i in range(38)] + \
            [dict(group='T5hiM', index=i, family='F5', M=512, scheme='ARK3', label=f'F5_{i}', done=True) for i in range(5)]
    monkeypatch.setattr(C, 'plan', lambda g, s, M: (items, []))
    assert MP.cmd_todo(['T5hiM'], ['EXPRB43'], [512], expect=38) == 0
    assert MP.cmd_todo(['T5hiM'], ['EXPRB43'], [512], expect=37) == 3
    assert MP.cmd_todo(['T5hiM'], ['EXPRB43'], [512], expect=37, allow=True) == 0
    monkeypatch.setattr(C, 'TIMING_ENV', {'HOI_TIMING_REPEATS': '1', 'HOI_TIMING_WARMUP': '0'})
    assert MP.cmd_todo(['T5hiM'], ['EXPRB43'], [512], expect=38) == 2             # old 1 / 0 rule refused


# ------------------------------------------------------------------ stage 2 ------------------------------------------------------
def test_summary_comparators_only_leaves_v2_alone(monkeypatch, tmp_path):
    from HighOrderIntegration.benchmark import recost_v2_fullT as R, perf_plots as PP
    calls = []
    monkeypatch.setattr(PP, 'plot_cost_v1', lambda rows, out: calls.append((rows, out)) or dict(tables=dict(cells=[]), files=[]))
    monkeypatch.setattr(R, 'read_cells', lambda out: (_ for _ in ()).throw(AssertionError('v2 cells read')))
    out = str(tmp_path / 'v1')
    assert R.main(['summary', '--out', out, '--comparator-groups', 'T1hiM,T5hiM', '--comparators-only']) == 0
    assert [os.path.relpath(o, out) for _, o in calls] == [os.path.join('comparators', 'T1hiM'), os.path.join('comparators', 'T5hiM')]
    assert not os.path.exists(os.path.join(out, 'csv'))                             # no v2 table written
    with pytest.raises(SystemExit): R.main(['summary', '--out', out, '--comparators-only'])


def test_cost_v1_cells_carry_wall_rule():
    from HighOrderIntegration.benchmark import perf_plots as PP
    assert 'wall_rule' in PP.COST_V1_COLS


def test_import_gate_covers_glue():
    from HighOrderIntegration.benchmark import import_gate as ig
    assert 'HighOrderIntegration.benchmark.missing_prices' in ig.ENTRIES and 'HighOrderIntegration.benchmark.missing_prices' in ig.MODULES
    closure, missing = ig.static_closure()
    assert not missing and set(closure) <= set(ig.MODULES)
