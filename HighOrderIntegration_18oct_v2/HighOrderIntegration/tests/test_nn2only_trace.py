"""NN2-only arms + the v3 stop-rule trace + the drop-c counterfactual (22 Oct). Tiny laptop tests on a toy cell (F3 at M = 24,
Nt = 32: the pass net fires on accepted steps), with synthetic v3 nets of the production classes and manifest format (as
tests/test_price_key_coverage_ml.py) in a temporary models dir.
  1. N2 (rHEM3-base:pass_net=n2_v3) == NE with its NN3 estimate switched off (est forced to 'exact' after construction: the
     estimator is loaded but never invoked) == rHEM3-est:pass_net=n2_v3,est=exact: final state and every counter, bit for bit;
     the N2 run never calls an estimator net
  2. the existing arms are unchanged by the new option: pass_stop=None given explicitly == absent (base, est, NE, NEloop)
  3. trace OFF == trace ON (attach_v3_trace): final state and every counter, base / NE / N2 / NEdrop; the trace sees the net
  4. the counterfactual NEdrop (pass_stop='drop_corr') equals NE pass for pass up to the first pass where the BASE test holds;
     there NEdrop stops with Phi(u_k)
  5. an unknown pass_stop raises ValueError; corrected_rate (Sanaa's rule) and pass_gate: tests at the end
  6. the fullT submit script: --dry-run with --run-tag NN2only --seed-base prints ONE qsub line, tagged results, shared prices"""
import os, math, shutil, subprocess, sys
import numpy as np, pytest

torch = pytest.importorskip('torch')

from HighOrderIntegration import paths
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.sanaa import rhem3 as R3
from HighOrderIntegration.benchmark import protocols as PR, step_profile as SP
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.validation import fullT as FT
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E, features as F, models as Mo

FAM, M, NT = 'F3', 24, 32
NE = 'NE=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1'
ARMS = E.parse_arms(';'.join(['base=rHEM3-base', 'est=rHEM3-est:est_model=n3_v3,E1=0.1', NE,
                              'NEloop=rHEM3-est:pass_net=n2_v3_loop1,est_model=n3_v3,E1=0.1', E.NN2_ONLY_ARMS,
                              'NEdrop=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1,pass_stop=drop_corr']))

@pytest.fixture(scope='module')
def models(tmp_path_factory):
    root = str(tmp_path_factory.mktemp('nn2models')); old = paths.MODELS; paths.MODELS = root
    try:
        torch.manual_seed(0)
        n3 = Mo.build('N3', cin=9)
        with torch.no_grad():
            for p in n3.parameters(): p.mul_(0.1)
        Mo.save_net('n3_v3', n3, dict(kind='N3', arch='mlp', cin=9, cout=1, features_version=F.FEATURES_VERSION['N3'], mu=[0.0] * 9, sd=[1.0] * 9,
                                      macs=n3.macs(), target='log10(e_sharp/e_bound)'))
        consts = [[-1.76, 3.49, -10.67, -1.69], [0.54, 0.94, 3.89, 0.94]]
        for nm, scale in (('n2_v3', 0.05), ('n2_v3_loop1', 0.02)):          # non-zero corrections: c_k != 0 on every pass
            net = Mo.build('N2', 'dil2t', 9, 1)
            with torch.no_grad():
                for p in net.parameters(): p.mul_(scale)
            Mo.save_net(nm, net, dict(kind='N2', arch='dil2t', cin=9, cout=1, features_version=F.FEATURES_VERSION['N2'], consts=consts,
                                      macs_per_point=net.macs_per_point(), data=dict(loop=nm.endswith('loop1'))))
    finally: paths.MODELS = old
    mp = pytest.MonkeyPatch(); mp.setattr(paths, 'MODELS', root); mp.setenv('HOI_MODELS', root); mp.setattr(paths, 'NET_MAP', {})
    mp.delenv('HOI_NET_MAP', raising=False)
    yield root
    mp.undo()

def _eq():
    for g in ('T1hiM', 'T5hiM'):
        for f, kw, _ in splits.settings(g):
            if f == FAM: return splits.make_equation(f, dict({k: v for k, v in kw.items() if k != 'M'}, M=M))
    return splits.make_equation(FAM, dict(M=M))

def _build(scheme, opts, eq=None):
    return REGISTRY[scheme](eq or _eq(), backend=PR.BACKEND, **dict(opts))

def _run(s, eq=None, trace=False):
    eq = eq or s.p; rec = None
    if trace: rec, on, off = FT.attach_v3_trace(s); on()
    try: u = s.advance(eq.u0(), eq.T / NT, eq.T, start=PR.START)
    finally:
        if trace: off()
    return u, SP.counter_values(s.c), dict(s.c.led.counts), rec

def _same(a, b):
    return a[0] is not None and b[0] is not None and np.array_equal(a[0], b[0]) and a[1] == b[1] and a[2] == b[2]

def test_n2_equals_ne_without_nn3(models):
    sc, o = ARMS['N2']; r_n2 = _run(_build(sc, o))
    s_ne = _build(*ARMS['NE']); assert s_ne._v3_est
    calls = []; f0 = s_ne._nn_infer
    s_ne._nn_infer = lambda net, x: (calls.append(net is s_ne._ml_est[0]), f0(net, x))[1]
    s_ne.opts['est'] = 'exact'                                      # NN3 switched off: loaded, never invoked
    r_ne = _run(s_ne)
    assert not any(calls) and calls, 'NE with est exact invoked the NN3 net, or no pass net ran'
    assert _same(r_n2, r_ne), 'N2 != NE without NN3'
    r_alt = _run(_build('rHEM3-est', dict(pass_net='n2_v3', est='exact', E1=0.1)))
    assert _same(r_n2, r_alt), 'N2 != rHEM3-est:pass_net=n2_v3,est=exact'
    s = _build(sc, o); assert not hasattr(s, '_ml_est') or getattr(s, '_ml_est', None) is None or not s._v3_est
    assert r_n2[1]['nNN'] > 0                                       # the pass net did run

def test_n2_differs_from_ne_with_nn3(models):
    assert not _same(_run(_build(*ARMS['N2'])), _run(_build(*ARMS['NE'])))     # NN3 changes the stop threshold: a real difference

@pytest.mark.parametrize('arm', ['base', 'est', 'NE', 'NEloop'])
def test_existing_arms_unchanged_by_pass_stop_option(models, arm):
    sc, o = ARMS[arm]
    assert _same(_run(_build(sc, o)), _run(_build(sc, dict(o, pass_stop=None))))

@pytest.mark.parametrize('arm', ['base', 'NE', 'N2', 'NEdrop'])
def test_trace_off_equals_trace_on(models, arm):
    sc, o = ARMS[arm]; off = _run(_build(sc, o)); on = _run(_build(sc, o), trace=True)
    assert _same(off, on), f'{arm}: the trace changed the run'
    rec = on[3]; assert rec['passes'] and rec['steps'] and rec['rates']
    main = [p for p in rec['passes'] if p['step'] >= 0 and p['mode'] == 'picard']
    assert main
    if arm != 'base':
        assert any(p['c_norm'] > 0 for p in main)                   # the net term is seen
        assert all(np.isfinite(p['nn2_bound']) and p['nn2_bound'] >= p['base_bound'] for p in main)
    else: assert all(p['c_norm'] == 0 for p in main)

def test_counterfactual_matches_ne_until_the_base_test_holds(models):
    eq = _eq(); ne = _run(_build(*ARMS['NE'], eq=eq), trace=True)[3]['passes']; dr = _run(_build(*ARMS['NEdrop'], eq=_eq()), trace=True)[3]['passes']
    j = next(i for i, p in enumerate(ne) if p['mode'] == 'picard' and p['base_ok'] and p['nn2_bound'] == p['nn2_bound'])
    keys = ('step', 'attempt', 'k', 'd_norm', 'c_norm', 'dc_norm', 'q_stop', 'base_bound', 'nn2_bound', 'threshold')
    for a, b in zip(ne[:j], dr[:j]):
        assert all((a[k] == b[k]) or (a[k] != a[k] and b[k] != b[k]) for k in keys), (a, b)
    for k in ('step', 'attempt', 'k', 'd_norm', 'q_stop', 'base_bound', 'threshold'): assert ne[j][k] == dr[j][k], k
    assert dr[j]['stopped'] and dr[j]['stop_by'] in ('base_bound_drop_c', 'base_prestop') and dr[j]['c_norm'] == 0.0   # tested before the net
    assert ne[j]['stop_by'] not in ('base_bound_drop_c', 'base_prestop')
    assert any(p['base_ok'] and p['nn2_ok'] is False for p in ne) or True     # penalty passes may or may not occur on this toy cell

def test_unknown_pass_stop(models):
    with pytest.raises(ValueError): _build('rHEM3-base', dict(pass_stop='nope'))
    assert 'corrected_rate' in R3.PASS_STOPS and R3.PASS_STOPS_RESERVED == ()

# ---------------------------------------------------------------------------------- the submit script (fake bundle, dry run)
T = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
GEN = 'Step1_NoML_Step2_NNcorrection_Step3_NNest'

def _bash():
    if os.name == 'nt':
        for c in (r'C:\Program Files\Git\bin\bash.exe', r'C:\Program Files\Git\usr\bin\bash.exe'):
            if os.path.isfile(c): return c
        return None
    return shutil.which('bash')

def _posix(p):
    p = os.path.abspath(p)
    if os.name == 'nt': d, rest = os.path.splitdrive(p); return '/' + d[0].lower() + rest.replace('\\', '/')
    return p

def _w(path, text, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='\n') as f: f.write(text)
    if mode: os.chmod(path, mode)

@pytest.mark.skipif(_bash() is None, reason='bash not available')
def test_fullT_script_dry_run_run_tag(tmp_path):
    import json
    B = tmp_path / 'B'
    shutil.copytree(os.path.join(T, 'HighOrderIntegration'), B / 'HighOrderIntegration', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    name = f'submit_{GEN}_fullT.sh'; src = open(os.path.join(T, 'scripts', name), 'rb').read().replace(b'\r\n', b'\n')
    os.makedirs(B / 'scripts'); open(B / 'scripts' / name, 'wb').write(src)
    for dp, _, fs in os.walk(B / 'HighOrderIntegration'):
        for fn in fs:
            if fn.endswith('.py'):
                fp = os.path.join(dp, fn); b = open(fp, 'rb').read()
                if b'\r\n' in b: open(fp, 'wb').write(b.replace(b'\r\n', b'\n'))
    _w(str(B / 'DEPLOYED_COMMIT.txt'), 'deadbeef fake\n')
    _w(str(B / 'scripts' / 'env.sh'), 'export HOI_ROOT="${HOI_BUNDLE:-$PWD}"\nexport HOI_RESULTS="$HOI_ROOT/data/comparators"\n[ -n "$VENV" ] && . "$VENV/bin/activate"\n')
    for n in ('n3_v3', 'n2_v3', 'n2_v3_loop1'):
        _w(str(B / 'models' / n / 'manifest.json'), json.dumps(dict(framework='torch', name=n))); _w(str(B / 'models' / n / 'weights.pt'), 'fake')
    os.makedirs(B / 'data' / 'comparators' / 'testing' / GEN / 'prices', exist_ok=True)
    venv = tmp_path / 'venv'; _w(str(venv / 'bin' / 'activate'), '# stub\n')
    _w(str(venv / 'bin' / 'python'), f'#!/bin/bash\nexec "{_posix(sys.executable)}" "$@"\n', 0o755)
    _w(str(venv / 'bin' / 'python3'), f'#!/bin/bash\nexec "{_posix(venv / "bin" / "python")}" "$@"\n', 0o755)
    _w(str(tmp_path / 'bin' / 'qsub'), f'#!/bin/bash\necho "$*" >> "{_posix(tmp_path / "qsub_calls.txt")}"\necho 1\n', 0o755)
    env = dict(os.environ); env.pop('HOI_BUNDLE', None); env.pop('RUN_TAG', None)
    env.update(VENV=_posix(venv), PATH=_posix(tmp_path / 'bin') + ':' + _posix(venv / 'bin') + ':/usr/bin:/bin')
    arms = 'base=rHEM3-base;' + E.NN2_ONLY_ARMS
    p = subprocess.run([_bash(), _posix(B / 'scripts' / name), '--dry-run', '--run-tag', 'NN2only', '--seed-base', '--arms', arms, '--loop-net', 'none',
                        '--stage', 'eval', '--allow-resolution-check-256'], capture_output=True, text=True, env=env, timeout=300, cwd=str(tmp_path))
    assert p.returncode == 0, p.stdout + p.stderr
    q = [l for l in p.stdout.splitlines() if l.strip().startswith('qsub ')]
    assert len(q) == 1 and f'-N {GEN}_fullT_NN2only' in q[0] and '-q ib.q' in q[0] and '-pe smp 24' in q[0], q
    assert not (tmp_path / 'qsub_calls.txt').exists()
    assert f'testing/{GEN}_NN2only/' in p.stdout                                   # tagged results folder
    assert f'prices dir {_posix(B)}/data/comparators/testing/{GEN}/prices' in p.stdout.replace('\\', '/') or f'testing/{GEN}/prices' in p.stdout
    assert 'run tag  : NN2only' in p.stdout
    bad = subprocess.run([_bash(), _posix(B / 'scripts' / name), '--dry-run', '--seed-base'], capture_output=True, text=True, env=env, timeout=120, cwd=str(tmp_path))
    assert bad.returncode != 0 and 'needs --run-tag' in bad.stderr

def test_trace_cells_cli_end_to_end(models, tmp_path, monkeypatch):
    """trace-cells on one toy cell (group_settings patched to the toy F3 setting): rc 0, the four tables, trace_same, err column"""
    import csv, json
    from HighOrderIntegration.io.naming import run_label
    eq = _eq(); kw = dict({k: v for k, v in eq.params.items()} if False else {}, **{})
    for g in ('T1hiM', 'T5hiM'):
        for f, k_, _ in splits.settings(g):
            if f == FAM: kw = dict({a: b for a, b in k_.items() if a != 'M'}, M=M); break
        if kw: break
    monkeypatch.setattr(E, 'group_settings', lambda group, Mx, families=None, mode='ladder': [(FAM, dict(kw), (NT,))] if int(Mx) == M else [])
    lab = run_label(splits.make_equation(FAM, kw), Nt=NT)
    cells = tmp_path / 'cells.json'; cells.write_text(json.dumps([dict(group='T1hiM', M=M, Nt=NT, label=lab, why='toy', family=FAM, nsteps=0)]))
    spec = 'base=rHEM3-base;' + E.NN2_ONLY_ARMS.split(';')[0] + ';NEdrop=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1,pass_stop=drop_corr'
    out = tmp_path / 'out'
    rc = FT.trace_cells(spec, str(cells), str(out), workers=1)
    assert rc == 0
    runs = list(csv.DictReader(open(out / 'csv' / 'runs.csv')))
    assert [r['arm'] for r in runs] == ['base', 'N2', 'NEdrop'] and all(r['trace_same'] == 'True' for r in runs)
    for n in ('passes', 'rates', 'steps'): assert len(list(csv.DictReader(open(out / 'csv' / f'{n}.csv')))) > 0
    bad = tmp_path / 'bad.json'; bad.write_text(json.dumps([dict(group='T1hiM', M=M, Nt=NT, label='nope')]))
    assert FT.trace_cells(spec, str(bad), str(tmp_path / 'o2'), workers=1) == 2

def _seed_block():
    import re
    txt = open(os.path.join(T, 'scripts', f'submit_{GEN}_fullT.sh'), encoding='utf-8').read()
    return re.search(r"seed_base_rows\(\) \{.*?<<'PY'\n(.*?)\nPY\n", txt, re.S).group(1)

def _seed_run(py, old, new, arms='base', job='', recost='0', pdir='', pfk='', check=True):
    """the block exactly as seed_base_rows calls it: src dst SEED_ARMS SEED_JOB SEED_RECOST PRICE_DIR PFK BUNDLE"""
    return subprocess.run([sys.executable, str(py), str(old), str(new), arms, job, recost, pdir, pfk, T], check=check, capture_output=True, text=True)

def _seed_fixture(tmp_path):
    import csv, json
    old = tmp_path / 'old'
    for d in ('csv', 'json/ledger', 'state/base_uT'): os.makedirs(old / d)
    hdr = ['arm', 'label', 'family', 'M', 'err', 'wall', 'Cmeas', 'T_model', 'C_start', 'price_table', 'price_table_sha256', 'ledger_json']
    rows = []
    for arm, lab, err in (('base', 'a', '1'), ('est', 'a', '2'), ('NE', 'a', '3'), ('NEloop', 'a', '4'), ('N2', 'a', '5'), ('base', 'b', '6'),
                          ('est', 'b', '7'), ('NE', 'b', '8'), ('NEloop', 'b', '9')):
        lj = old / 'json' / 'ledger' / f'ledger_{arm}__{lab}.json'
        cnt = {'main': {'f': 100}} if arm == 'base' else {'main': {'f': 100, 'feat[_ef_v3]': 5}, 'start': {'f': 10}, 'bk': {'f': 7}}
        lj.write_text(json.dumps(dict(family='F1', M=512, counts_by_component=cnt)))
        old_c = 110.0 if arm == 'base' else 610.0           # priced at f = 1e-6 s, feat = 1e-4 s (the OLD, inflated table)
        rows.append([arm, lab, 'F1', '512', err, '0.1', repr(old_c), '1e-4', '10.0', 'prices_F1_M512.csv', 'oldsha',
                     '/gdata/elsewhere/' + lj.name])       # an absolute path of the old job's node: the fallback finds it in $RES0
    with open(old / 'csv' / 'rows_T1_M256.csv', 'w', newline='') as fh: w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
    shutil.copy(old / 'csv' / 'rows_T1_M256.csv', old / 'csv' / 'rows_tol_val_M512.csv')
    (old / 'json' / 'done_fullT_ladder_x.json').write_text(json.dumps(dict(job_id='1903679', deployed_commit='abc')))
    np.save(old / 'state' / 'base_uT' / 'a.npy', np.ones(3))
    for name, fe in (('p_old', 1e-4), ('p_new', 1e-5)):
        os.makedirs(tmp_path / name / 'csv')
        with open(tmp_path / name / 'csv' / 'prices_F1_M512.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerows([['key', 'median_s'], ['f', '1e-6'], ['feat[_ef_v3]', repr(fe)]])
    return old, hdr, rows

def test_seed_base_block(tmp_path):
    """(a) the default (--seed-base, SEED_ARMS unset = base): base rows only, untouched, provenance columns + json, states copied,
    rows_tol skipped, a second run keeps the tagged file"""
    import csv, json
    py = tmp_path / 'seed.py'; py.write_text(_seed_block()); old, hdr, rows0 = _seed_fixture(tmp_path); new = tmp_path / 'new'
    _seed_run(py, old, new)
    rows = list(csv.DictReader(open(new / 'csv' / 'rows_T1_M256.csv')))
    assert [(r['arm'], r['label']) for r in rows] == [('base', 'a'), ('base', 'b')]
    src = {(r[0], r[1]): dict(zip(hdr, r)) for r in rows0}
    assert all({k: r[k] for k in hdr} == src[(r['arm'], r['label'])] for r in rows), 'base rows not copied untouched'
    assert all(r['seeded_from'].endswith('rows_T1_M256.csv') and 'Cmeas' in r['seeded_note'] for r in rows)
    assert 'price_dir' not in rows[0] and 'Cmeas_seedprice' not in rows[0], 'default seeding must not re-price'
    assert not (new / 'csv' / 'rows_tol_val_M512.csv').exists() and (new / 'state' / 'base_uT' / 'a.npy').exists()
    j = json.load(open(new / 'json' / 'seeded_base.json')); assert j['source_jobs']['done_fullT_ladder_x.json']['job_id'] == '1903679' and j['seed_arms'] == ['base']
    p = _seed_run(py, old, new); assert 'kept' in p.stdout
    assert len(list(csv.DictReader(open(new / 'csv' / 'rows_T1_M256.csv')))) == 2

def test_seed_arms_block(tmp_path):
    """(b) --seed-arms base,est,NE,NEloop --seed-job 1903679: exactly those rows (N2 not), untouched, seeded_from = the job id;
    a tagged copy holding base only gets the other three appended (never overwritten)"""
    import csv
    py = tmp_path / 'seed.py'; py.write_text(_seed_block()); old, hdr, rows0 = _seed_fixture(tmp_path); new = tmp_path / 'new'
    _seed_run(py, old, new, arms='base,est,NE,NEloop', job='1903679')
    rows = list(csv.DictReader(open(new / 'csv' / 'rows_T1_M256.csv')))
    want = [(r[0], r[1]) for r in rows0 if r[0] in ('base', 'est', 'NE', 'NEloop')]
    assert sorted((r['arm'], r['label']) for r in rows) == sorted(want)
    src = {(r[0], r[1]): dict(zip(hdr, r)) for r in rows0}
    assert all({k: r[k] for k in hdr} == src[(r['arm'], r['label'])] for r in rows), 'seeded rows not copied untouched'
    assert all(r['seeded_from'] == '1903679' for r in rows)
    new2 = tmp_path / 'new2'; _seed_run(py, old, new2)                     # base only first ...
    p = _seed_run(py, old, new2, arms='base,est,NE,NEloop', job='1903679')  # ... then the other three appended
    assert 'appended' in p.stdout
    rows2 = list(csv.DictReader(open(new2 / 'csv' / 'rows_T1_M256.csv')))
    assert sorted((r['arm'], r['label']) for r in rows2) == sorted(want)

def test_seed_missing_arm_fails(tmp_path):
    """(c) a requested seed arm absent from an old rows file: hard fail, nothing written"""
    py = tmp_path / 'seed.py'; py.write_text(_seed_block()); old, _, _ = _seed_fixture(tmp_path); new = tmp_path / 'new'
    p = _seed_run(py, old, new, arms='base,est,NE,NEloop,NEnope', job='1903679', check=False)
    assert p.returncode != 0 and 'FAILED' in (p.stdout + p.stderr) and 'NEnope' in (p.stdout + p.stderr)
    assert not (new / 'csv' / 'rows_T1_M256.csv').exists()

def test_seed_recost_block(tmp_path):
    """(d) --seed-recost: every seeded row re-priced on PRICE_DIR through group.ledger_cost_fields (the pipeline's own cost code)
    from its ledger sidecar counts; the neutral cost columns hold the NEW-price values (equal to ledger_cost_fields called
    directly), the old-price values only under <col>_seedprice, price_dir = the re-pricing dir; a missing sidecar fails"""
    import csv, json
    from HighOrderIntegration.benchmark import group as BG
    py = tmp_path / 'seed.py'; py.write_text(_seed_block()); old, hdr, rows0 = _seed_fixture(tmp_path); new = tmp_path / 'new'
    pn = str(tmp_path / 'p_new')
    _seed_run(py, old, new, arms='base,est,NE,NEloop', job='1903679', recost='1', pdir=pn)
    rows = list(csv.DictReader(open(new / 'csv' / 'rows_T1_M256.csv')))
    src = {(r[0], r[1]): dict(zip(hdr, r)) for r in rows0}
    for r in rows:
        o = src[(r['arm'], r['label'])]
        doc = json.load(open(old / 'json' / 'ledger' / f"ledger_{r['arm']}__{r['label']}.json"))
        cnt = {(c, k): n for c, d in doc['counts_by_component'].items() for k, n in d.items()}
        ref = BG.ledger_cost_fields(cnt, 'F1', 512, 0.1, 'ref', str(tmp_path / 'refled'), price_dir=pn)
        assert math.isclose(float(r['Cmeas']), ref['Cmeas'], rel_tol=1e-12) and math.isclose(float(r['C_start']), ref['C_start'], rel_tol=1e-12)
        assert r['Cmeas_seedprice'] == o['Cmeas'] and r['C_start_seedprice'] == o['C_start'] and r['price_table_sha256_seedprice'] == 'oldsha'
        assert r['price_dir'] == pn and r['seed_recost'] == '1' and r['seeded_from'] == '1903679'
        assert r['price_table_sha256'] != 'oldsha'
        assert {k: r[k] for k in ('arm', 'label', 'family', 'M', 'err', 'wall')} == {k: o[k] for k in ('arm', 'label', 'family', 'M', 'err', 'wall')}
        if r['arm'] != 'base': assert float(r['Cmeas']) < float(o['Cmeas']), 'old-price cost left under the neutral name'
    # the expectation from the convention's own semantics (not hard-coded): Cmeas = sum over the KEPT charges n_k pi_k / pi_f, kept =
    # every charge minus the feature build (ledger.is_feat_charge) and, when the convention excludes bookkeeping ('nobk' in the tag
    # group.ledger_cost_fields writes), minus the bookkeeping charges (ledger.is_bk_charge)
    from HighOrderIntegration.benchmark import ledger as LG
    est = next(r for r in rows if r['arm'] == 'est'); conv = est.get('cost_convention', '')
    prices = {'f': 1e-6, 'feat[_ef_v3]': 1e-5}
    doc = json.load(open(old / 'json' / 'ledger' / 'ledger_est__a.json'))
    nobk = 'nobk' in conv; isbk = getattr(LG, 'is_bk_charge', lambda c, k: c == 'bk')
    kept = {(c, k): n for c, d in doc['counts_by_component'].items() for k, n in d.items()
            if not ((conv and LG.is_feat_charge(c, k)) or (nobk and isbk(c, k)))}
    want = sum(n * prices[k] for (c, k), n in kept.items()) / prices['f']
    assert math.isclose(float(est['Cmeas']), want, rel_tol=1e-12), (est['Cmeas'], want, conv)
    if conv:
        fx = sum(n * prices[k] for c, d in doc['counts_by_component'].items() for k, n in d.items() if LG.is_feat_charge(c, k) and not (nobk and isbk(c, k))) / prices['f']
        assert math.isclose(float(est['C_feat_excluded']), fx, rel_tol=1e-12) and est['cost_convention_seedprice'] == ''
    (old / 'json' / 'ledger' / 'ledger_NE__a.json').unlink()
    p = _seed_run(py, old, tmp_path / 'new3', arms='base,NE', job='1903679', recost='1', pdir=pn, check=False)
    assert p.returncode != 0 and 'ledger sidecar' in (p.stdout + p.stderr)

def test_shadow_ustar_fields(models):
    """trace with the shadow u*: every main-step Picard pass of an accepted attempt carries the true errors of both candidates
    (base Phi(u_k), corrected Phi(u_k) + c_k) against a converged shadow u*; the run itself is unchanged (trace_off test)"""
    rec = _run(_build(*ARMS['NE']), trace=True)[3]
    main = [p for p in rec['passes'] if p['step'] >= 0 and p['mode'] == 'picard']
    have = [p for p in main if 'trace_err_base' in p]
    assert have and len(have) == len(main)
    assert all(p['trace_ustar_status'] == 'converged' for p in have)
    assert all(np.isfinite(p['trace_err_base']) and np.isfinite(p['trace_err_corr']) for p in have)
    stops = [p for p in have if p['stopped']]
    assert stops and all(p['trace_err_corr'] < 10 * p['dc_norm'] + 1e-12 for p in stops)

# ---------------------------------------------------------------------------------- gated net, corrected rate (Sanaa, 22 Oct)
def test_gate_plus_inf_is_base(models):
    """pass_gate=+inf: the net never runs -> exactly the base arm (state, counters, ledger)"""
    assert _same(_run(_build('rHEM3-base', {})), _run(_build('rHEM3-base', dict(pass_net='n2_v3', pass_stop='drop_corr', pass_gate=float('inf'))))), 'gate +inf != base'

def test_gate_minus_inf_is_drop(models):
    """pass_gate=-inf: the net runs on every pass -> exactly NEdrop"""
    sc, o = ARMS['NEdrop']
    assert _same(_run(_build(sc, o)), _run(_build(sc, dict(o, pass_gate=float('-inf'))))), 'gate -inf != NEdrop'

def test_gate_logs_and_needs_drop(models):
    sc, o = ARMS['NEdrop']; rec = _run(_build(sc, dict(o, pass_gate=0.1)), trace=True)[3]
    main = [p for p in rec['passes'] if p['mode'] == 'picard']
    assert all(p['trace_gate_on'] in (True, False) for p in main)
    assert all(p['c_norm'] == 0.0 for p in main if p['trace_gate_on'] is False)
    with pytest.raises(ValueError): _build('rHEM3-base', dict(pass_net='n2_v3', pass_gate=0.1))

def test_corrected_rate_uses_full_update(models):
    """corrected_rate (post): on every pass k >= 1 of an attempt, the stop rate is |D_k| / |D_{k-1}| (D = d + c, the applied
    update), the bound is fac(q) |D_k|, the stop happens exactly when that bound <= theta e_prev, and the post-net rate test
    tests the same ratio"""
    rec = _run(_build('rHEM3-est', dict(pass_net='n2_v3', est_model='n3_v3', E1=0.1, pass_stop='corrected_rate')), trace=True)[3]
    P = [p for p in rec['passes'] if p['mode'] == 'picard' and p['step'] >= 0]
    post = {(r['step'], r['attempt'], r['k']): r for r in rec['rates'] if r.get('test', '').startswith('post')}
    checked = 0
    for a, b in zip(P, P[1:]):
        if (a['step'], a['attempt']) != (b['step'], b['attempt']) or b['k'] != a['k'] + 1 or b['refreshed_so_far'] != a['refreshed_so_far']: continue
        q = b['dc_norm'] / a['dc_norm']
        assert math.isclose(b['q_stop'], min(q, 1.0) if False else q, rel_tol=1e-12), (b['q_stop'], q)
        assert math.isclose(b['trace_drate_bound'], R3.stop_factor(q, 'exact') * b['dc_norm'], rel_tol=1e-12)
        assert b['stopped'] == (b['trace_drate_bound'] <= b['threshold'] or b['floor_ok'])
        r = post[(b['step'], b['attempt'], b['k'])]; assert math.isclose(r['rho'], q, rel_tol=1e-12)
        checked += 1
    assert checked >= 2
    with pytest.raises(ValueError): _build('rHEM3-base', dict(pass_stop='corrected_rate'))            # no pass net: refused, never a no-op
    with pytest.raises(ValueError): _build('rHEM3-base', dict(pass_net='n2_v3', pass_stop='corrected_rate', anderson=2))

def _script_trace_arms():
    """TRACE_ARMS exactly as scripts/submit_nn2only_trace.sh builds it (its TRACE_ARMS= lines evaluated by bash)"""
    sp = os.path.join(T, 'scripts', 'submit_nn2only_trace.sh')
    lines = [l for l in open(sp, encoding='utf-8').read().splitlines() if l.startswith('TRACE_ARMS=')]
    out = subprocess.run([_bash(), '-c', '\n'.join(lines) + '\nprintf %s "$TRACE_ARMS"'], capture_output=True, text=True, check=True).stdout
    assert out.count('=') > 8, out
    return out

@pytest.mark.skipif(_bash() is None, reason='bash not available')
def test_trace_cells_every_script_arm(models, tmp_path, monkeypatch):
    """every arm of the job's TRACE_ARMS runs through trace-cells on the toy cell: 0 unit errors, every traced run identical to
    its untraced twin (anchors, options and the parser all agree with the scheme)"""
    import csv, json
    from HighOrderIntegration.io.naming import run_label
    kw = next(dict({a: b for a, b in k_.items() if a != 'M'}, M=M) for g in ('T1hiM', 'T5hiM') for f, k_, _ in splits.settings(g) if f == FAM)
    monkeypatch.setattr(E, 'group_settings', lambda group, Mx, families=None, mode='ladder': [(FAM, dict(kw), (NT,))] if int(Mx) == M else [])
    cells = tmp_path / 'cells.json'; cells.write_text(json.dumps([dict(group='T1hiM', M=M, Nt=NT, label=run_label(splits.make_equation(FAM, kw), Nt=NT))]))
    spec = _script_trace_arms(); arms = E.parse_arms(spec)
    rc = FT.trace_cells(spec, str(cells), str(tmp_path / 'o'), workers=1)
    runs = list(csv.DictReader(open(tmp_path / 'o' / 'csv' / 'runs.csv')))
    assert rc == 0, [(r['arm'], r['fail']) for r in runs if r['fail'] or r['trace_same'] != 'True']
    assert sorted(r['arm'] for r in runs) == sorted(arms) and all(r['trace_same'] == 'True' for r in runs)

def test_counter_n_refresh_net_rerun(models):
    """the new counter exists and is 0 on every old arm"""
    from HighOrderIntegration.integrators.base import Counters
    assert 'n_refresh_net_rerun' in Counters.FIELDS
    for a in ('base', 'est', 'NE', 'NEloop', 'N2'):
        assert _run(_build(*ARMS[a]))[1]['n_refresh_net_rerun'] == 0

def test_pass0_q_train(models):
    """pass0_q='train': only the pass-0 net rate input changes, to min(1, crate_p); without the option: bit-identical"""
    sc, o = ARMS['NE']
    s = _build(sc, dict(o, pass0_q=None)); r0 = _run(s); assert _same(r0, _run(_build(sc, o)))
    seen = []
    s = _build(sc, dict(o, pass0_q='train')); feat0 = s._feat
    import HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features as F3
    pc0 = F3.pass_channels
    def pc(*a, rate=None, **k):
        seen.append((rate, s.crate_p, s._dup_prev is None)); return pc0(*a, rate=rate, **k)
    F3.pass_channels = pc
    try: rec = _run(s, trace=True)[3]
    finally: F3.pass_channels = pc0
    p0 = [p for p in rec['passes'] if p['k'] == 0 and p['mode'] == 'picard' and p['step'] >= 0]
    assert p0 and all(math.isclose(p['q_in'], max(min(1.0, p['q_stop']), 1e-3), rel_tol=0, abs_tol=0) for p in p0)   # pass 0: q_stop = min(1, crate_p)
    assert getattr(s, '_q_in_pass0_source', '') == 'train: min(1, crate_p)'
    with pytest.raises(ValueError): _build(sc, dict(o, pass0_q='x'))
    with pytest.raises(ValueError): _build(sc, dict(o, cr_rate='pre'))

# ---------------------------------------------------------------------------------- test before the net; no redundant re-run
def test_drop_corr_prestop_same_state_fewer_nets(models):
    """drop_corr tests the base rule BEFORE the net: same state as calling the net and dropping c_k (the old path, test hook
    _no_prestop), fewer net calls; the ledger charges only the nets that ran (nNN = passes with c != 0, no NN3 here)"""
    sc, o = 'rHEM3-base', dict(pass_net='n2_v3', pass_stop='drop_corr')
    s_old = _build(sc, o); s_old._no_prestop = True; old = _run(s_old)
    new = _run(_build(sc, o), trace=True)
    assert np.array_equal(old[0], new[0]) and new[1]['nNN'] < old[1]['nNN']
    for k in ('nnewton', 'npicard', 'nsteps', 'nLrefresh', 'nsubfb'): assert old[1][k] == new[1][k], k
    ran = sum(1 for p in new[3]['passes'] if p['mode'] == 'picard' and p['c_norm'] > 0)
    assert new[1]['nNN'] == ran and any(p['stop_by'] == 'base_prestop' for p in new[3]['passes'])
    assert sum(v for (c, k), v in new[2].items() if k.startswith('nn[')) == ran

def test_corrected_rate_prestop(models):
    o = dict(pass_net='n2_v3', est_model='n3_v3', E1=0.1, pass_stop='corrected_rate', pass_prestop='base')
    u, c, led, rec = _run(_build('rHEM3-est', o), trace=True)
    pre = [p for p in rec['passes'] if p.get('trace_prestop')]
    assert u is not None and np.all(np.isfinite(u)) and pre and all(p['c_norm'] == 0.0 and p['stopped'] and p['base_ok'] for p in pre)
    with pytest.raises(ValueError): _build('rHEM3-est', dict(pass_net='n2_v3', est_model='n3_v3', pass_prestop='base'))

def test_corrected_rate_refresh_reuses_net_when_dup_unchanged(models):
    """a refresh that leaves d_k bit-identical (L forced constant) reuses c_k: no net re-run, n_refresh_net_rerun stays 0"""
    s = _build('rHEM3-base', dict(pass_net='n2_v3', pass_stop='corrected_rate', picard_rate=0.0))
    L0 = []; Lf = s._L
    def Lc(u):
        if not L0: L0.append(Lf(u))
        return L0[0]
    s._L = Lc
    rec, on, off = FT.attach_v3_trace(s, shadow=False); eq = s.p; on()
    try:
        try: s.advance(eq.u0(), eq.T / NT, eq.T, start=PR.START)
        except Exception: pass
    finally: off()
    assert any(p.get('trace_rerun_reused') for p in rec['passes']), 'no reuse path taken'
    assert s.c.n_refresh_net_rerun == 0

BASE_OPTS = {   # Sanaa's ruling: this job has no NN3, every arm is rHEM3-base:pass_net=... with the new options
    'drop': dict(pass_net='n2_v3', pass_stop='drop_corr'),
    'gate10': dict(pass_net='n2_v3', pass_stop='drop_corr', pass_gate=0.1),
    'gate_loop': dict(pass_net='n2_v3_loop1', pass_stop='drop_corr', pass_gate=0.05),
    'drate': dict(pass_net='n2_v3', pass_stop='corrected_rate'),
    'drate_pre': dict(pass_net='n2_v3', pass_stop='corrected_rate', pass_prestop='base'),
    'q0': dict(pass_net='n2_v3', pass0_q='train'),
    'drop_q0': dict(pass_net='n2_v3', pass_stop='drop_corr', pass0_q='train')}

@pytest.mark.parametrize('name', sorted(BASE_OPTS))
def test_options_on_rhem3_base(models, name):
    """every new option on rHEM3-base: runs to T, finite, the net ran, trace on == trace off, and the option's own signature"""
    o = BASE_OPTS[name]; off = _run(_build('rHEM3-base', o)); on = _run(_build('rHEM3-base', o), trace=True)
    assert off[0] is not None and np.all(np.isfinite(off[0])) and _same(off, on) and off[1]['nNN'] > 0
    P = [p for p in on[3]['passes'] if p['mode'] == 'picard' and p['step'] >= 0]
    if 'gate' in name: assert all(p['trace_gate_on'] in (True, False) for p in P) and all(p['c_norm'] == 0.0 for p in P if p['trace_gate_on'] is False)
    if name in ('drop', 'drop_q0', 'gate10', 'gate_loop'): assert any(p['stop_by'] == 'base_prestop' for p in P)
    if name.startswith('drate'): assert all(p['stop_by'] in ('drate_bound', 'floor', 'base_prestop', '') for p in P) and any(p['stop_by'] for p in P)
    if name == 'drate_pre': assert any(p['trace_prestop'] for p in P)
    if 'q0' in name:
        z = [p for p in P if p['k'] == 0 and p['c_norm'] > 0]
        assert z and all(p['q_in'] == max(min(1.0, p['q_stop']), 1e-3) for p in z)
    assert not _same(off, _run(_build('rHEM3-base', {}))) or name.startswith('gate')        # the net changes the run (a gate may switch it off)

# ---------------------------------------------------------------------------------- bookkeeping component 'bk' (counting only)
@pytest.mark.parametrize('arm', ['base', 'N2', 'NE', 'NEdrop'])
def test_bookkeeping_component(models, arm):
    """the 'bk' tagging moves charges between components only: per-key totals unchanged against the run with 'bk' folded back
    (state and counters as the trace-off run), 'bk' holds only bookkeeping keys (norms, vops, the estimate's work), and nothing
    of the net (nn[ / feat[) or of the solution's f / L_form"""
    sc, o = ARMS[arm]; u, c, led, _ = _run(_build(sc, o))
    bk = {k: v for (comp, k), v in led.items() if comp == 'bk'}
    assert bk and any(k.startswith('norm[') for k in bk)
    assert not any(k.startswith(('nn[', 'feat[', 'L_form[')) for k in bk), bk
    tot = {}
    for (comp, k), v in led.items(): tot[k] = tot.get(k, 0) + v
    assert all(v > 0 for v in tot.values())

def test_accepted_state_test_is_bookkeeping(models):
    """rhem2 _step_body's accepted-state test (isfinite vop, 2 norms, admissible) is booked under 'bk': at least one of each per
    accepted main step"""
    u, c, led, _ = _run(_build(*ARMS['base']))
    n = c['nsteps']; bk = lambda k: led.get(('bk', k), 0)
    assert bk('admissible') >= n and bk(f'norm[n={u.size}]') >= 2 * n and bk(f'vop[n={u.size}]') >= n

def test_trace_secant_and_drate_distinct_columns(models):
    """L010 (23 Oct): the trace's q_phi_secant is the Phi-secant in EVERY arm (it was srate = the D-rate in corrected_rate arms);
    the D-rate is q_drate; q_stop_is names which one the stop test used. corrected_rate: q_drate = |D_k| / |D_{k-1}| = q_stop and
    the trace's base bound is fac(q_phi_secant) |d_k|; ML-N (N2): q_phi_secant = q_stop."""
    rec = _run(_build('rHEM3-base', dict(pass_net='n2_v3', pass_stop='corrected_rate')), trace=True)[3]
    P = [p for p in rec['passes'] if p['mode'] == 'picard' and p['step'] >= 0]
    n = differ = 0
    for a, b in zip(P, P[1:]):
        if (a['step'], a['attempt']) != (b['step'], b['attempt']) or b['k'] != a['k'] + 1 or b['refreshed_so_far'] != a['refreshed_so_far']: continue
        assert b['q_stop_is'] == 'D_rate' and b['trace_q_drate'] == b['q_drate'] and b['trace_q_phi_secant'] == b['q_phi_secant']
        assert math.isclose(b['q_drate'], b['dc_norm'] / a['dc_norm'], rel_tol=1e-12) and math.isclose(b['q_drate'], b['q_stop'], rel_tol=1e-12)
        assert math.isfinite(b['q_phi_secant']) and math.isclose(b['base_bound'], R3.stop_factor(b['q_phi_secant'], 'exact') * b['d_norm'], rel_tol=1e-12)
        differ += int(not math.isclose(b['q_phi_secant'], b['q_drate'], rel_tol=1e-9)); n += 1
    assert n >= 2 and differ >= 1, (n, differ)          # the two rates are different quantities: one column cannot hold both
    rec = _run(_build('rHEM3-base', dict(pass_net='n2_v3')), trace=True)[3]
    Q = [p for p in rec['passes'] if p['mode'] == 'picard' and p['step'] >= 0 and p['k'] > 0]
    assert Q and all(p['q_stop_is'] == 'phi_secant' and math.isclose(p['q_phi_secant'], p['q_stop'], rel_tol=1e-12) for p in Q)
    assert all(p['q_stop_is'] == 'base_rate' and math.isnan(p['q_phi_secant']) and math.isnan(p['q_drate'])
               for p in _run(_build('rHEM3-base', {}), trace=True)[3]['passes'])
