"""tests/test_submit_nn2_high_q_throughout_curves.py -- machine checks on scripts/submit_nn2_high_q_throughout_curves.sh (26 Oct 2026).

Static: bash -n syntax; LF only; no ibamd / h_vmem outside comments; '#$ -q ib.q', '-pe smp 4', '-N nn2_hqthr_curves'; the header says it
supersedes the plots-only rerun bundle and carries the bash (&&) and csh (;) one-liners (sha256sum zip, unzip, rm, cd bundle, manifest
check, dry run, qsub, in that order); the guarded list names the 8 benchmark modules; the identity glob excludes the plots-rerun identity;
the run-folder suffix equals high_q_throughout_curves.RUN_SUFFIX (skipped while that module is not written).
Mock dry run: a fake main bundle root D (identity + job 1904083's copy, raw work WR with the 7 case folders each holding a rows file, a
plots-rerun identity decoy) with the bundle in its OWN folder D/HOI_nn2_high_q_throughout_curves_20261026/ (stub package, sha256
manifest), VENV/bin/python3 forwarding to this interpreter. --dry-run exits 0, calls the stub driver once with --dry-run and the right
inputs, and writes nothing under D; a tampered guarded file, an unlisted module, a missing case folder, an existing output folder and a
job start without JOB_ID are refused (exit 2). Skipped cleanly when Git Bash is not available.
Run from P: python -m pytest tests/test_submit_nn2_high_q_throughout_curves.py -q"""
import hashlib
import importlib
import os
import re
import shutil
import subprocess
import sys

import pytest

T = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SCRIPT = os.path.join(T, 'scripts', 'submit_nn2_high_q_throughout_curves.sh')
ME = 'submit_nn2_high_q_throughout_curves.sh'
BNAME = 'HOI_nn2_high_q_throughout_curves_20261026'
ZIP = BNAME + '.zip'
MANIFEST = 'nn2_high_q_throughout_curves_manifest.sha256'
C = 'Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/high_q_throughout_test_cases'
SUFFIX = 'all_rungs_curves'
MODULES = ('high_q_throughout_curves', 'high_q_throughout', 'high_q_vs_q', 'high_q_cost_error', 'high_q_plots', 'arm_plots', 'arm_tree',
           'generalisation')
CASES = ('buckley_leverett_dense_step_ladder', 'buckley_leverett_longer_time_window_T0p5', 'buckley_leverett_low_diffusion_sharp_fronts',
         'bistable_burgers_two_front_start', 'bistable_burgers_two_front_start_more_diffusive', 'burgers_steep_shock',
         'zeldovich_stiff_reaction_control')
ARMF = ('base_picard_no_net', 'inloop_net_Dk_stop_gate_q0p2')
RUNF = 'run_2026-10-26_2001_rules_g6_20261023'
MSHA = 'a1bbb7c42d47af9788cdb0cee76d15afbee708e9d4a654ec37dc0c57698b27f7'
IDENT = (f'manifest_sha256 {MSHA}\nrun_date 2026-10-26\nrun_time 2001\ncost_convention nofeat_nobk_arith_v1\nscheme_rules g6_20261023\n'
         'arms base=x;N2loop_Drate_gate20=y\n')


def _find_bash():
    if os.name == 'nt':   # Git Bash only; System32\bash.exe is WSL and would not see the Windows temp paths
        for c in (r'C:\Program Files\Git\bin\bash.exe', r'C:\Program Files\Git\usr\bin\bash.exe'):
            if os.path.isfile(c):
                return c
        w = shutil.which('bash')
        return w if w and 'system32' not in w.lower() else None
    return shutil.which('bash')


BASH = _find_bash()


def _posix(p):
    p = os.path.abspath(p)
    if os.name == 'nt':
        d, rest = os.path.splitdrive(p)
        return '/' + d[0].lower() + rest.replace('\\', '/')
    return p


def _L(path):
    """Windows long-path form (the fake tree is deeper than MAX_PATH = 260)"""
    path = os.path.abspath(str(path))
    if os.name == 'nt' and not path.startswith('\\\\?\\'):
        return '\\\\?\\' + path
    return path


def _write(path, text, mode=None):
    path = _L(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='\n') as f:
        f.write(text)
    if mode:
        os.chmod(path, mode)


def _raw():
    with open(SCRIPT, 'rb') as f:
        return f.read()


def _text():
    return _raw().replace(b'\r\n', b'\n').decode('utf-8')


def _code_lines():
    return [ln for ln in _text().splitlines() if not ln.lstrip().startswith('#')]


# ------------------------------------------------------------------ static checks
@pytest.mark.skipif(BASH is None, reason='bash not available')
def test_bash_syntax():
    p = subprocess.run([BASH, '-n', _posix(SCRIPT)], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr


def test_lf_only():
    assert b'\r' not in _raw(), 'CRLF / CR in the job script (the deliverable is LF only)'


def test_no_ibamd_no_hvmem_outside_comments():
    bad = [ln for ln in _code_lines() if 'ibamd' in ln or 'h_vmem' in ln]
    assert not bad, bad


def test_sge_header():
    lines = _text().splitlines()
    assert lines[0] == '#!/bin/bash'
    for want in ('#$ -q ib.q', '#$ -pe smp 4', '#$ -N nn2_hqthr_curves', '#$ -cwd'):
        assert want in lines, want


def test_header_supersedes_plots_rerun():
    hdr = '\n'.join(ln for ln in _text().splitlines() if ln.startswith('#'))
    assert 'SUPERSEDES the plots-only rerun bundle HOI_nn2_high_q_throughout_plots_rerun_20261026' in hdr
    assert 'do NOT run that one' in hdr


def test_header_one_liners():
    hdr = [ln for ln in _text().splitlines() if ln.startswith('#')]
    for shell, sep in (('bash:', ' && '), ('csh :', ' ; ')):
        ls = [ln for ln in hdr if ln.lstrip('# ').startswith(shell)]
        assert len(ls) == 1, f'one {shell} one-liner expected, got {ls}'
        steps = ls[0].lstrip('# ')[len(shell):].strip().split(sep)
        want = [f'cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator', f'sha256sum {ZIP}',
                f'unzip -o -q {ZIP}', f'rm -f {ZIP}', f'cd {BNAME}', f'sha256sum -c --quiet scripts/{MANIFEST}',
                f'bash scripts/{ME} --dry-run', f'qsub -cwd scripts/{ME}']
        assert steps == want, steps


def test_guarded_list_and_manifest():
    m = re.search(r'^GUARDED="([^"]*)"', _text(), re.M)
    assert m, 'no GUARDED= line'
    assert set(m.group(1).split()) == {f'HighOrderIntegration/benchmark/{n}.py' for n in MODULES}
    assert f'MANIFEST_REL=scripts/{MANIFEST}\n' in _text()
    assert 'PYMOD=HighOrderIntegration.benchmark.high_q_throughout_curves\n' in _text()


def test_identity_excludes_plots_rerun():
    t = _text()
    assert 'job_identity_bundle_*.txt' in t and 'job_identity_plots_rerun_bundle_*) continue' in t


def test_ok_marker_and_suffix_line():
    t = _text()
    assert f'SUFFIX={SUFFIX}\n' in t
    assert 'echo "ALL HIGH-Q THROUGHOUT CURVES OK"' in t and "grep -q '^ALL HIGH-Q THROUGHOUT CURVES OK$'" in t


def test_suffix_matches_module():
    sys.path.insert(0, T)
    try:
        M = importlib.import_module('HighOrderIntegration.benchmark.high_q_throughout_curves')
    except ImportError as e:
        pytest.skip(f'high_q_throughout_curves not importable yet: {e}')
    finally:
        sys.path.remove(T)
    if not hasattr(M, 'RUN_SUFFIX'):
        pytest.skip('high_q_throughout_curves has no RUN_SUFFIX yet')
    assert M.RUN_SUFFIX == SUFFIX


def test_arm_folders_match_arm_tree():
    sys.path.insert(0, T)
    try:
        A = importlib.import_module('HighOrderIntegration.benchmark.arm_tree')
    finally:
        sys.path.remove(T)
    assert (A.ARMS['base']['folder'], A.ARMS['N2loop_Drate_gate20']['folder']) == ARMF
    assert f'ARM_FOLDERS_EXPECT="{" ".join(ARMF)}"' in _text()
    assert f'CASES_EXPECT="{" ".join(CASES)}"' in _text()


# ------------------------------------------------------------------ mock dry run
STUB = '''import os, sys
RUN_SUFFIX = %r
C = %r
CASES = %r
ARMF = %r
def _w(p, txt):
    if os.name == 'nt': p = '\\\\\\\\?\\\\' + os.path.abspath(p)    # the fake tree is deeper than MAX_PATH
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f: f.write(txt)
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    with open(os.environ['HQC_STUB_RECORD'], 'a') as f:
        f.write('\\t'.join(argv) + '\\n')
    if '--dry-run' in argv:
        print('stub high_q_throughout_curves: dry run'); return 0
    a = lambda k: argv[argv.index(k) + 1]
    R, nr = a('--root'), 'run_%%s_%%s_rules_g6_20261023_%%s' %% (a('--run-date'), a('--run-time'), RUN_SUFFIX)
    mode = os.environ.get('HQC_STUB_MODE', '')
    _w(os.path.join(R, 'png', C, 'all_cases_vs_q', nr, 'cost_vs_q', 'all.png'), 'png')
    for c in CASES:
        for arm in ARMF:
            if 'readme' in mode: _w(os.path.join(R, 'png', C, c, arm, 'README.txt'), 'arm readme')
            _w(os.path.join(R, 'png', C, c, arm, nr, 'curves', 'x.png'), 'png')
    old = os.path.join(R, 'png', C, CASES[0], ARMF[0], 'run_old', 'old.png')
    if 'stray' in mode: _w(os.path.join(R, 'png', C, CASES[0], ARMF[0], 'notes.txt'), 'stray')
    if 'modify' in mode: _w(old, 'a different, longer content')
    if 'delete' in mode: os.remove('\\\\\\\\?\\\\' + os.path.abspath(old) if os.name == 'nt' else old)
    print('stub high_q_throughout_curves: run')
    return 0
if __name__ == '__main__':
    sys.exit(main())
''' % (SUFFIX, C, CASES, ARMF)
STUB_HQ = '''import sys
CASES = %r
if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'campaign': print(%r)
    elif cmd == 'cases':
        for c in CASES: print(c, '- QX F8 - 1024')
    else: sys.exit(2)
''' % (CASES, C)
STUB_AT = '''ARMS = {'base': {'folder': %r}, 'N2loop_Drate_gate20': {'folder': %r}}
def folder(k): return ARMS[k]['folder']
''' % ARMF


@pytest.fixture()
def tree():
    if BASH is None:
        pytest.skip('bash not available')
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp(prefix='hqt'))   # short base: the fake tree is deep
    D = root / 'D'
    R = D / 'data' / 'comparators' / 'testing'
    _write(str(R / 'json' / C / f'job_identity_bundle_{MSHA[:16]}.txt'), IDENT)
    _write(str(R / 'json' / C / 'job_identity_plots_rerun_bundle_ffffffffffffffff.txt'), IDENT)   # decoy: must be ignored
    _write(str(R / 'log' / C / 'job_1904083' / 'identity.txt'), IDENT)
    _write(str(R / 'png' / C / CASES[0] / ARMF[0] / 'run_old' / 'old.png'), 'old png')     # an earlier run's file
    WR = R / 'csv' / C / 'all_cases_stop_trace_and_raw_runs' / RUNF
    for c in CASES:
        _write(str(WR / c / 'csv' / 'rows_QX_M1024.csv'), 'family,setting\nF8,s0\n')
    B = D / BNAME
    files = {f'scripts/{ME}': _text()}
    files['HighOrderIntegration/__init__.py'] = ''
    files['HighOrderIntegration/benchmark/__init__.py'] = ''
    for n in MODULES:
        files[f'HighOrderIntegration/benchmark/{n}.py'] = {'high_q_throughout_curves': STUB, 'high_q_throughout': STUB_HQ,
                                                           'arm_tree': STUB_AT}.get(n, f'# stub {n}\n')
    for rel, txt in files.items():
        _write(str(B / rel), txt)
    man = ''.join(f'{hashlib.sha256(txt.encode()).hexdigest()}  {rel}\n' for rel, txt in sorted(files.items()))
    _write(str(B / 'scripts' / MANIFEST), man)
    venv = root / 'venv'
    _write(str(venv / 'bin' / 'activate'), '# stub\n')
    _write(str(venv / 'bin' / 'python3'), f'#!/bin/bash\nexec "{_posix(sys.executable)}" "$@"\n', 0o755)
    _write(str(root / 'bin' / 'qsub'), f'#!/bin/bash\necho called >> "{_posix(root / "qsub_calls.txt")}"\n', 0o755)
    return dict(root=root, D=D, B=B, R=R, WR=WR, venv=venv)


def _run(tree, *args, job_id=None, mode=''):
    env = dict(os.environ)
    for k in ('HOI_BUNDLE', 'JOB_ID', 'NSLOTS', 'SGE_O_WORKDIR', 'SGE_STDOUT_PATH', 'PYTHONPATH'):
        env.pop(k, None)
    if job_id:
        env['JOB_ID'] = job_id
    env.update(HQC_STUB_MODE=mode, TMPDIR=_posix(tree['root']), VENV=_posix(tree['venv']), HQC_STUB_RECORD=str(tree['root'] / 'stub_calls.txt'),
               PATH=_posix(tree['root'] / 'bin') + ':' + _posix(tree['venv'] / 'bin') + ':/usr/bin:/bin')
    return subprocess.run([BASH, f'scripts/{ME}', *args], capture_output=True, text=True, env=env, timeout=180, cwd=str(tree['B']))


def _listing(d):
    out = []
    for dp, dns, fs in os.walk(_L(d)):
        dns[:] = [x for x in dns if x != '__pycache__']
        for fn in fs:
            fp = os.path.join(dp, fn)
            st = os.stat(fp)
            out.append((os.path.relpath(fp, _L(d)), st.st_size, st.st_mtime_ns))
        out.append((os.path.relpath(dp, _L(d)), 'dir', 0))
    return sorted(out, key=str)


def test_mock_dry_run_ready_and_writes_nothing(tree):
    before = _listing(tree['D'])
    p = _run(tree, '--dry-run')
    assert p.returncode == 0, f'rc={p.returncode}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}'
    assert 'READY' in p.stdout.splitlines()[-1]
    tail = '/' + tree['root'].name + '/D'                       # Git Bash may show the temp folder as /tmp/...
    assert re.search(r'^bundle root: \S*' + re.escape(tail + '/' + BNAME) + r'  \(from PWD\)$', p.stdout, re.M), p.stdout
    assert re.search(r'^main bundle root: \S*' + re.escape(tail) + '$', p.stdout, re.M), p.stdout
    newrun = re.search(rf'run_\d{{4}}-\d\d-\d\d_\d{{4}}_rules_g6_20261023_{SUFFIX}', p.stdout)
    assert newrun
    outs = [ln.strip() for ln in p.stdout.splitlines() if ln.strip().endswith(newrun.group(0) + '/')]
    assert len(outs) == 7 * 2 * 3 + 4, outs
    for c in CASES:
        for a in ARMF:
            for t in ('png', 'csv', 'json'):
                assert any(o.endswith(f'testing/{t}/{C}/{c}/{a}/{newrun.group(0)}/') for o in outs), (c, a, t)
    for t in ('png', 'csv', 'json', 'log'):
        assert any(o.endswith(f'testing/{t}/{C}/all_cases_vs_q/{newrun.group(0)}/') for o in outs), t
    assert _listing(tree['D']) == before, 'the dry run wrote under the main bundle root'
    assert not (tree['root'] / 'qsub_calls.txt').exists(), 'qsub called by a dry run'
    calls = (tree['root'] / 'stub_calls.txt').read_text().splitlines()
    assert len(calls) == 1, calls
    a = calls[0].split('\t')
    assert '--dry-run' in a and a[a.index('--job-id') + 1] == 'DRYRUN'
    norm = lambda s: s.replace('\\', '/').rstrip('/')
    assert norm(a[a.index('--raw') + 1]).endswith(f'testing/csv/{C}/all_cases_stop_trace_and_raw_runs/{RUNF}')
    assert norm(a[a.index('--root') + 1]).endswith('D/data/comparators/testing')
    assert re.fullmatch(r'\d{4}-\d\d-\d\d', a[a.index('--run-date') + 1]) and re.fullmatch(r'\d{4}', a[a.index('--run-time') + 1])


def test_mock_tampered_guarded_file_refused(tree):
    with open(_L(tree['B'] / 'HighOrderIntegration' / 'benchmark' / 'generalisation.py'), 'a', newline='\n') as f:
        f.write('# edited after packaging\n')
    p = _run(tree, '--dry-run')
    assert p.returncode == 2 and 'do not match' in p.stderr, p.stderr
    assert not (tree['root'] / 'stub_calls.txt').exists()


def test_mock_unlisted_module_refused(tree):
    _write(str(tree['B'] / 'HighOrderIntegration' / 'benchmark' / 'stale.py'), '# stale\n')
    p = _run(tree, '--dry-run')
    assert p.returncode == 2 and 'NOT in' in p.stderr, p.stderr


def test_mock_missing_case_rows_refused(tree):
    shutil.rmtree(_L(tree['WR'] / 'burgers_steep_shock'))
    p = _run(tree, '--dry-run')
    assert p.returncode == 2 and 'burgers_steep_shock: no csv/rows_*_M*.csv' in p.stderr, p.stderr
    assert not (tree['root'] / 'stub_calls.txt').exists()


def test_mock_identity_copy_mismatch_refused(tree):
    _write(str(tree['R'] / 'log' / C / 'job_1904083' / 'identity.txt'), IDENT + 'extra x\n')
    p = _run(tree, '--dry-run')
    assert p.returncode == 2 and 'was not written by job 1904083' in p.stderr, p.stderr


def test_mock_only_plots_rerun_identity_refused(tree):
    os.remove(_L(tree['R'] / 'json' / C / f'job_identity_bundle_{MSHA[:16]}.txt'))
    p = _run(tree, '--dry-run')
    assert p.returncode == 2 and 'expected ONE identity' in p.stderr and '(found 0)' in p.stderr, p.stderr


def test_mock_existing_output_folder_refused(tree):
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc)
    # the script stamps its own UTC minute; plant the folder for this minute and the next (a minute boundary may pass)
    for dt in (now, now + datetime.timedelta(minutes=1)):
        nr = f'run_{dt:%Y-%m-%d}_{dt:%H%M}_rules_g6_20261023_{SUFFIX}'
        os.makedirs(_L(tree['R'] / 'png' / C / 'all_cases_vs_q' / nr), exist_ok=True)
    p = _run(tree, '--dry-run')
    assert p.returncode == 2 and 'exists already' in p.stderr, p.stderr


def test_mock_job_start_without_job_id_refused(tree):
    p = _run(tree)
    assert p.returncode == 2 and 'this is a job script' in p.stderr, p.stderr
    assert not (tree['root'] / 'stub_calls.txt').exists()


# ------------------------------------------------------------------ mock JOB runs: the old-files check
def _job(tree, mode):
    p = _run(tree, job_id='777', mode=mode)
    return p, p.stdout + p.stderr


def test_mock_job_new_arm_readmes_allowed(tree):
    """the png campaign tree is new on mseas: per-arm README.txt files appear outside NEWRUN; that alone is OK"""
    p, out = _job(tree, 'readme')
    assert p.returncode == 0, out
    assert 'ALL HIGH-Q THROUGHOUT CURVES OK' in out and '14 new (only arm README.txt allowed)' in out, out
    assert re.search(r'TOTAL PNG: 15$', out, re.M), out
    nr = re.search(rf'run_\d{{4}}-\d\d-\d\d_\d{{4}}_rules_g6_20261023_{SUFFIX}', out).group(0)
    assert os.path.isfile(_L(tree['R'] / 'log' / C / 'all_cases_vs_q' / nr / 'OUTPUTS.txt'))


def test_mock_job_no_new_files_ok(tree):
    p, out = _job(tree, '')
    assert p.returncode == 0 and '0 new (only arm README.txt allowed)' in out, out


def test_mock_job_stray_new_file_fails(tree):
    p, out = _job(tree, 'readme,stray')
    assert p.returncode == 1 and 'UNEXPECTED new files' in out and 'notes.txt' in out and 'unexpected-new-files' in out, out
    assert 'ALL HIGH-Q THROUGHOUT CURVES OK' not in out


def test_mock_job_modified_old_file_fails(tree):
    p, out = _job(tree, 'readme,modify')
    assert p.returncode == 1 and 'CHANGED or DELETED: 1' in out and 'old-files-changed' in out and 'old.png' in out, out


def test_mock_job_deleted_old_file_fails(tree):
    p, out = _job(tree, 'delete')
    assert p.returncode == 1 and 'CHANGED or DELETED: 1' in out and 'old-files-changed' in out, out
