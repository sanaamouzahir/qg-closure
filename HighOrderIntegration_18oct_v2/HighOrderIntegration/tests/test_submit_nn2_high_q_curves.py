"""tests/test_submit_nn2_high_q_curves.py -- machine checks on scripts/submit_nn2_high_q_curves.sh (26 Oct 2026).

Static: bash -n syntax; LF only; no ibamd / h_vmem outside comments; '#$ -q ib.q'; the header carries the bash and csh one-liners
(unzip -o -q <zip> && rm -f <zip>); the guarded list names the 7 benchmark modules; the run-folder suffix equals
high_q_curves.RUN_SUFFIX (skipped while that module is not written).
Mock dry run: a fake main bundle root D (identity files, tables, raw work, arm folder) with the bundle in its OWN folder
D/HOI_nn2_high_q_curves_20261026/ (stub package of the 7 modules, sha256 manifest), VENV/bin/python forwarding to this interpreter.
--dry-run exits 0, calls the stub driver with --dry-run and the right inputs, and writes nothing under D; a tampered guarded file and a
job start without JOB_ID are refused (exit 2). Skipped cleanly when Git Bash is not available.
Run from P: python -m pytest tests/test_submit_nn2_high_q_curves.py -q"""
import hashlib
import importlib
import os
import re
import shutil
import subprocess
import sys

import pytest

T = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SCRIPT = os.path.join(T, 'scripts', 'submit_nn2_high_q_curves.sh')
ME = 'submit_nn2_high_q_curves.sh'
BNAME = 'HOI_nn2_high_q_curves_20261026'
ZIP = BNAME + '.zip'
MODEL = 'Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only'
MAIN_SUB = 'full_T_test_groups_1_and_5'
GEN_SUB = 'NN2_generalisation_high_q_test_cases'
ARM_FOLDER = 'inloop_net_Dk_stop_gate_q0p2'
SUFFIX = 'high_q_cases_all_rungs_curves'
MODULES = ('high_q_curves', 'high_q_vs_q', 'high_q_cost_error', 'high_q_plots', 'arm_plots', 'arm_tree', 'generalisation')
RUNF_M = 'run_2026-10-24_rules_g6_20261023'
RUNF_G = 'run_2026-10-23_rules_g6_20261023'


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
    for want in ('#$ -q ib.q', '#$ -pe smp 4', '#$ -N nn2_high_q_curves', '#$ -cwd'):
        assert want in lines, want


def test_header_one_liners_unzip_and_remove():
    hdr = [ln for ln in _text().splitlines() if ln.startswith('#')]
    for shell in ('bash:', 'csh :'):
        ls = [ln for ln in hdr if ln.lstrip('# ').startswith(shell)]
        assert len(ls) == 1, f'one {shell} one-liner expected, got {ls}'
        ln = ls[0]
        assert f'unzip -o -q {ZIP} && rm -f {ZIP}' in ln, ln
        assert f'cd {BNAME}' in ln and f'qsub -cwd scripts/{ME}' in ln and '--dry-run' in ln, ln
        assert ln.index('unzip') < ln.index('rm -f') < ln.index('--dry-run') < ln.index('qsub'), ln


def test_guarded_list_names_all_seven_modules():
    m = re.search(r'^GUARDED="([^"]*)"', _text(), re.M)
    assert m, 'no GUARDED= line'
    got = set(m.group(1).split())
    assert got == {f'HighOrderIntegration/benchmark/{n}.py' for n in MODULES}, got
    assert 'MANIFEST_REL=scripts/nn2_high_q_curves_manifest.sha256' in _text()


def test_ok_marker_and_suffix_line():
    t = _text()
    assert f'SUFFIX={SUFFIX}\n' in t
    assert "echo \"ALL HIGH-Q CURVES OK\"" in t and "grep -q '^ALL HIGH-Q CURVES OK$'" in t


def test_suffix_matches_module():
    try:
        HQC = importlib.import_module('HighOrderIntegration.benchmark.high_q_curves')
    except ImportError as e:
        pytest.skip(f'high_q_curves not importable yet: {e}')
    if not hasattr(HQC, 'RUN_SUFFIX'):
        pytest.skip('high_q_curves has no RUN_SUFFIX yet')
    assert HQC.RUN_SUFFIX == SUFFIX


# ------------------------------------------------------------------ mock dry run
STUB = '''import os, sys
RUN_SUFFIX = %r
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    with open(os.environ['HQC_STUB_RECORD'], 'a') as f:
        f.write('\\t'.join(argv) + '\\n')
    print('stub high_q_curves: dry run' if '--dry-run' in argv else 'stub high_q_curves: run')
    return 0
if __name__ == '__main__':
    sys.exit(main())
''' % SUFFIX


@pytest.fixture()
def tree():
    if BASH is None:
        pytest.skip('bash not available')
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp(prefix='hqc'))   # short base: the fake tree is deep
    D = root / 'D'
    R = D / 'data' / 'comparators' / 'testing'
    _write(str(R / 'json' / MODEL / MAIN_SUB / 'job_identity_bundle_0123456789abcdef.txt'), f'run_folder {RUNF_M}\nother x\n')
    _write(str(R / 'csv' / MODEL / MAIN_SUB / 'all_arms_stop_trace_and_raw_runs' / RUNF_M / 'full_T_runs_raw' / 'csv' / 'rows_T1_M256.csv'),
           'family,setting\nF1,s0\n')
    _write(str(R / 'json' / MODEL / GEN_SUB / 'job_identity_rules_g6_20261023.txt'), f'run_folder {RUNF_G}\n')
    _write(str(R / f'{GEN_SUB}_raw_work' / RUNF_G / 'fisher_kpp' / 'csv' / 'rows_GFKPP_M256.csv'), 'family\nF9\n')
    _write(str(R / 'png' / MODEL / MAIN_SUB / ARM_FOLDER / 'README.txt'), 'arm readme\n')
    B = D / BNAME
    files = {f'scripts/{ME}': _text()}
    files['HighOrderIntegration/__init__.py'] = ''
    files['HighOrderIntegration/benchmark/__init__.py'] = ''
    for n in MODULES:
        files[f'HighOrderIntegration/benchmark/{n}.py'] = STUB if n == 'high_q_curves' else f'# stub {n}\n'
    for rel, txt in files.items():
        _write(str(B / rel), txt)
    man = ''.join(f'{hashlib.sha256(txt.encode()).hexdigest()}  {rel}\n' for rel, txt in sorted(files.items()))
    _write(str(B / 'scripts' / 'nn2_high_q_curves_manifest.sha256'), man)
    venv = root / 'venv'
    _write(str(venv / 'bin' / 'activate'), '# stub\n')
    _write(str(venv / 'bin' / 'python3'), f'#!/bin/bash\nexec "{_posix(sys.executable)}" "$@"\n', 0o755)
    _write(str(root / 'bin' / 'qsub'), f'#!/bin/bash\necho called >> "{_posix(root / "qsub_calls.txt")}"\n', 0o755)
    return dict(root=root, D=D, B=B, R=R, venv=venv)


def _run(tree, *args, job_id=None):
    env = dict(os.environ)
    for k in ('HOI_BUNDLE', 'JOB_ID', 'NSLOTS', 'SGE_O_WORKDIR', 'SGE_STDOUT_PATH', 'PYTHONPATH'):
        env.pop(k, None)
    if job_id:
        env['JOB_ID'] = job_id
    env.update(VENV=_posix(tree['venv']), HQC_STUB_RECORD=str(tree['root'] / 'stub_calls.txt'),
               PATH=_posix(tree['root'] / 'bin') + ':' + _posix(tree['venv'] / 'bin') + ':/usr/bin:/bin')
    return subprocess.run([BASH, f'scripts/{ME}', *args], capture_output=True, text=True, env=env, timeout=120, cwd=str(tree['B']))


def _listing(d):
    out = []
    for dp, dns, fs in os.walk(d):
        dns[:] = [x for x in dns if x != '__pycache__']
        for fn in fs:
            fp = os.path.join(dp, fn)
            st = os.stat(fp)
            out.append((os.path.relpath(fp, d), st.st_size, st.st_mtime_ns))
        out.append((os.path.relpath(dp, d), 'dir', 0))
    return sorted(out, key=str)


def _listing_long(d):
    return _listing(_L(d))


def test_mock_dry_run_ready_and_writes_nothing(tree):
    before = _listing_long(tree['D'])
    p = _run(tree, '--dry-run')
    assert p.returncode == 0, f'rc={p.returncode}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}'
    assert 'READY' in p.stdout.splitlines()[-1]
    tail = '/' + tree['root'].name + '/D'                       # Git Bash may show the temp folder as /tmp/...
    assert re.search(r'^bundle root: \S*' + re.escape(tail + '/' + BNAME) + r'  \(from PWD\)$', p.stdout, re.M), p.stdout
    assert re.search(r'^main bundle root: \S*' + re.escape(tail) + '$', p.stdout, re.M), p.stdout
    assert re.search(rf'run_\d{{4}}-\d\d-\d\d_\d{{4}}_rules_g6_20261023_{SUFFIX}', p.stdout)
    assert _listing_long(tree['D']) == before, 'the dry run wrote under the main bundle root'
    assert not (tree['root'] / 'qsub_calls.txt').exists(), 'qsub called by a dry run'
    calls = (tree['root'] / 'stub_calls.txt').read_text().splitlines()
    assert len(calls) == 1, calls
    a = calls[0].split('\t')
    assert '--dry-run' in a and a[a.index('--job-id') + 1] == 'DRYRUN'
    norm = lambda s: s.replace('\\', '/').rstrip('/')
    assert norm(a[a.index('--main-tables') + 1]).endswith(
        f'testing/csv/{MODEL}/{MAIN_SUB}/all_arms_stop_trace_and_raw_runs/{RUNF_M}/full_T_runs_raw/csv')
    assert norm(a[a.index('--gen-work') + 1]).endswith(f'testing/{GEN_SUB}_raw_work/{RUNF_G}')
    assert norm(a[a.index('--root') + 1]).endswith('D/data/comparators/testing')
    assert re.fullmatch(r'\d{4}-\d\d-\d\d', a[a.index('--run-date') + 1]) and re.fullmatch(r'\d{4}', a[a.index('--run-time') + 1])


def test_mock_tampered_guarded_file_refused(tree):
    with open(tree['B'] / 'HighOrderIntegration' / 'benchmark' / 'arm_tree.py', 'a', newline='\n') as f:
        f.write('# edited after packaging\n')
    p = _run(tree, '--dry-run')
    assert p.returncode == 2 and 'do not match' in p.stderr, p.stderr
    assert not (tree['root'] / 'stub_calls.txt').exists()


def test_mock_unlisted_module_refused(tree):
    _write(str(tree['B'] / 'HighOrderIntegration' / 'benchmark' / 'stale.py'), '# stale\n')
    p = _run(tree, '--dry-run')
    assert p.returncode == 2 and 'NOT in' in p.stderr, p.stderr


def test_mock_job_start_without_job_id_refused(tree):
    p = _run(tree)
    assert p.returncode == 2 and 'this is a job script' in p.stderr, p.stderr
    assert not (tree['root'] / 'stub_calls.txt').exists()
