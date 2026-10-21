"""Synthetic tests of the four v3 submit scripts (data, train, fullT, comparators) against a fake mseas bundle tree.

Nothing is simulated: a temp bundle B mirrors the mseas layout (package copy, scripts, models, data, DEPLOYED_COMMIT.txt,
scripts/env.sh stub), qsub is a recording stub on PATH, VENV/bin/python forwards to this interpreter (the submitters only run
stdlib helpers on the submit side). Checked per script: --dry-run exits 0 and prints exactly ONE qsub line with the right
queue (ib.q CPU; ibgpu.q -l gpu=1 for train), -pe smp, no -t / -hold_jid / h_vmem / ibamd.q, qsub never called; every M < 512
refused; --allow-resolution-check-256 accepted only by fullT (M=256 only for T1/T5), refused by the other three.
Skipped cleanly when bash is not available. Run from T: python -m pytest tests/test_v3_scripts.py -q
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

T = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
GEN = 'Step1_NoML_Step2_NNcorrection_Step3_NNest'
KINDS = ('data', 'train', 'fullT', 'comparators')
CPU_KINDS = ('data', 'fullT', 'comparators')


def _find_bash():
    if os.name == 'nt':   # Git Bash only; System32\bash.exe is WSL and would not see the Windows temp paths
        for c in (r'C:\Program Files\Git\bin\bash.exe', r'C:\Program Files\Git\usr\bin\bash.exe'):
            if os.path.isfile(c):
                return c
        w = shutil.which('bash')
        return w if w and 'system32' not in w.lower() else None
    return shutil.which('bash')


BASH = _find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason='bash not available')


def _script(kind):
    return os.path.join(T, 'scripts', f'submit_{GEN}_{kind}.sh')


def _posix(p):
    p = os.path.abspath(p)
    if os.name == 'nt':
        d, rest = os.path.splitdrive(p)
        return '/' + d[0].lower() + rest.replace('\\', '/')
    return p


def _write(path, text, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='\n') as f:
        f.write(text)
    if mode:
        os.chmod(path, mode)


@pytest.fixture(scope='module')
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp('v3scripts')
    B = root / 'B'
    shutil.copytree(os.path.join(T, 'HighOrderIntegration'), B / 'HighOrderIntegration',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    os.makedirs(B / 'scripts')
    for k in KINDS:
        if os.path.isfile(_script(k)):
            shutil.copy2(_script(k), B / 'scripts' / os.path.basename(_script(k)))
    # the deliverable is LF-only; a Windows checkout may carry CRLF (autocrlf): normalize the copy like the packaging does
    for dp, _, fs in os.walk(B):
        for fn in fs:
            if fn.endswith(('.py', '.sh')):
                fp = os.path.join(dp, fn)
                with open(fp, 'rb') as f:
                    b = f.read()
                if b'\r\n' in b:
                    with open(fp, 'wb') as f:
                        f.write(b.replace(b'\r\n', b'\n'))
    _write(str(B / 'DEPLOYED_COMMIT.txt'), 'deadbeef fake bundle\n')
    _write(str(B / 'scripts' / 'env.sh'),
           '# stub env.sh\nexport HOI_ROOT="${HOI_BUNDLE:-$PWD}"\nexport HOI_RESULTS="$HOI_ROOT/data/comparators"\n'
           'export OMP_NUM_THREADS=1\nexport HOI_GIT_HASH="$(head -1 "$HOI_ROOT/DEPLOYED_COMMIT.txt")"\n'
           '[ -n "$VENV" ] && . "$VENV/bin/activate"\n')
    # v3 nets (manifest framework torch + weights.pt), finished per the train helper
    for name, kind in (('n3_v3', 'N3'), ('n2_v3', 'N2')):
        _write(str(B / 'models' / name / 'manifest.json'),
               json.dumps(dict(framework='torch', kind=kind, best_val=0.01, name=name)))
        _write(str(B / 'models' / name / 'weights.pt'), 'fake')
    # finished training data runs at every default M for the base splits
    for sp in ('train', 'val'):
        for M in (512, 1024, 2048):
            _write(str(B / 'data' / GEN / sp / 'F1' / f'run_M{M}' / 'meta.json'),
                   json.dumps(dict(finished=True, M=M, family='F1')))
    os.makedirs(B / 'data' / 'comparators' / 'testing', exist_ok=True)
    # fake venv: python forwards to this interpreter; activate is empty
    venv = root / 'venv'
    _write(str(venv / 'bin' / 'activate'), '# stub\n')
    _write(str(venv / 'bin' / 'python'), f'#!/bin/bash\necho "$@" >> "{_posix(root / "python_calls.txt")}"\n'
           f'exec "{_posix(sys.executable)}" "$@"\n', 0o755)
    _write(str(venv / 'bin' / 'python3'), f'#!/bin/bash\nexec "{_posix(venv / "bin" / "python")}" "$@"\n', 0o755)
    # fake qsub: records argv, prints a job id
    _write(str(root / 'bin' / 'qsub'), f'#!/bin/bash\nprintf "%s\\n" "$*" >> "{_posix(root / "qsub_calls.txt")}"\necho 777001\n',
           0o755)
    return dict(root=root, B=B, venv=venv)


def run(tree, kind, *args, train_models=False):
    s = os.path.join(tree['B'], 'scripts', os.path.basename(_script(kind)))
    if not os.path.isfile(s):
        pytest.skip(f'{os.path.basename(_script(kind))} not written yet')
    env = dict(os.environ)
    env.pop('HOI_BUNDLE', None)
    env.update(VENV=_posix(tree['venv']), PATH=_posix(tree['root'] / 'bin') + ':' + _posix(tree['venv'] / 'bin') + ':/usr/bin:/bin')
    for k in ('QUEUE', 'PE', 'SLOTS', 'VMEM', 'JOB_ID', 'NSLOTS', 'MODE'):
        env.pop(k, None)
    p = subprocess.run([BASH, _posix(s), *args], capture_output=True, text=True, env=env, timeout=60,
                       cwd=str(tree['root']))
    return p


def qsub_lines(out):
    return [ln for ln in out.splitlines() if ln.strip().startswith('qsub ')]


@pytest.mark.parametrize('kind', KINDS)
def test_dry_run_one_correct_qsub_line(tree, kind):
    calls = tree['root'] / 'qsub_calls.txt'
    if calls.exists():
        calls.unlink()
    extra = ('--force',) if kind == 'train' else ()   # nets are finished in the fake tree: --force makes train plan them
    p = run(tree, kind, '--dry-run', *extra)
    assert p.returncode == 0, f'{kind} --dry-run rc={p.returncode}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}'
    ql = qsub_lines(p.stdout)
    assert len(ql) == 1, f'{kind}: expected exactly one qsub line, got {len(ql)}:\n' + '\n'.join(ql)
    a = ql[0].split()
    assert not calls.exists(), f'{kind}: qsub was called in --dry-run'
    assert 'ibamd.q' not in ql[0] and 'h_vmem' not in ql[0], ql[0]
    assert '-t' not in a and '-hold_jid' not in a, ql[0]
    assert '-pe' in a and a[a.index('-pe') + 1] == 'smp' and a[a.index('-pe') + 2].isdigit(), ql[0]
    assert '-q' in a, ql[0]
    q = a[a.index('-q') + 1]
    if kind == 'train':
        assert q == 'ibgpu.q', ql[0]
        assert any(a[i] == '-l' and a[i + 1] == 'gpu=1' for i in range(len(a) - 1)), ql[0]
    else:
        assert q == 'ib.q', ql[0]
        assert 'gpu=1' not in ql[0], ql[0]


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('M', ['256', '128', '512,256', '511'])
def test_M_below_512_refused(tree, kind, M):
    p = run(tree, kind, '--dry-run', '--M', M)
    assert p.returncode != 0, f'{kind} accepted --M {M}\n{p.stdout}'
    assert not qsub_lines(p.stdout), f'{kind} printed a qsub line for --M {M}'


@pytest.mark.parametrize('kind', ['data', 'train', 'comparators'])
def test_256_flag_refused_outside_fullT(tree, kind):
    p = run(tree, kind, '--dry-run', '--M', '256', '--allow-resolution-check-256')
    assert p.returncode != 0, f'{kind} accepted --allow-resolution-check-256\n{p.stdout}'
    p = run(tree, kind, '--dry-run', '--allow-resolution-check-256')
    assert p.returncode != 0, f'{kind} accepted --allow-resolution-check-256 (default M)\n{p.stdout}'


def test_256_flag_fullT(tree):
    p = run(tree, 'fullT', '--dry-run', '--allow-resolution-check-256')
    assert p.returncode == 0, f'fullT refused --allow-resolution-check-256\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}'
    assert len(qsub_lines(p.stdout)) == 1
    lines256 = [ln for ln in p.stdout.splitlines() if ' 256' in ln and ('--M 256' in ln or 'M=256' in ln or '--M=256' in ln)]
    assert lines256, 'fullT with the flag plans no M=256 command'
    for ln in lines256:
        if 'python' in ln and ' -m ' in ln:
            assert ('T1' in ln or 'T5' in ln) and 'T1hiM' not in ln and 'T5hiM' not in ln and '--group val' not in ln, \
                f'M=256 command outside T1/T5: {ln}'
    # without the flag: no M=256 anywhere in the plan
    p0 = run(tree, 'fullT', '--dry-run')
    assert p0.returncode == 0 and '--M 256' not in p0.stdout
