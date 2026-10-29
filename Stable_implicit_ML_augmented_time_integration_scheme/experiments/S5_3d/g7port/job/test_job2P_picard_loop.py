"""Laptop tests of Job 2P (g7port_job2P_picard_loop.slurm + g7port_stages_2P.sh), on a fake tree, nothing computed.

  python -I -m pytest -q test_job2P_picard_loop.py     (from a short cwd on Windows: the worktree path is long)

The fake python (a bash wrapper) answers `ml3d.g7.data labels` with fixed case lists, logs and passes every other
`-m ml3d.g7.*` call (rc 0, or rc 2 for the module named in FAKE_FAIL), and hands `-c` (the stage script's json reads)
to the real interpreter.  Dry runs go through the slurm (its real sha gates); the 'sim' runs source the stage script
directly in NON-dry mode (marks, lock and pin really written) with the fake python doing the payloads.
"""
import difflib
import json
import os
import re
import shutil
import stat
import subprocess
import sys

import pytest

JOB = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(JOB))))      # the tree root ($D)
SLURM_2P = os.path.join(JOB, 'g7port_job2P_picard_loop.slurm')
STAGES_2P = os.path.join(JOB, 'g7port_stages_2P.sh')
SLURM_2 = os.path.join(JOB, 'g7port_job2_train.slurm')
MAINREL = 'Stable_implicit_ML_augmented_time_integration_scheme'
TRAIN_CASES, VAL_CASES = 'HOT_a KH_b', 'TGV_c'


def posix(p):
    p = os.path.abspath(p).replace('\\', '/')
    return '/' + p[0].lower() + p[2:] if re.match(r'^[A-Za-z]:', p) else p


def bash():
    for b in (r'C:\Program Files\Git\bin\bash.exe', shutil.which('bash')):
        if b and os.path.exists(b):
            return b
    pytest.skip('no bash')


@pytest.fixture
def tree(tmp_path):
    home = tmp_path / 'home'
    main = home / MAINREL
    out = main / 'experiments/S5_3d/g7port/run_v4'
    pool = tmp_path / 'pool'
    (out / 'status').mkdir(parents=True)
    (pool / 'models/n2_v3_3d_picard').mkdir(parents=True)
    (pool / 'records').mkdir(parents=True)
    w = pool / 'models/n2_v3_3d_picard/weights.pkl'
    w.write_bytes(b'fake weights of the out-of-loop picard net')
    import hashlib
    ws = hashlib.sha256(w.read_bytes()).hexdigest()
    (pool / 'models/n2_v3_3d_picard/manifest.json').write_text(json.dumps(dict(
        complete=True, variant='picard', weights_sha256=ws, data=dict(loop=0))))
    for m in ('data_oof', 'train_oof_picard'):
        (out / 'status' / (m + '.ok.json')).write_text('{"stage": "%s", "job": "2"}' % m)
    calls = tmp_path / 'calls.txt'
    py = main / 'env/bin/python'
    py.parent.mkdir(parents=True)
    py.write_text('\n'.join([
        '#!/bin/bash',
        'if [ "$1" = "-c" ]; then cd "%s" && exec "%s" "$@"; fi' % (posix(tmp_path), posix(sys.executable)),
        'if [ "$1 $2 $3 $4" = "-B -m ml3d.g7.data labels" ]; then',
        '  [ "$6" = train ] && echo "%s" || echo "%s"; exit 0; fi' % (TRAIN_CASES, VAL_CASES),
        'echo "$*" >> "%s"' % posix(calls),
        'case "$3" in "${FAKE_FAIL:-none}") exit 2;; esac',
        'exit 0', '']), newline='\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    sq = tmp_path / 'squeue'
    sq.write_text('#!/bin/bash\n[ -n "${FAKE_SQ_FAIL:-}" ] && exit 1\n[ -f "%s" ] && cat "%s"\nexit 0\n' % (
        posix(tmp_path / 'sq.txt'), posix(tmp_path / 'sq.txt')), newline='\n')
    sq.chmod(sq.stat().st_mode | stat.S_IEXEC)
    return dict(tmp=tmp_path, home=home, out=out, pool=pool, stat=out / 'status', ws=ws, calls=calls, py=py, sq=sq)


def env_of(t, **kw):
    e = dict(os.environ)
    for k in ('DRYRUN', 'P2_GUARD_STRICT', 'PICARD_OOF_WEIGHTS_SHA256', 'SLURM_JOB_ID', 'FAKE_FAIL', 'FAKE_SQ_FAIL'):
        e.pop(k, None)
    e.update(HOME=posix(t['home']), USER='tester', S5_CODE_ROOT=posix(CODE), G7_2P_DRY_POOL=posix(t['pool']),
             SQUEUE=posix(t['sq']))
    e.update(P2_SQ_RETRY='0', P2_LOCK_SETTLE='0')
    e.update({k: str(v) for k, v in kw.items()})
    return e


def dry(t, slurm=SLURM_2P, **kw):
    r = subprocess.run([bash(), posix(slurm)], cwd=str(t['tmp']), env=env_of(t, DRYRUN=1, **kw), capture_output=True,
                       text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


def sim(t, **kw):
    """the stage script in NON-dry mode, payloads faked"""
    e = env_of(t, PY=posix(t['py']), OUT=posix(t['out']), POOL=posix(t['pool']), **kw)
    r = subprocess.run([bash(), '-c', 'source "%s"' % posix(STAGES_2P)], cwd=str(t['tmp']), env=e, capture_output=True,
                       text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


def calls(t):
    return t['calls'].read_text().splitlines() if t['calls'].exists() else []


# --------------------------------------------------------------------------------------------- dry run
def test_dry_run_plan(tree):
    rc, o = dry(tree)
    assert rc == 0, o
    assert o.count('== sha ok ') == 37, o
    for s in ('oof_picard_verify', 'val_oof_picard', 'data_loop_picard', 'train_loop_picard', 'val_loop_picard'):
        assert 'STAGE %s' % s in o
    assert 'ALL STAGES PASSED' in o
    assert 'train N2 n2_v3_3d_picard' not in o                         # never retrained
    assert '(dry) lock' in o and 'would be pinned' in o
    assert not list(tree['stat'].glob('*job2P*')) and not (tree['stat'] / 'picard_writer.lock').exists()   # wrote nothing
    assert not calls(tree)                                             # computed nothing


def test_dry_sha_gate_refuses_changed_file(tree, tmp_path):
    code = tmp_path / 'code'
    os.makedirs(code / 'experiments/S5_3d/g7port/job')
    shutil.copy(SLURM_2P, code / 'experiments/S5_3d/g7port/job')
    rc, o = dry(tree, slurm=code / 'experiments/S5_3d/g7port/job/g7port_job2P_picard_loop.slurm', S5_CODE_ROOT=posix(code))
    assert rc == 4 and 'is missing (not deployed)' in o, o


# --------------------------------------------------------------------------------------------- entry gates
@pytest.mark.parametrize('mark', ['data_oof', 'train_oof_picard'])
def test_gate_refuses_missing_mark(tree, mark):
    (tree['stat'] / (mark + '.ok.json')).unlink()
    rc, o = dry(tree)
    assert rc == 5 and '%s.ok.json missing' % mark in o, o


def test_gate_refuses_missing_weights(tree):
    (tree['pool'] / 'models/n2_v3_3d_picard/weights.pkl').unlink()
    rc, o = dry(tree)
    assert rc == 5 and 'no manifest.json / weights.pkl' in o, o


def test_gate_refuses_manifest_sha_mismatch(tree):
    (tree['pool'] / 'models/n2_v3_3d_picard/weights.pkl').write_bytes(b'other bytes')
    rc, o = dry(tree)
    assert rc == 5 and 'its manifest says' in o, o


def test_gate_refuses_manifest_without_sha(tree):
    mp = tree['pool'] / 'models/n2_v3_3d_picard/manifest.json'
    m = json.loads(mp.read_text()); m.pop('weights_sha256'); mp.write_text(json.dumps(m))
    rc, o = dry(tree)
    assert rc == 5 and 'its manifest says none' in o, o


def test_gate_explicit_pin(tree):
    rc, o = dry(tree, PICARD_OOF_WEIGHTS_SHA256='0' * 64)
    assert rc == 5 and 'not the given PICARD_OOF_WEIGHTS_SHA256' in o, o
    rc, o = dry(tree, PICARD_OOF_WEIGHTS_SHA256=tree['ws'])
    assert rc == 0, o


def test_gate_first_start_pin(tree):
    (tree['stat'] / 'picard_oof_weights.job2P.sha256').write_text('f' * 64)
    rc, o = dry(tree)
    assert rc == 5 and 'pinned at the first start' in o, o


def test_gate_refuses_old_draw_marks_and_chains(tree):
    (tree['stat'] / 'data_loop_picard.ok.json').write_text('{"stage": "data_loop_picard", "job": "2"}')
    rc, o = dry(tree)
    assert rc == 5 and 'not written by job2P' in o, o
    (tree['stat'] / 'data_loop_picard.ok.json').unlink()
    ch = tree['pool'] / 'records/n2_v3_3d_picard_loop1/train_loop/_chain.json'
    ch.parent.mkdir(parents=True)
    ch.write_text(json.dumps(dict(done=['HOT_a/r0'], state={})))                  # begun under 'thirds' (no key)
    rc, o = dry(tree)
    assert rc == 5 and "train draw 'thirds'" in o, o
    ch.write_text(json.dumps(dict(done=['HOT_a/r0'], state={}, train_draw='qquota')))
    rc, o = dry(tree)
    assert rc == 0 and 'loop chain train_loop: train draw qquota (resumes)' in o, o


# --------------------------------------------------------------------------------------------- guard
def test_guard(tree):
    sq = tree['tmp'] / 'sq.txt'
    sq.write_text('500|g7port_job2n_newton|RUNNING\n')                            # Job 2N: allowed
    rc, o = dry(tree, P2_GUARD_STRICT=1)
    assert rc == 0, o
    for name in ('g7port_job2_train', 'g7port_job2p_picard', 'g7port_job2P_picard_loop'):
        sq.write_text('500|g7port_job2n_newton|RUNNING\n501|%s|PENDING\n' % name)
        rc, o = dry(tree, P2_GUARD_STRICT=1)
        assert rc == 6 and 'job 501 (%s, PENDING) may write Picard outputs' % name in o, o
        rc, o = dry(tree)                                                         # dry, not strict: reported only
        assert rc == 0 and 'GUARD would refuse' in o, o
    rc, o = dry(tree, P2_GUARD_STRICT=1, FAKE_SQ_FAIL=1)
    assert rc == 6 and 'squeue' in o and 'failed' in o, o


def test_guard_lock_sim(tree):
    sq = tree['tmp'] / 'sq.txt'
    rc, o = sim(tree, SLURM_JOB_ID=700)
    assert rc == 0, o
    lock = tree['stat'] / 'picard_writer.lock'
    assert (lock / 'owner').read_text().strip() == '700'
    rc, o = sim(tree, SLURM_JOB_ID=700)                                           # requeue of the owner: re-enters
    assert rc == 0 and 'already ours' in o, o
    sq.write_text('700|g7port_job2P_picard_loop|RUNNING\n')
    rc, o = sim(tree, SLURM_JOB_ID=701)                                           # owner alive: refused
    assert rc == 6, o
    sq.write_text('')
    rc, o = sim(tree, SLURM_JOB_ID=702)                                           # owner gone: moved aside, taken
    assert rc == 0 and 'stale lock of job 700 moved aside' in o, o
    assert (lock / 'owner').read_text().strip() == '702'
    assert (tree['stat'] / 'picard_writer.lock.stale.700.702' / 'owner').exists()   # kept, not deleted


# --------------------------------------------------------------------------------------------- stage skip / re-gate
def test_sim_full_then_restart_skips(tree):
    rc, o = sim(tree, SLURM_JOB_ID=800)
    assert rc == 0 and 'ALL STAGES PASSED' in o, o
    first = calls(tree)
    gen = [c for c in first if ' generate ' in c]
    assert len(gen) == len(TRAIN_CASES.split()) + len(VAL_CASES.split())
    assert all('--loop-draw qquota' in c and '--variant picard' in c for c in gen)
    assert sum(' N2loop ' in c for c in first) == 1
    assert not any(' N2 ' in c for c in first)
    for s in ('val_oof_picard', 'data_loop_picard', 'train_loop_picard', 'val_loop_picard'):
        m = json.loads((tree['stat'] / (s + '.ok.json')).read_text())
        assert m['job'] == 'job2P' and m['loop_draw'] == 'qquota'
    assert (tree['stat'] / 'picard_oof_weights.job2P.sha256').read_text().strip() == tree['ws']
    tree['calls'].unlink()
    rc, o = sim(tree, SLURM_JOB_ID=800)                                           # restart: all re-gated, none redone
    assert rc == 0, o
    again = calls(tree)
    assert not any(' generate ' in c or ' N2loop ' in c or ' report ' in c for c in again), again
    assert sum('--regate' in c for c in again) == 3
    assert not any('ml3d.g7.validate --root' in c for c in again)
    assert sum(' check --split ' in c and '_loop' in c for c in again) == 2       # data re-gate of the loop splits
    assert sum('ml3d.g7.train check' in c for c in again) == 2                    # oof + loop model


def test_sim_failed_regate_reruns_validation(tree):
    for s in ('val_oof_picard',):
        (tree['stat'] / (s + '.ok.json')).write_text('{"job": "job2P"}')
    rc, o = sim(tree, SLURM_JOB_ID=801, FAKE_FAIL='ml3d.g7.validate')
    assert rc == 5 and 'validation rerun' in o, o
    assert (tree['stat'] / 'val_oof_picard.failed_job2P.json').exists()


def test_sim_gate_failure_stops(tree):
    rc, o = sim(tree, SLURM_JOB_ID=802, FAKE_FAIL='ml3d.g7.train')
    assert rc == 5 and 'gate of stage train_oof_picard failed (model check)' in o, o
    assert not (tree['stat'] / 'val_oof_picard.ok.json').exists()


# --------------------------------------------------------------------------------------------- same commands as Job 2
def _norm(lines, pool):
    out = []
    for ln in lines:
        ln = ln.replace(pool, '<POOL>').replace('/orcd/pool/005/sanaamz/S5_3d/g7port/v4', '<POOL>')
        m = re.match(r'== \(dry\) data check (\S+) \((\w+)\)(.*)$', ln)
        if m:
            sp, v, rest = m.groups()
            assert ('--loop-draw qquota' in rest) == sp.endswith('_loop') or 'job2P' not in rest, ln
            out.append('data check %s (%s)' % (sp, v))
            continue
        m = re.match(r'== \(dry\) report (\S+) \((\w+)\)', ln)
        if m:
            out.append('ml3d.g7.data report --split %s --variant %s' % m.groups())
            continue
        if ln.startswith('== RUN '):
            out.append(ln[len('== RUN '):].replace(' --loop-draw qquota', ''))
    return out


def test_commands_equal_job2_picard(tree, tmp_path):
    rc, o2p = dry(tree)
    assert rc == 0, o2p
    # Job 2 as running on ORCD, its sha gates dropped (the tree's data.py / validate.py moved on; stages.sh is unchanged)
    j2 = tmp_path / 'j2/experiments/S5_3d/g7port/job'
    os.makedirs(j2)
    with open(SLURM_2, encoding='utf-8') as fh:
        L = [x for x in fh.read().split('\n') if not x.startswith('chk $D/')]
    (j2 / 'g7port_job2_train.slurm').write_text('\n'.join(L), newline='\n')
    rc, o2 = dry(tree, slurm=j2 / 'g7port_job2_train.slurm')
    assert rc == 0, o2
    pool = posix(tree['pool'])
    a = [x for x in _norm(o2.splitlines(), pool) if 'picard' in x]
    b = _norm(o2p.splitlines(), pool)
    # every 2P '_loop' generate / check carries the flag; none of Job 2's does
    assert all('--loop-draw qquota' in x for x in o2p.splitlines() if ' generate ' in x)
    assert not any('--loop-draw' in x for x in o2.splitlines())
    diff = [d for d in difflib.unified_diff(a, b, 'job2_picard', 'job2P', lineterm='', n=0)
            if d[:1] in '+-' and not d.startswith(('---', '+++'))]
    print('\n'.join(['== diff of the Picard command lines (Job 2 -> Job 2P), after removing --loop-draw qquota:'] + diff))
    want = ['-ml3d.g7.train N2 n2_v3_3d_picard', '+ml3d.g7.data report --split train_loop',
            '+ml3d.g7.data report --split val_loop']
    got = [re.sub(r'^([+-])\S+ -B -m ', r'\1', d) for d in diff]
    assert len(got) == 3 and all(g.startswith(w) for g, w in zip(got, want)), got


def test_dry_report_lines_are_the_only_addition(tree):
    rc, o = dry(tree)
    assert '== (dry) report train_loop (picard)' in o and '== (dry) report val_loop (picard)' in o


# --------------------------------------------------------------------------------------------- static
def test_static_no_heredoc_no_cr_and_disjoint_names():
    for p in (SLURM_2P, STAGES_2P):
        b = open(p, 'rb').read()
        assert b'\r' not in b
        assert b'<<' not in b, p                                                   # L017
    s = open(STAGES_2P, encoding='utf-8').read()
    code = '\n'.join(x for x in s.split('\n') if not x.lstrip().startswith('#'))
    assert 'V=picard' in code and 'newton' not in code
    # every name the stage script writes: picard / job2P-tagged (the Job 2N names of LOG.md section 36 are *_newton*)
    for nm in re.findall(r'\$OUT/json/([^" ]+)', s) + re.findall(r'\$STAT/([^" ]+)', s):
        assert re.search(r'picard|JOBTAG|_\$\{V\}|\$V|\$nm|\$1|\$s\b|\$st\b|\$LOCK', nm) or nm.startswith(
            ('data_oof.ok', 'train_oof_picard')), nm
    assert subprocess.run([sys.executable, '-I', os.path.join(JOB, 'g7port_stamp_2P.py'), '--check'],
                          cwd=os.path.expanduser('~'), capture_output=True).returncode == 0


# --------------------------------------------------------------------------------------------- reviewer fixes (29 Oct)
@pytest.mark.parametrize('name', ['n2_v3_3d_picard_loop1', 'n2_v3_3d_picard_loop1_warm', 'n2_v3_3d_picard_loop1_fresh'])
def test_gate_refuses_old_loop_model_without_our_data_mark(tree, name):
    (tree['pool'] / 'models' / name).mkdir()
    rc, o = dry(tree)
    assert rc == 5 and 'old-draw model' in o, o
    (tree['stat'] / 'data_loop_picard.ok.json').write_text('{"stage": "data_loop_picard", "job": "job2P"}')
    rc, o = dry(tree)                                                             # our own loop data: a legitimate restart
    assert rc == 0, o


def test_gate_refuses_empty_case_list(tree):
    t = tree['py'].read_text().replace('echo "%s" || echo "%s"' % (TRAIN_CASES, VAL_CASES), 'echo "" || echo "%s"' % VAL_CASES)
    tree['py'].write_text(t, newline='\n')
    rc, o = dry(tree)
    assert rc == 5 and 'no train cases' in o, o


def test_dry_regate_is_reported_not_claimed(tree):
    (tree['stat'] / 'val_oof_picard.ok.json').write_text('{"job": "2"}')
    rc, o = dry(tree)
    assert rc == 0 and '(dry) val_oof_picard passed before: would re-gate' in o and 're-gated (passed before)' not in o, o


def test_guard_lock_hardening_sim(tree):
    rc, o = sim(tree)                                                             # no SLURM_JOB_ID in a real run
    assert rc == 6 and 'SLURM_JOB_ID unset' in o, o
    lock = tree['stat'] / 'picard_writer.lock'
    lock.mkdir(); (lock / 'owner').write_text('')                                 # a lock with an empty owner
    rc, o = sim(tree, SLURM_JOB_ID=900)
    assert rc == 6 and 'no readable owner' in o, o
    assert not list(tree['stat'].glob('picard_writer.lock.new.*'))                # its own tmp dir cleaned up
    assert not list(tree['stat'].glob('*.ok.json.tmp*')) and not list(tree['stat'].glob('.*tmp*'))


def test_squeue_retry_then_refuse(tree):
    rc, o = dry(tree, P2_GUARD_STRICT=1, FAKE_SQ_FAIL=1)
    assert rc == 6 and 'failed' in o, o
