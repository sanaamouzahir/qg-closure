"""Laptop tests of Job 2PS (g7port_job2PS_picard_noslab.slurm + g7port_stages_2PS.sh: the Picard in-loop retraining
without the slab, Sanaa 30 Oct ruling (i)), on a fake tree, nothing computed (the fake python of test_job2P_picard_loop).
  python -I -m pytest -q test_job2PS_picard_noslab.py     (from a short path on Windows)"""
import json
import os
import re
import shutil
import stat
import subprocess
import sys

import pytest

JOB = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(JOB))))
SLURM = os.path.join(JOB, 'g7port_job2PS_picard_noslab.slurm')
STAGES = os.path.join(JOB, 'g7port_stages_2PS.sh')
MAINREL = 'Stable_implicit_ML_augmented_time_integration_scheme'


def posix(p):
    p = os.path.abspath(str(p)).replace('\\', '/')
    return '/' + p[0].lower() + p[2:] if re.match(r'^[A-Za-z]:', p) else p


def bash():
    for b in (r'C:\Program Files\Git\bin\bash.exe', shutil.which('bash')):
        if b and os.path.exists(b):
            return b
    pytest.skip('no bash')


@pytest.fixture
def tree(tmp_path):
    import hashlib
    home = tmp_path / 'home'
    main = home / MAINREL
    out = main / 'experiments/S5_3d/g7port/run_v4'
    pool = tmp_path / 'pool'
    st = out / 'status'
    st.mkdir(parents=True)
    oof = pool / 'models/n2_v3_3d_picard'
    oof.mkdir(parents=True)
    w = oof / 'weights.pkl'
    w.write_bytes(b'fake weights of the out-of-loop picard net (trained with the slab, kept)')
    ws = hashlib.sha256(w.read_bytes()).hexdigest()
    (oof / 'manifest.json').write_text(json.dumps(dict(complete=True, variant='picard', weights_sha256=ws, data=dict(loop=0))))
    for sp in ('train', 'val'):
        d = pool / 'records/n2_v3_3d_picard_loop1' / sp
        d.mkdir(parents=True)
        (d / '_chain.json').write_text(json.dumps(dict(train_draw='qquota', state=[])))
    for m in ('data_oof', 'train_oof_picard'):
        (st / (m + '.ok.json')).write_text('{"stage": "%s", "job": "2"}' % m)
    (st / 'data_loop_picard.ok.json').write_text(
        '{"stage": "data_loop_picard", "job": "job2P", "loop_draw": "qquota", "time": "x", "slurm": "27285019"}')
    (st / 'picard_oof_weights.job2P.sha256').write_text(ws + '\n')
    (st / 'picard_writer.lock').mkdir()
    (st / 'picard_writer.lock' / 'owner').write_text('27385166\n')
    calls = tmp_path / 'calls.txt'
    py = main / 'env/bin/python'
    py.parent.mkdir(parents=True)
    py.write_text('\n'.join([
        '#!/bin/bash',
        'if [ "$1" = "-c" ]; then cd "%s" && exec "%s" "$@"; fi' % (posix(tmp_path), posix(sys.executable)),
        'echo "$*" >> "%s"' % posix(calls),
        'case "$3" in "${FAKE_FAIL:-none}") exit 2;; esac',
        'exit 0', '']), newline='\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    sq = tmp_path / 'squeue'
    sq.write_text('#!/bin/bash\n[ -n "${FAKE_SQ_FAIL:-}" ] && exit 1\n[ -f "%s" ] && cat "%s"\nexit 0\n' % (
        posix(tmp_path / 'sq.txt'), posix(tmp_path / 'sq.txt')), newline='\n')
    sq.chmod(sq.stat().st_mode | stat.S_IEXEC)
    return dict(tmp=tmp_path, home=home, out=out, pool=pool, stat=st, ws=ws, calls=calls, py=py, sq=sq)


def env_of(t, **kw):
    e = dict(os.environ)
    for k in ('DRYRUN', 'P2_GUARD_STRICT', 'PICARD_OOF_WEIGHTS_SHA256', 'SLURM_JOB_ID', 'FAKE_FAIL', 'FAKE_SQ_FAIL',
              'EXCLUDE_FAMILIES'):
        e.pop(k, None)
    e.update(HOME=posix(t['home']), USER='tester', S5_CODE_ROOT=posix(CODE), G7_2P_DRY_POOL=posix(t['pool']),
             SQUEUE=posix(t['sq']), P2_SQ_RETRY='0', P2_LOCK_SETTLE='0', PICARD_OOF_WEIGHTS_SHA256=t['ws'])
    e.update({k: str(v) for k, v in kw.items()})
    return e


def dry(t, **kw):
    r = subprocess.run([bash(), posix(SLURM)], cwd=str(t['tmp']), env=env_of(t, DRYRUN=1, **kw), capture_output=True,
                       text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


def sim(t, **kw):
    e = env_of(t, PY=posix(t['py']), OUT=posix(t['out']), POOL=posix(t['pool']), D=posix(CODE), **kw)
    r = subprocess.run([bash(), '-c', 'source "%s"' % posix(STAGES)], cwd=str(t['tmp']), env=e, capture_output=True,
                       text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


def calls(t):
    return t['calls'].read_text().splitlines() if t['calls'].exists() else []


def test_dry_plan_records_the_filter(tree):
    rc, o = dry(tree)
    assert rc == 0, o
    assert o.count('== sha ok ') == 38 and 'famfilter.py' in o, o
    assert 'exclude families SLABp (tag noslab)' in o
    tr = [l for l in o.splitlines() if 'ml3d.g7.train N2loop' in l]
    assert len(tr) == 1 and 'n2_v3_3d_picard_loop1_noslab ' in tr[0] and tr[0].rstrip().endswith('--exclude-families SLABp')
    assert '--after %s/models/n2_v3_3d_picard ' % posix(tree['pool']) in tr[0] and '--per-run 18' in tr[0]
    assert any('train check' in l and 'loop1_noslab' in l and '--exclude-families SLABp' in l for l in o.splitlines())
    va = [l for l in o.splitlines() if 'ml3d.g7.validate' in l]
    assert len(va) == 2 and all('--exclude-families SLABp' in l for l in va), va
    assert 'val_loop_picard_noslab_job2PS.json' in va[0] and 'val_loop_oofnet_picard_noslab_job2PS.json' in va[1]
    assert ' generate ' not in o and 'STAGE data_loop re-gate' in o
    assert '(dry) run stamp' in o and 'exclude_families SLABp' in o
    assert 'ALL STAGES PASSED' in o
    assert sorted(p.name for p in tree['stat'].iterdir()) == sorted(
        ['data_oof.ok.json', 'train_oof_picard.ok.json', 'data_loop_picard.ok.json', 'picard_oof_weights.job2P.sha256',
         'picard_writer.lock'])                                                  # a dry run writes no status file
    assert not calls(tree)


def test_dry_none_switch(tree):
    rc, o = dry(tree, EXCLUDE_FAMILIES='none')
    assert rc == 0 and 'tag allfam' in o and 'n2_v3_3d_picard_loop1_allfam' in o and '--exclude-families none' in o, o
    rc, o = dry(tree, EXCLUDE_FAMILIES='SLAB p')
    assert rc == 2, o


@pytest.mark.parametrize('how', ['missing', 'not_job2P', 'other_draw'])
def test_gate_needs_job2P_loop_data(tree, how):
    p = tree['stat'] / 'data_loop_picard.ok.json'
    if how == 'missing':
        p.unlink()
    elif how == 'not_job2P':
        p.write_text('{"stage": "data_loop_picard", "job": "job2", "loop_draw": "qquota"}')
    else:
        p.write_text('{"stage": "data_loop_picard", "job": "job2P", "loop_draw": "thirds"}')
    rc, o = dry(tree)
    assert rc == 5 and 'never makes any' in o, o


def test_gate_chain_and_oof_pin(tree):
    ch = tree['pool'] / 'records/n2_v3_3d_picard_loop1/val/_chain.json'
    ch.write_text(json.dumps(dict(train_draw='thirds')))
    rc, o = dry(tree)
    assert rc == 5 and "not 'qquota'" in o, o
    ch.write_text(json.dumps(dict(train_draw='qquota')))
    rc, o = dry(tree, PICARD_OOF_WEIGHTS_SHA256='0' * 64)
    assert rc == 5 and 'not the pinned PICARD_OOF_WEIGHTS_SHA256' in o, o
    (tree['stat'] / 'picard_oof_weights.job2P.sha256').write_text('1' * 64)
    rc, o = dry(tree)
    assert rc == 5 and "Job 2P's loop data were made with" in o, o


def test_slurm_default_pin_is_job2P_pin():
    s = open(SLURM, encoding='utf-8').read()
    assert 'PICARD_OOF_WEIGHTS_SHA256=${PICARD_OOF_WEIGHTS_SHA256:-58901b3c98d69ac03d50fc0a7231cc751ddbdcc89051a85274c2bc62e395cba4}' in s
    assert '#SBATCH --mem=400G' in s and '#SBATCH --exclude=node3006' in s and '#SBATCH -J g7port_job2PS_picard_noslab' in s


def test_guard(tree):
    sq = tree['tmp'] / 'sq.txt'
    sq.write_text('27385166|g7port_job2P_picard_loop|RUNNING\n')
    rc, o = dry(tree, P2_GUARD_STRICT=1)
    assert rc == 6 and 'that 2PS replaces: cancel it first' in o, o
    sq.write_text('27385166|g7port_job2P_picard_loop|COMPLETING\n500|g7port_job2N_newton|RUNNING\n')
    rc, o = dry(tree, P2_GUARD_STRICT=1)
    assert rc == 0, o
    for name in ('g7port_job2_train', 'g7port_job2p_picard', 'g7port_job2PS_picard_noslab'):
        sq.write_text('501|%s|PENDING\n' % name)
        rc, o = dry(tree, P2_GUARD_STRICT=1)
        assert rc == 6 and 'job 501 (%s, PENDING)' % name in o, o


def test_sim_full_marks_stamp_then_restart(tree):
    rc, o = sim(tree, SLURM_JOB_ID=900)
    assert rc == 0 and 'ALL STAGES PASSED' in o, o
    c = calls(tree)
    assert not any(' generate ' in x or ' report ' in x for x in c)
    n2 = [x for x in c if ' N2loop ' in x]
    assert len(n2) == 1 and 'n2_v3_3d_picard_loop1_noslab' in n2[0] and '--exclude-families SLABp' in n2[0]
    assert sum('ml3d.g7.validate --root' in x and '--exclude-families SLABp' in x for x in c) == 2
    assert sum(' check --split ' in x for x in c) == 4                      # train, val, train_loop, val_loop: re-gate only
    for s in ('train_loop_picard_noslab', 'val_loop_picard_noslab'):
        m = json.loads((tree['stat'] / (s + '.ok.json')).read_text())
        assert m['job'] == 'job2PS' and m['exclude_families'] == 'SLABp' and m['slurm'] == '900'
    assert not (tree['stat'] / 'train_loop_picard.ok.json').exists()          # Job 2P's mark names are never written
    st = json.loads((tree['out'] / 'json' / 'stamp_job2PS_noslab_900.json').read_text())
    assert st['exclude_families'] == 'SLABp' and st['famfilter_sha256'] and st['sha_gate_block_sha256']
    assert (tree['stat'] / 'picard_noslab_writer.lock' / 'owner').read_text().strip() == '900'
    assert (tree['stat'] / 'picard_writer.lock' / 'owner').read_text().strip() == '27385166'   # 2P's lock untouched
    assert (tree['stat'] / 'picard_oof_weights.job2PS.sha256').read_text().strip() == tree['ws']
    tree['calls'].unlink()
    rc, o = sim(tree, SLURM_JOB_ID=900)
    assert rc == 0, o
    again = calls(tree)
    assert not any(' N2loop ' in x for x in again) and sum('--regate' in x for x in again) == 2
    assert all('--exclude-families SLABp' in x for x in again if 'validate' in x or 'train check' in x and 'noslab' in x)


def test_sim_mark_of_another_filter_is_not_ours(tree):
    rc, o = sim(tree, SLURM_JOB_ID=901)
    assert rc == 0, o
    tree['calls'].unlink()
    rc, o = sim(tree, SLURM_JOB_ID=901, EXCLUDE_FAMILIES='none')              # another tag: its own names, trains anew
    assert rc == 0, o
    assert any(' N2loop n2_v3_3d_picard_loop1_allfam ' in x and '--exclude-families none' in x for x in calls(tree))


def test_stamps_current_and_static():
    for s in ('g7port_stamp_2PS.py',):
        r = subprocess.run([sys.executable, '-B', os.path.join(JOB, s), '--check'], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    for f in (SLURM, STAGES):
        b = open(f, 'rb').read()
        assert b'\r' not in b and b'<<' not in b.replace(b'<<<', b''), f
