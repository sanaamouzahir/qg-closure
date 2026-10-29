"""test_job2N_newton_loop.py -- laptop tests of JOB 2N (g7port_job2N_newton_loop.slurm + g7port_stages_2N.sh; spec
experiments/S5_3d/spec/NN2_3d_inloop_highq_draw_spec.md v2 + v3).  Tiny: a fake python that logs its argv, a fake squeue, a
4^3 toy record tree.
  (1) dry run on a fake tree: every sha gate, the guard, every stage, exit 0; a changed gated file -> exit 4;
  (2) the Job 2 guard: Job 2 / the draft Newton job / a second 2N in the queue -> exit 6 (dry AND real); this job itself
      is allowed; squeue missing or failing -> exit 6;
  (3) the generated commands = Job 2's Newton commands (g7port_stages.sh JOB=2, run with the same fake python) except the
      declared differences: --loop-draw qquota on the '_loop' generate / check, job-tagged base-check reports, the two
      '_loop' run reports;
  (4) restart: finished stages (ok mark + passing re-gate) are not redone; a failing re-gate reruns the stage; a missing
      data_oof mark stops; a failed payload stops with a Newton-named mark; every written file is Newton / job2N named;
  (5) the resume: Job 2's train_oof_newton argv under Job 2's code (HEAD, its sha pins checked) writes a fit state on a toy
      tree; this job's argv under the new code (the in-loop draw of section 36) RESUMES it -- train.py's own cfg check
      (epochs, lr, wd, batch, patience, seed, shapes, digest of the arrays) accepts it -- and the cfg is equal; negative
      controls (epochs 119; no --rate-weight = other weight arrays) are refused; the loader's code (every data.py name train.py reaches) is unchanged, AST
      for AST, and train / features / models are byte-identical to Job 2's pins.
  python -m pytest -q <junction>/experiments/S5_3d/g7port/job/test_job2N_newton_loop.py     (u1venv, jax CPU, git)"""
import ast
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
SLURM = os.path.join(HERE, 'g7port_job2N_newton_loop.slurm')
STAGES = os.path.join(HERE, 'g7port_stages_2N.sh')
STAGES_J2 = os.path.join(HERE, 'g7port_stages.sh')
SLURM_J2 = os.path.join(HERE, 'g7port_job2_train.slurm')
DRIVER = os.path.join(HERE, 'j2n_resume_driver.py')
J2_REF = '10ace2fa'                         # Job 2's deployed commit (LOG.md section 35); see old_tree
WIR = {'splits': {'train': {'toyA': ['r0', 'r1']}, 'val': {'toyB': ['r0']}},
       'toy': {'N': 4, 'cend_h': 8, 'M': [1.0, 1.5], 'n_dt': 2}}
NEWTON_STAGES = ['train_oof_newton', 'val_oof_newton', 'data_loop_newton', 'train_loop_newton', 'val_loop_newton']


def _bash():
    for b in (r'C:\Program Files\Git\usr\bin\bash.exe', r'C:\Program Files\Git\bin\bash.exe'):
        if os.path.exists(b):
            return b
    b = shutil.which('bash')
    if not b or 'system32' in b.lower():
        pytest.skip('no Git bash')
    return b


BASH = _bash()


def px(p):
    """a Windows path as Git bash writes it"""
    p = os.path.abspath(p).replace('\\', '/')
    return '/' + p[0].lower() + p[2:] if len(p) > 1 and p[1] == ':' else p


def _wexe(path, text):
    with open(path, 'w', newline='\n') as fh:
        fh.write(text)
    os.chmod(path, 0o755)
    return path


FAKE_PY = """#!/bin/bash
printf '%s\\n' "$*" >> "$FAKE_LOG"
case "$*" in
  *"ml3d.g7.data labels --split train "*) echo "caseA caseB";;
  *"ml3d.g7.data labels --split val "*) echo "caseC";;
esac
if [ -n "${FAKE_FAIL:-}" ] && printf '%s' "$*" | grep -qE -- "$FAKE_FAIL"; then exit 2; fi
exit 0
"""
FAKE_SQ = """#!/bin/bash
[ -n "${FAKE_SQ_OUT:-}" ] && printf '%b\\n' "$FAKE_SQ_OUT"
exit ${FAKE_SQ_RC:-0}
"""


def _harness(tmp, job, script, marks=(), fail=None):
    """run a stage script (NOT dry) with the fake python; returns (rc, stdout, argv lines, OUT dir)"""
    out, pool = os.path.join(tmp, 'out'), os.path.join(tmp, 'pool')
    os.makedirs(os.path.join(out, 'status'), exist_ok=True)
    for m in marks:
        with open(os.path.join(out, 'status', m + '.ok.json'), 'w') as fh:
            fh.write('{"stage": "%s", "job": "test"}' % m)
    log = os.path.join(tmp, 'argv.log')
    fpy = _wexe(os.path.join(tmp, 'fakepy'), FAKE_PY)
    env = dict(os.environ, JOB=job, PY=px(fpy), OUT=px(out), POOL=px(pool), D=px(SI), FAKE_LOG=px(log))
    env.pop('DRYRUN', None)
    if fail:
        env['FAKE_FAIL'] = fail
    r = subprocess.run([BASH, px(script)], cwd=SI, env=env, capture_output=True, text=True, timeout=120)
    lines = open(log).read().splitlines() if os.path.exists(log) else []
    return r.returncode, r.stdout + r.stderr, [x for x in lines if ' labels --split ' not in x], out


def _cmds_job2_newton(tmp):
    rc, so, L, out = _harness(tmp, '2', STAGES_J2, marks=['data_oof'])
    assert rc == 0, so
    keep = [x for x in L if 'newton' in x or re.search(r'ml3d\.g7\.data check --split (train|val) ', x)]
    return keep, px(out), px(os.path.join(tmp, 'pool'))


def _expected_2n(j2):
    """Job 2's Newton commands with the declared Job 2N differences applied"""
    exp = []
    for c in j2:
        m = re.search(r'ml3d\.g7\.data check --split (train|val) ', c)
        if m:
            c = c.replace('/json/check_%s_picard.json' % m.group(1), '/json/check_%s_picard_job2N.json' % m.group(1))
        elif 'ml3d.g7.data generate' in c and re.search(r'--split (train|val)_loop ', c):
            c = c + ' --loop-draw qquota'
        elif 'ml3d.g7.data check' in c and '_loop ' in c:
            c = c.replace(' --data-rule g7 ', ' --data-rule g7 --loop-draw qquota ')
        exp.append(c)
        if 'ml3d.g7.data check --split val_loop ' in c:           # new: the '_loop' run reports (q-band counts)
            root = re.search(r'--root (\S+)', c).group(1)
            outd = re.search(r'--report (\S+)/json/', c).group(1)
            for sp in ('train_loop', 'val_loop'):
                exp.append('-B -m ml3d.g7.data report --split %s --root %s --variant newton --out %s/json/report_%s_newton.json'
                           % (sp, root, outd, sp))
    return exp


# ------------------------------------------------------------------------------------------------ (3) commands
def test_3_commands_equal_job2_newton_except_the_draw_flag(tmp_path):
    j2, outp, poolp = _cmds_job2_newton(str(tmp_path / 'j2'))
    assert any(' ml3d.g7.train N2 n2_v3_3d_newton ' in ' ' + x for x in j2) and len(j2) >= 12, j2
    rc, so, mine, out = _harness(str(tmp_path / 'n'), '2N', STAGES, marks=['data_oof'])
    assert rc == 0, so
    exp = _expected_2n(j2)
    mine = [x.replace(px(str(tmp_path / 'n')), '<T>') for x in mine]
    exp = [x.replace(px(str(tmp_path / 'j2')), '<T>') for x in exp]
    assert mine == exp, '\n'.join('%s\n   %s' % (a, b) for a, b in zip(mine, exp) if a != b) or (len(mine), len(exp))
    # the train_oof_newton command is Job 2's, byte for byte (no transform applies to it)
    t2 = [x for x in j2 if 'ml3d.g7.train N2 ' in x]
    tm = [x for x in mine if 'ml3d.g7.train N2 ' in x]
    assert len(t2) == len(tm) == 1 and tm[0] == t2[0].replace(px(str(tmp_path / 'j2')), '<T>'), (t2, tm)
    print('(3) %d Job 2N commands = Job 2 Newton commands + declared differences; train_oof_newton argv identical:\n  %s'
          % (len(mine), tm[0]))


# ------------------------------------------------------------------------------------------------ (4) restart
def test_4a_full_run_marks_and_newton_only_names(tmp_path):
    rc, so, L, out = _harness(str(tmp_path), '2N', STAGES, marks=['data_oof'])
    assert rc == 0 and 'JOB 2N: ALL STAGES PASSED' in so, so
    st = sorted(os.listdir(os.path.join(out, 'status')))
    assert st == sorted(['data_oof.ok.json'] + [s + '.ok.json' for s in NEWTON_STAGES]), st
    for s in NEWTON_STAGES:
        assert json.load(open(os.path.join(out, 'status', s + '.ok.json')))['job'] == '2N'
    written = [f for d in ('json', 'log') for f in os.listdir(os.path.join(out, d))]
    assert written and all(('newton' in f) or ('job2N' in f) for f in written), written
    assert not any(('picard' in f) and ('job2N' not in f) for f in written), written
    print('(4a) full run: 5 Newton ok marks (job 2N); written OUT files:', sorted(written))


def test_4b_finished_stages_are_regated_not_redone(tmp_path):
    rc, so, L, out = _harness(str(tmp_path), '2N', STAGES, marks=['data_oof'] + NEWTON_STAGES)
    assert rc == 0, so
    bad = [x for x in L if re.search(r'train (N2|N2loop) |data generate |validate --root ', x)]
    assert not bad, bad
    assert sum('ml3d.g7.train check' in x for x in L) == 2
    assert sum('ml3d.g7.validate --regate' in x for x in L) == 3
    assert sum('ml3d.g7.data check' in x for x in L) == 4               # base train, val + loop train_loop, val_loop
    assert so.count('re-gated, not redone') == 4 and 'no generate; the data check re-gates' in so, so
    print('(4b) all marks: %d commands, all re-gates:\n  %s' % (len(L), '\n  '.join(L)))


def test_4c_failing_regate_reruns_the_stage(tmp_path):
    rc, so, L, out = _harness(str(tmp_path), '2N', STAGES, marks=['data_oof'] + NEWTON_STAGES, fail='validate --regate')
    assert rc == 0, so
    assert not [x for x in L if re.search(r'train (N2|N2loop) |data generate ', x)], L
    assert sum('ml3d.g7.validate --root' in x for x in L) == 3, L        # val_oof (1) + val_loop (2) rerun
    rc, so, L, out = _harness(str(tmp_path / 'b'), '2N', STAGES, marks=['data_oof'] + NEWTON_STAGES,
                              fail=r'train check \S+n2_v3_3d_newton --')
    assert rc == 5 and 'STOP: gate of stage train_oof_newton failed (model check)' in so, so
    assert sum('ml3d.g7.train N2 n2_v3_3d_newton ' in x for x in L) == 1, L   # the regate failed -> the train ran (resume)
    print('(4c) failing re-gates rerun their stage (validate x3; the out-of-loop train, then its failed check stops)')


def test_4d_missing_data_oof_and_failed_payload_stop(tmp_path):
    rc, so, L, out = _harness(str(tmp_path / 'a'), '2N', STAGES, marks=[])
    assert rc == 5 and 'JOB 1 (data_oof) has not passed its gate' in so and not L, so
    rc, so, L, out = _harness(str(tmp_path / 'b'), '2N', STAGES, marks=['data_oof'], fail='train N2 n2_v3_3d_newton ')
    assert rc == 5, so
    st = sorted(os.listdir(os.path.join(out, 'status')))
    assert st == ['data_oof.ok.json', 'train_oof_newton.failed.json'], st
    rc, so, L, out = _harness(str(tmp_path / 'c'), '2N', STAGES, marks=['data_oof'], fail='check --split train ')
    assert rc == 5 and sorted(os.listdir(os.path.join(out, 'status'))) == [
        'data_oof.ok.json', 'data_oof_recheck_job2N.failed.json'], so
    rc, so, L, out = _harness(str(tmp_path / 'd'), '2', STAGES, marks=['data_oof'])
    assert rc == 2 and 'JOB 2N only' in so, so
    print('(4d) stops: no data_oof mark (exit 5, nothing run); failed train / base check: Newton / job2N-named marks only')


# ------------------------------------------------------------------------------------------------ (1)+(2) dry run, guard
def _dry(tmp, sq_out='', sq_rc=0, sq=True, dry=True, code_root=SI, job_id=None, strict=False):
    home = os.path.join(tmp, 'home')
    main = os.path.join(home, 'Stable_implicit_ML_augmented_time_integration_scheme')
    os.makedirs(os.path.join(main, 'env', 'bin'), exist_ok=True)
    _wexe(os.path.join(main, 'env', 'bin', 'python'), '#!/bin/bash\nexec "%s" "$@"\n' % px(sys.executable))
    fsq = _wexe(os.path.join(tmp, 'fake_squeue'), FAKE_SQ)
    env = dict(os.environ, HOME=px(home), S5_CODE_ROOT=px(code_root), FAKE_SQ_OUT=sq_out, FAKE_SQ_RC=str(sq_rc),
               G7_SQUEUE=px(fsq) if sq else 'no_such_squeue_here', G7_GUARD_SLEEP='0', USER='sanaamz')
    env.pop('SLURM_JOB_ID', None)
    env.pop('G7_GUARD_STRICT', None)
    if strict:
        env['G7_GUARD_STRICT'] = '1'
    if job_id:
        env['SLURM_JOB_ID'] = job_id
    if dry:
        env['DRYRUN'] = '1'
    else:
        env.pop('DRYRUN', None)
    r = subprocess.run([BASH, px(SLURM)], cwd=HERE, env=env, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


def _n_gates():
    return sum(1 for x in open(SLURM).read().split('\n') if x.startswith('chk $D/'))


def test_1_dry_run_fake_tree(tmp_path):
    rc, so = _dry(str(tmp_path))
    assert rc == 0, so[-3000:]
    assert so.count('== sha ok ') == _n_gates() == 37 and '== STOP' not in so, so[-3000:]
    assert 'guard ok: no g7port_job2_train' in so and 'DRY RUN' in so and 'JOB 2N: ALL STAGES PASSED (dry)' in so, so
    hdr = re.findall(r'== JOB 2N STAGE (\w+)', so)
    assert hdr == NEWTON_STAGES, hdr
    assert ('== RUN %s -B -m ml3d.g7.train N2 n2_v3_3d_newton --root /orcd/pool/005/sanaamz/S5_3d/g7port/v4/records '
            '--models /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models --variant newton --arch dil2t --train train --val val '
            '--rate-weight --per-run 18 --kmax 6 --epochs 120 --seed 0' % px(os.path.join(
                str(tmp_path), 'home', 'Stable_implicit_ML_augmented_time_integration_scheme', 'env', 'bin', 'python'))) in so, so
    assert so.count('--loop-draw qquota') >= 4 and 'picard' not in ''.join(
        x for x in so.split('\n') if x.startswith('== RUN')), so
    with open(os.environ.get('J2N_DRY_OUT', os.path.join(str(tmp_path), 'dry_2N.txt')), 'w') as fh:   # the transcript
        fh.write(so)
    print('(1) dry run on a fake tree: rc 0, %d sha ok, guard ok, stages %s' % (so.count('== sha ok '), hdr))


def test_1b_dry_run_changed_gated_file_exit4(tmp_path, old_tree):
    rc, so = _dry(str(tmp_path), code_root=old_tree)
    stops = [x for x in so.split('\n') if x.startswith('== STOP')]
    assert rc == 4 and len(stops) == 1 and '/ml3d/g7/data.py is ' in stops[0] and 'JOB 2N STAGE' not in so, so[-2000:]
    print('(1b) dry run against Job 2\'s code tree (old data.py etc.): exit 4 at', [x for x in so.split('\n') if 'STOP' in x])


@pytest.mark.parametrize('dry', [True, False])
def test_2_guard(tmp_path, dry):
    t = str(tmp_path)
    for i, (out, rc_sq, me, want) in enumerate((
            ('27206406 g7port_job2_train RUNNING', 0, None, 6),
            ('27206406 g7port_job2_train PENDING\\n27300001 g7port_job2P_picard_loop RUNNING', 0, None, 6),
            ('27300002 g7port_job2n_newton PENDING', 0, None, 6),
            ('27300003 g7port_job2N_newton RUNNING', 0, '27300009', 6),
            ('', 1, None, 6))):
        rc, so = _dry(os.path.join(t, str(i)), sq_out=out, sq_rc=rc_sq, dry=dry, job_id=me, strict=True)
        assert rc == want and 'STOP guard' in so and 'JOB 2N STAGE' not in so, (out, rc, so[-1500:])
        if dry:                                            # not strict: the dry run reports the refusal and goes on
            rc, so = _dry(os.path.join(t, str(i) + 'r'), sq_out=out, sq_rc=rc_sq, dry=True, job_id=me)
            assert rc == 0 and 'guard WOULD REFUSE' in so and 'STOP guard' not in so and                 'JOB 2N: ALL STAGES PASSED (dry)' in so, (out, rc, so[-1500:])
    rc, so = _dry(os.path.join(t, 'own'), sq_out='27300003 g7port_job2N_newton RUNNING\\n27300001 g7port_job2P_picard_loop '
                  'RUNNING\\n27300004 g7port_job2p_picard RUNNING', dry=dry, job_id='27300003')
    assert 'guard ok' in so, so[-1500:]
    if dry:
        assert rc == 0, so[-1500:]
    else:
        assert rc == 3 and 'NO GPU visible to JAX' in so, so[-1500:]   # past the guard: the laptop has no GPU
    rc, so = _dry(os.path.join(t, 'nosq'), sq=False, dry=dry)
    assert (rc == 0 and 'not evaluated' in so) if dry else (rc == 6 and 'not found' in so), so[-1500:]
    print('(2) guard (dry=%s): Job 2 / draft 2n / second 2N / squeue failing -> exit 6 (dry: strict; not strict = reported, rc 0); '
          'self + Picard jobs allowed' % dry)


# ------------------------------------------------------------------------------------------------ (5) the resume
def _git(*a, where=SI):
    r = subprocess.run(['git', '-c', 'core.autocrlf=false', '-C', where] + list(a), cwd=os.path.expanduser('~'), capture_output=True)
    if r.returncode:
        pytest.skip('git: %s' % r.stderr[-300:])
    return r.stdout


@pytest.fixture(scope='module')
def old_tree(tmp_path_factory):
    """Job 2's code: commit J2_REF (ml3d, integrators) exported read-only; every Job 2 pin of those files checked.
    J2_REF = 10ace2fa, the commit Job 2 (27206406) was deployed from (LOG.md section 35).  Was HEAD until the in-loop
    slimming changed data.py after 30be0cb1: HEAD no longer holds Job 2's bytes (the pin assert below caught it)."""
    pre = _git('rev-parse', '--show-prefix').decode().strip().rstrip('/')
    d = str(tmp_path_factory.mktemp('j2old'))
    pins = re.findall(r'^chk \$D/(\S+) ([0-9a-f]{64})$', open(SLURM_J2).read(), re.M)
    extra = [f for f, _ in pins if not f.startswith(('ml3d/', 'integrators/'))]
    top = _git('rev-parse', '--show-toplevel').decode().strip()
    tar = _git('archive', '--format=tar', '%s:%s' % (J2_REF, pre), 'integrators', 'ml3d', *extra, where=top)
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        tf.extractall(d, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))
    import hashlib
    for f, want in pins:                                  # the exported tree IS Job 2's code: all 36 of its pins
        assert hashlib.sha256(open(os.path.join(d, f), 'rb').read()).hexdigest() == want, f
    assert len(pins) == 36
    return d


def _env():
    e = dict(os.environ, G7_WIRING=json.dumps(WIR), S5_SOLVE_TOL='1e-12', JAX_PLATFORMS='cpu', PYTHONDONTWRITEBYTECODE='1',
             XLA_FLAGS='--xla_gpu_deterministic_ops=true')
    e.pop('G7_VARIANT', None)
    return e


def _py(args, timeout=1800):
    r = subprocess.run([sys.executable, '-I'] + args, env=_env(), capture_output=True, text=True, timeout=timeout,
                       cwd=os.path.expanduser('~'))
    return r.returncode, r.stdout + r.stderr


def _argv(line, root, models):
    t = line.split()
    t = t[t.index('ml3d.g7.train') + 1:]
    t[t.index('--root') + 1], t[t.index('--models') + 1] = root, models
    return t


def test_5_resume_accepted_and_cfg_equal(tmp_path, old_tree):
    tmp = str(tmp_path)
    j2, _, _ = _cmds_job2_newton(os.path.join(tmp, 'j2'))
    rcn, so, mine, _ = _harness(os.path.join(tmp, 'n'), '2N', STAGES, marks=['data_oof'])
    assert rcn == 0, so
    a2 = [x for x in j2 if 'ml3d.g7.train N2 n2_v3_3d_newton ' in x][0]
    an = [x for x in mine if 'ml3d.g7.train N2 n2_v3_3d_newton ' in x][0]
    root, models = os.path.join(tmp, 'records'), os.path.join(tmp, 'models')
    # Job 1's records (toy): written by Job 2's code tree
    rc, so = _py(['-c', 'import sys; sys.path.insert(0, sys.argv[1]); from ml3d.g7 import data as D; '
                  'D.generate(sys.argv[2], "train", "toyA", "picard"); D.generate(sys.argv[2], "val", "toyB", "picard")',
                  old_tree, root])
    assert rc == 0, so[-3000:]
    # Job 2 (its code, its argv) trains 2 epochs, leaves (preempted), its state on disk
    o1 = os.path.join(tmp, 'o1.json')
    rc, so1 = _py([DRIVER, old_tree, o1, '1', '--'] + _argv(a2, root, models))
    assert rc == 0, so1[-3000:]
    s1 = json.load(open(o1))
    assert s1['next_ep'] == 2 and not s1['state_existed'] and s1['train_file'].startswith(os.path.abspath(old_tree)), s1
    keep = os.path.join(tmp, 'models_after_job2')
    shutil.copytree(models, keep)
    # Job 2N (the new code, its argv): the same state file is RESUMED (train.py refuses any other cfg)
    o2 = os.path.join(tmp, 'o2.json')
    rc, so2 = _py([DRIVER, SI, o2, '3', '--'] + _argv(an, root, models))
    assert rc == 0, so2[-3000:]
    s2 = json.load(open(o2))
    assert s2['state_existed'] and s2['next_ep'] == 4 and 'resumed ' in so2 and 'at epoch 2' in so2, (s2, so2[-2000:])
    assert s2['data_file'].startswith(os.path.abspath(SI)) and s2['state_path'] == s1['state_path'], (s1, s2)
    assert s2['cfg'] == s1['cfg'], (s1['cfg'], s2['cfg'])
    # negative controls (the check can fail, L008), each refused by fit's cfg check itself: another epochs (cfg
    # field), no --rate-weight (the same records, other weight arrays: the data digest).  (--seed / --kmax are refused
    # earlier, by the loader: the records were drawn with (per_run, kmax, seed) = (18, 6, 0).)
    for k, v in (('--epochs', '119'), ('--rate-weight', None)):
        mneg = os.path.join(tmp, 'mneg_%s' % k.strip('-'))
        shutil.copytree(keep, mneg)
        a = _argv(an, root, mneg)
        if v is None:
            a.remove(k)
        else:
            a[a.index(k) + 1] = v
        rc, so3 = _py([DRIVER, SI, os.path.join(tmp, 'o3.json'), '3', '--'] + a)
        assert rc != 0 and 'written under another configuration' in so3, (k, so3[-1500:])
    print('(5) resume: Job 2 code + argv -> state at epoch 2; Job 2N code + argv RESUMED it (next epoch 4); cfg equal:\n'
          '    %s\n    negative controls --epochs 119 / no --rate-weight: refused (written under another configuration)' % json.dumps(
              {k: (v if k != 'shapes' else '%d arrays' % len(v)) for k, v in s2['cfg'].items()}))


def _top(src):
    T = {}
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            T[n.name] = n
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        T[x.id] = n
    return T


def _closure(T, start):
    seen, todo = set(), [s for s in start if s in T]
    while todo:
        s = todo.pop()
        if s in seen:
            continue
        seen.add(s)
        todo += [x.id for x in ast.walk(T[s]) if isinstance(x, ast.Name) and x.id in T and x.id not in seen]
    return seen


def test_5b_loader_code_unchanged(old_tree):
    import hashlib
    pins = dict((f, w) for f, w in re.findall(r'^chk \$D/(\S+) ([0-9a-f]{64})$', open(SLURM_J2).read(), re.M))
    for f in ('ml3d/g7/train.py', 'ml3d/g7/features.py', 'ml3d/g7/models.py', 'ml3d/g7/__init__.py', 'ml3d/__init__.py',
              'integrators/scheme/rhem3.py'):
        assert hashlib.sha256(open(os.path.join(SI, f), 'rb').read()).hexdigest() == pins[f], f
    tsrc = open(os.path.join(SI, 'ml3d', 'g7', 'train.py')).read()
    used = sorted({m for m in re.findall(r'\bD\.(\w+)', tsrc)})
    o, n = (_top(open(os.path.join(t, 'ml3d', 'g7', 'data.py')).read()) for t in (old_tree, SI))
    reach = _closure(o, used) | _closure(n, used)
    changed = sorted(k for k in set(o) | set(n) if (k in o) != (k in n) or ast.dump(o[k]) != ast.dump(n[k]))
    assert 'iter_passes' in reach, sorted(reach)
    assert not set(changed) & reach, sorted(set(changed) & reach)
    fo, fn = (_top(open(os.path.join(t, 'ml3d', 'g7', 'families.py')).read()) for t in (old_tree, SI))
    fch = sorted(k for k in set(fo) | set(fn) if (k in fo) != (k in fn) or ast.dump(fo[k]) != ast.dump(fn[k]))
    assert set(fch) <= {'build_context'}, fch           # the atomic setup write only (section 36); split_points unchanged
    print('(5b) train.py / features / models / rhem3 = Job 2 pins; data.py names reached from train.py (%s): %d, none '
          'changed; changed data.py top-level names: %s; changed families.py names: %s' % (used, len(reach), changed, fch))
