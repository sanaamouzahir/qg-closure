#!/usr/bin/env python3
"""test_monitor_reflex.py -- I24 reflex-ladder acceptance test. [fable-authored]

MANDATED by Sanaa's [QG][GLOBAL] adoption order (2026-07-15): the ladder must be
tested against a deliberately-NaN'd toy run BEFORE it guards anything real.

Fully sandboxed -- NOTHING real is touched:
  * qdel / qstat / qsub / mailx / mail are PATH stubs that record their argv to
    a calls file (qstat aliveness is a marker file; qsub -terse prints 999).
  * the pending-mail spool is redirected via QG_PENDING_MAIL_DIR;
  * the digest pushes to a LOCAL bare 'origin' inside the sandbox;
  * email assertions read the run_dir outbox (written on every channel).

Cases:
  X1  NaN'd toy run           -> qdel + digest verdict=EXPLODE + email + X4 qsub
  X1b val > 10x best-so-far   -> EXPLODE
  X2  card violation x3 evals -> qdel + verdict=ORDER-INVERSION + X4
  X3  60-epoch stall, hot lr  -> qdel + verdict=STALL + X4
  X5  dead job + CUDA-driver signature -> resubmit ONCE (marker blocks rerun)
  X6  median_epoch_time unit checks (cumulative + per-epoch encodings)
  D   digest commit in origin touches ONLY reports/<run>/ (I22b)

Run (linux, python3 + git, no torch):  python diagnostics/test_monitor_reflex.py
Exit 0 = ALL PASS.
"""
import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MONITOR = HERE / 'monitor_training.py'
sys.path.insert(0, str(HERE))
from monitor_training import median_epoch_time  # noqa: E402

RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not cond else ''))


# ------------------------------------------------------------------- sandbox

def make_stub(bindir, name, body):
    p = bindir / name
    p.write_text('#!/bin/bash\n' + body + '\n')
    p.chmod(0o755)


def make_sandbox(tag):
    sb = Path(tempfile.mkdtemp(prefix=f'reflex_{tag}_'))
    bindir = sb / 'bin'
    bindir.mkdir()
    calls = sb / 'calls.log'
    calls.touch()
    alive = sb / 'job_alive'          # marker: exists -> qstat says alive
    make_stub(bindir, 'qdel', f'echo "qdel $@" >> {calls}')
    make_stub(bindir, 'qstat', f'echo "qstat $@" >> {calls}\n[ -e {alive} ]')
    make_stub(bindir, 'qsub', f'echo "qsub $@" >> {calls}\necho 999')
    make_stub(bindir, 'mailx', f'cat > /dev/null\necho "mailx $@" >> {calls}')
    make_stub(bindir, 'mail', f'cat > /dev/null\necho "mail $@" >> {calls}')

    # repo with a local bare origin (digest push target, I22 test).
    # Cluster git is 1.8.3.1: no `git init -b`, no `git -C` (1.8.5+) -- use cwd
    # and the default branch name throughout.
    repo = sb / 'repo'
    (repo / 'diagnostics').mkdir(parents=True)
    shutil.copy(HERE / 'diag_bundle_job.sh', repo / 'diagnostics' / 'diag_bundle_job.sh')
    g = lambda *a: subprocess.run(['git', *a], cwd=str(repo),
                                  capture_output=True, text=True)
    g('init')
    g('config', 'user.email', 'reflex-test@local')
    g('config', 'user.name', 'reflex-test')
    (repo / 'reports' / '.gitkeep').parent.mkdir()
    (repo / 'reports' / '.gitkeep').touch()
    (repo / 'code.py').write_text('# tracked non-report file; must never be staged by the digest\n')
    g('add', '-A')
    g('commit', '-m', 'init')
    origin = sb / 'origin.git'
    subprocess.run(['git', 'clone', '--bare', '-q', str(repo), str(origin)],
                   capture_output=True)
    g('remote', 'add', 'origin', str(origin))

    run_dir = sb / 'training_runs' / 'toyrun'
    run_dir.mkdir(parents=True)
    (run_dir / 'config.json').write_text(
        '{"model": "cheap_deriv", "run_name": "toyrun", "lr": 5e-05, '
        '"epochs": 200, "batch_size": 4, "compute_dtype": "float64", '
        '"n_params": 3700, "sweep_roots": ["data/toy/sweep_dT_5em3"]}\n')
    (sb / 'spool').mkdir()
    return sb, repo, run_dir, calls, alive


COLS = ['epoch', 'lr', 'train_relL2', 'val_relL2',
        'val_Ndot', 'val_Nddot', 'val_N3dot', 'elapsed_s']


def write_log(run_dir, rows):
    with open(run_dir / 'log.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)


def healthy(ep, el=None):
    return [ep, 5e-5, 0.30, 0.30, 0.19, 0.26, 0.33, el if el is not None else 100.0 * (ep + 1)]


def run_monitor(sb, repo, run_dir, alive_marker_on, extra=(), card=None, log=None,
                once=True):
    env = dict(os.environ)
    env['PATH'] = f"{sb / 'bin'}:{env['PATH']}"
    env['QG_PENDING_MAIL_DIR'] = str(sb / 'spool')
    if alive_marker_on:
        (sb / 'job_alive').touch()
    else:
        (sb / 'job_alive').unlink(missing_ok=True)
    args = [sys.executable, str(MONITOR), '--run-dir', str(run_dir),
            '--branch', 'reflex-test', '--job-id', '424242',
            '--repo-dir', str(repo), '--email', 'reflex-test@localhost',
            '--interval', '1', '--max-hours', '0.01']
    if once:
        args.append('--once')
    if card:
        args += ['--baseline-card', str(card)]
    if log:
        args += ['--log', str(log)]
    args += list(extra)
    return subprocess.run(args, capture_output=True, text=True, env=env, timeout=300)


def outbox_has(run_dir, kind):
    ob = run_dir / 'monitor_outbox'
    return ob.exists() and any(f"_{kind}" in p.name for p in ob.glob('*.txt'))


def status_verdict(repo, kind):
    p = repo / 'reports' / 'toyrun' / 'status.md'
    return p.exists() and kind in p.read_text()


# ----------------------------------------------------------------------- X1

def test_x1():
    print("\n== X1: deliberately-NaN'd toy run ==")
    sb, repo, run_dir, calls, _ = make_sandbox('x1')
    write_log(run_dir, [healthy(0), healthy(1),
                        [2, 5e-5, 0.30, 'nan', 'nan', 0.26, 0.33, 300.0]])
    r = run_monitor(sb, repo, run_dir, alive_marker_on=True)
    c = calls.read_text()
    check('X1 exit code 2', r.returncode == 2, f"rc={r.returncode} err={r.stderr[-300:]}")
    check('X1 qdel fired on the trainer', 'qdel 424242' in c)
    check('X1 X4 bundle qsub`d with trigger EXPLODE',
          'diag_bundle_job.sh' in c and 'EXPLODE' in c)
    check('X1 X4 bundle on all.q, never GPU (Sanaa 2026-07-15 ruling)',
          '-q all.q' in c and 'gpu=1' not in c)
    check('X1 digest verdict=EXPLODE in status.md', status_verdict(repo, 'EXPLODE'))
    check('X1 progress.csv written',
          (repo / 'reports' / 'toyrun' / 'progress.csv').exists())
    check('X1 summary.md written (final)',
          (repo / 'reports' / 'toyrun' / 'summary.md').exists())
    check('X1 email in outbox', outbox_has(run_dir, 'EXPLODE'))
    # I22b: DIGEST commits in origin touch ONLY reports/<run>/ (the sandbox's
    # own init commit is out of scope -- attribute files per commit).
    lg = subprocess.run(['git', 'log', '--name-only', '--format=COMMIT:%s'],
                        cwd=str(sb / 'origin.git'),
                        capture_output=True, text=True).stdout
    touched, in_digest = [], False
    for ln in lg.splitlines():
        if ln.startswith('COMMIT:'):
            in_digest = ln.startswith('COMMIT:[cluster][digest]')
        elif ln.strip() and in_digest:
            touched.append(ln.strip())
    check('D digest pushed to origin', 'COMMIT:[cluster][digest] toyrun' in lg,
          lg[:200])
    check('D digest commits touch ONLY reports/toyrun/',
          touched and all(t.startswith('reports/toyrun/') for t in touched),
          str(touched))
    return sb


def test_x1b():
    print('\n== X1b: val > 10x best-so-far ==')
    sb, repo, run_dir, calls, _ = make_sandbox('x1b')
    rows = [healthy(0), healthy(1)]
    rows[1][3] = 0.05                                  # best-so-far dives to 0.05
    bad = healthy(2)
    bad[3] = 0.9                                       # 0.9 > 10 x 0.05
    write_log(run_dir, rows + [bad])
    r = run_monitor(sb, repo, run_dir, alive_marker_on=True)
    c = calls.read_text()
    check('X1b exit 2 + qdel', r.returncode == 2 and 'qdel 424242' in c,
          f"rc={r.returncode}")
    check('X1b verdict EXPLODE', status_verdict(repo, 'EXPLODE'))


# ----------------------------------------------------------------------- X2

def test_x2():
    print('\n== X2: card violation persisting 3 consecutive evals ==')
    sb, repo, run_dir, calls, _ = make_sandbox('x2')
    card = sb / 'card.json'
    card.write_text('{"template": "T1_test", '
                    '"physics_init_median": {"Ndot": 0.19, "Nddot": 0.26, "N3dot": 0.33}, '
                    '"inversion_factor": 1.5, "inversion_min_epoch": 2, '
                    '"expected_ordering": ["Ndot", "Nddot", "N3dot"]}\n')
    rows = [healthy(0), healthy(1), healthy(2)]
    for ep in (3, 4, 5):
        r = healthy(ep)
        r[4] = 0.50                                    # Ndot 0.50 > 1.5 x 0.19
        rows.append(r)
    write_log(run_dir, rows)
    r = run_monitor(sb, repo, run_dir, alive_marker_on=True, card=card)
    c = calls.read_text()
    check('X2 exit 2 + qdel', r.returncode == 2 and 'qdel 424242' in c,
          f"rc={r.returncode} err={r.stderr[-300:]}")
    check('X2 X4 bundle qsub`d with trigger ORDER-INVERSION', 'ORDER-INVERSION' in c)
    check('X2 digest verdict=ORDER-INVERSION', status_verdict(repo, 'ORDER-INVERSION'))
    check('X2 email in outbox', outbox_has(run_dir, 'ORDER_INVERSION')
          or outbox_has(run_dir, 'ORDER-INVERSION'))


def test_x2_not_premature():
    print('\n== X2 guard: 2 consecutive bad evals must NOT qdel ==')
    sb, repo, run_dir, calls, _ = make_sandbox('x2g')
    card = sb / 'card.json'
    card.write_text('{"template": "T1_test", '
                    '"physics_init_median": {"Ndot": 0.19, "Nddot": 0.26, "N3dot": 0.33}, '
                    '"inversion_factor": 1.5, "inversion_min_epoch": 2, '
                    '"expected_ordering": ["Ndot", "Nddot", "N3dot"]}\n')
    rows = [healthy(0), healthy(1), healthy(2), healthy(3)]
    for ep in (4, 5):
        r = healthy(ep)
        r[4] = 0.50
        rows.append(r)
    write_log(run_dir, rows)
    r = run_monitor(sb, repo, run_dir, alive_marker_on=True, card=card)
    c = calls.read_text()
    check('X2 guard: no qdel at streak=2', 'qdel' not in c, c[-200:])
    check('X2 guard: advisory email still sent (v2 behavior)',
          outbox_has(run_dir, 'ORDER'))
    check('X2 guard: exit 0', r.returncode == 0, f"rc={r.returncode}")


# ----------------------------------------------------------------------- X3

def test_x3():
    print('\n== X3: 60-epoch stall with lr > 0.2x initial ==')
    sb, repo, run_dir, calls, _ = make_sandbox('x3')
    rows = [healthy(0)]
    rows[0][3] = 0.29                                  # best at ep0
    for ep in range(1, 66):
        rows.append(healthy(ep))                       # flat 0.30 forever, lr constant
    write_log(run_dir, rows)
    r = run_monitor(sb, repo, run_dir, alive_marker_on=True)
    c = calls.read_text()
    check('X3 exit 2 + qdel', r.returncode == 2 and 'qdel 424242' in c,
          f"rc={r.returncode} err={r.stderr[-300:]}")
    check('X3 digest verdict=STALL', status_verdict(repo, 'STALL'))
    check('X3 X4 bundle qsub`d with trigger STALL', 'STALL' in c)


# ----------------------------------------------------------------------- X5

def test_x5():
    print('\n== X5: dead job + whitelisted driver signature -> resubmit ONCE ==')
    sb, repo, run_dir, calls, _ = make_sandbox('x5')
    write_log(run_dir, [healthy(0), healthy(1), healthy(2)])
    tlog = sb / 'trainer.log'
    tlog.write_text('epoch 2 done\nRuntimeError: CUDA error: unknown error\n')
    resub = sb / 'resubmit.cmd'
    resub.write_text(f'echo "RESUB CALLED" >> {calls}\necho "trainer=1000001"\n')
    r = run_monitor(sb, repo, run_dir, alive_marker_on=False, log=tlog,
                    extra=['--resubmit-cmd', str(resub)], once=False)
    c = calls.read_text()
    check('X5 exit 0', r.returncode == 0, f"rc={r.returncode} err={r.stderr[-300:]}")
    check('X5 resubmit executed', 'RESUB CALLED' in c)
    check('X5 once-marker written', (run_dir / '.x5_resubmitted').exists())
    check('X5 RESUBMITTED email in outbox', outbox_has(run_dir, 'RESUBMITTED'))
    check('X5 digest verdict=RESUBMITTED', status_verdict(repo, 'RESUBMITTED'))
    # second exit with the same signature: marker must block a second fire
    r2 = run_monitor(sb, repo, run_dir, alive_marker_on=False, log=tlog,
                     extra=['--resubmit-cmd', str(resub)], once=False)
    c2 = calls.read_text()
    check('X5 fires ONCE (marker respected)', c2.count('RESUB CALLED') == 1)
    check('X5 second exit -> FAIL email, waits for session',
          outbox_has(run_dir, 'FAIL'))


def test_x5_never_on_scientific():
    print('\n== X5 guard: scientific EXPLODE must NOT resubmit ==')
    sb, repo, run_dir, calls, _ = make_sandbox('x5g')
    write_log(run_dir, [healthy(0), healthy(1),
                        [2, 5e-5, 0.30, 'nan', 'nan', 0.26, 0.33, 300.0]])
    tlog = sb / 'trainer.log'
    tlog.write_text('loss went to nan\n')              # no whitelist signature
    resub = sb / 'resubmit.cmd'
    resub.write_text(f'echo "RESUB CALLED" >> {calls}\n')
    r = run_monitor(sb, repo, run_dir, alive_marker_on=True, log=tlog,
                    extra=['--resubmit-cmd', str(resub)])
    c = calls.read_text()
    check('X5 guard: EXPLODE handled by X1 (qdel), no resubmit',
          'qdel 424242' in c and 'RESUB CALLED' not in c, c[-200:])


# ----------------------------------------------------------------------- X6

def test_x6_helper():
    print('\n== X6: median_epoch_time unit checks ==')
    cum = [{'elapsed_s': 100.0 * (i + 1), 'epoch': i} for i in range(5)]
    check('X6 cumulative encoding -> 100', median_epoch_time(cum) == 100.0,
          str(median_epoch_time(cum)))
    per = [{'elapsed_s': v, 'epoch': i} for i, v in enumerate([120.0, 90.0, 110.0])]
    check('X6 per-epoch encoding -> median 110', median_epoch_time(per) == 110.0,
          str(median_epoch_time(per)))
    check('X6 <3 rows -> None', median_epoch_time(cum[:2]) is None)


# ---------------------------------------------------------------------- main

def main():
    for t in (test_x1, test_x1b, test_x2, test_x2_not_premature, test_x3,
              test_x5, test_x5_never_on_scientific, test_x6_helper):
        try:
            t()
        except Exception as e:
            check(f"{t.__name__} raised", False, repr(e))
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{'=' * 60}\nreflex-ladder test: {len(RESULTS) - n_fail}/{len(RESULTS)} PASS")
    if n_fail:
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  FAILED: {name} {detail}")
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
