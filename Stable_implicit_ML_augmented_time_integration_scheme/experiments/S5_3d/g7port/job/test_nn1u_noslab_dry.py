"""Laptop test of the NN1 job (nn1u_job.slurm) dry run with the family filter (Sanaa 30 Oct): the filter reaches its select
stage and its status / json names.  python -I -m pytest -q test_nn1u_noslab_dry.py (from a short path on Windows)"""
import os
import subprocess

from test_job2PS_picard_noslab import CODE, JOB, bash, posix

NN1U = os.path.join(JOB, 'nn1u_job.slurm')


def test_nn1u_stamp_current_and_static():
    import sys
    r = subprocess.run([sys.executable, '-B', os.path.join(JOB, 'nn1u_stamp.py'), '--check'], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    for f in (NN1U, os.path.join(JOB, 'nn1u_stages.sh')):
        assert b'\r' not in open(f, 'rb').read(), f


def test_nn1u_dry_run_has_the_filter(tmp_path):
    e = dict(os.environ)
    for k in ('EXCLUDE_FAMILIES', 'NN1_SELECT', 'SLURM_JOB_ID'):
        e.pop(k, None)
    e.update(DRYRUN='1', HOME=posix(tmp_path / 'home'), S5_CODE_ROOT=posix(CODE), NN1U_OUT=posix(tmp_path / 'out'),
             NN1U_POOL=posix(tmp_path / 'pool'))
    r = subprocess.run([bash(), posix(NN1U)], cwd=str(tmp_path), env=e, capture_output=True, text=True, timeout=300)
    o = r.stdout + r.stderr
    assert r.returncode == 0, o
    assert 'exclude families SLABp (tag noslab)' in o and 'status_nn1u_noslab' in o and 'json_nn1u_noslab' in o
    lg = (tmp_path / 'out' / 'log' / 'nn1u_select_noslab.txt').read_text()        # run() echoes into the stage's log
    sel = [l for l in lg.splitlines() if 'nn1u_data select' in l]
    assert len(sel) == 1 and '--exclude-families SLABp' in sel[0] and 'json_nn1u_noslab/selection.json' in sel[0]
    assert '(dry) footprint guard' in o and 'ALL STAGES PASSED' in o
    assert not (tmp_path / 'out' / 'status_nn1u_noslab').exists()
