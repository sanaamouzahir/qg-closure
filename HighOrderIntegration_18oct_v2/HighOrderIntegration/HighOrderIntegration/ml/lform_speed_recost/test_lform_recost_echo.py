"""test_lform_recost_echo.py -- laptop test (NOT shipped): job 1906625 regression. benchmark/group.py measure_prices_stage0
calls echo(..., flush=True); the job's echo must accept print's keywords. Runs nothing heavy, writes nothing.
  python -m pytest -q test_lform_recost_echo.py   (from this folder; package parent on sys.path below)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
import lform_recost_job as J
from HighOrderIntegration.benchmark import group as BG


def test_echo_accepts_flush(capsys):
    J.echo('x', flush=True); J.echo('y', 'z', sep='-')
    assert capsys.readouterr().out == 'x\ny-z\n'


def test_stage0_dry_call_path_with_job_echo(tmp_path):
    ghost = str(tmp_path / 'never')
    res = BG.measure_prices_stage0([('F1', 256), ('F2', 512)], ghost, dry_run=True, echo=J.echo)
    assert [r[2] for r in res] == ['to measure', 'to measure'] and not os.path.exists(ghost)
