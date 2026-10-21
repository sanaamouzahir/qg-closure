"""stage(-1) import gate (cost lane v1b, 21 Oct): MODULES covers the static import closure of the job entry points, the gate
imports them all, it fails (exit 2, naming the module) on a bundle that lacks one, and prices._parse_spec == run.parse_spec."""
import os
import shutil
import subprocess
import sys

T = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, T)

from HighOrderIntegration.benchmark import import_gate as ig   # noqa: E402


def test_modules_cover_static_closure():
    closure, missing = ig.static_closure()
    assert not missing, missing
    assert set(closure) <= set(ig.MODULES), sorted(set(closure) - set(ig.MODULES))
    assert 'HighOrderIntegration.benchmark.run' not in closure      # prices.py no longer imports run.py


def test_gate_imports_everything():
    assert ig.main(['--torch-optional']) == 0


def test_gate_fails_on_missing_module(tmp_path):
    shutil.copytree(os.path.join(T, 'HighOrderIntegration'), tmp_path / 'HighOrderIntegration',
                    ignore=shutil.ignore_patterns('__pycache__'))
    os.remove(tmp_path / 'HighOrderIntegration' / 'benchmark' / 'refcache.py')
    r = subprocess.run([sys.executable, '-m', 'HighOrderIntegration.benchmark.import_gate', '--torch-optional'],
                       cwd=str(tmp_path), capture_output=True, text=True)
    assert r.returncode == 2, r.stdout + r.stderr
    assert 'IMPORT GATE FAILED' in r.stderr and 'refcache' in r.stderr


def test_parse_spec_identical_to_run():
    from HighOrderIntegration.benchmark import prices, run
    for spec in ('F1:M=64', 'F1:M=64,S=50,kappa0=1', 'F3:M=64,case=steep,kappa0=0.2', 'F5:M=64,S=5'):
        a, b = prices._parse_spec(spec), run.parse_spec(spec)
        assert type(a) is type(b) and vars(a).keys() == vars(b).keys(), spec
        for k in vars(a):
            va, vb = getattr(a, k), getattr(b, k)
            if hasattr(va, 'shape'):
                import numpy as np
                assert np.array_equal(np.asarray(va), np.asarray(vb)), (spec, k)
            elif isinstance(va, (int, float, str, bool, type(None))):
                assert va == vb, (spec, k)
